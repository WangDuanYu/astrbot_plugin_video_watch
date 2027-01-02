# -*- coding: utf-8 -*-
"""Stage 1B tests for PR #76 (douyin_link_fallback outcome reporting),
QQ fallback hardening, reactive ad-exemption / inflight isolation,
and proactive pure-ad zero-heartbeat / zero-taste guardrails."""

from __future__ import annotations

import asyncio
import types
from pathlib import Path
from typing import Any

import pytest

from tests.test_issue_68_group_pending_video_card import (
    _FakeAtComp,
    _FakeClock,
    _FakeGroupEvent,
    _bili_card,
    _init_plugin,
    _make_req,
)
from video_watch.companion import proactive as proactive_mod
from video_watch.companion.bridge import ShareOutcome, ShareTargetOutcome
from video_watch.companion.proactive import ProactiveBrowseOrchestrator, ProactiveConfig
from video_watch.companion.reactive import (
    ReactiveConfig,
    VideoWatchService,
    WatchResult,
    build_reactive_override_block,
    is_reactive_watch_source,
    neutralize_reactive_sponsored_result,
)
from video_watch.models import (
    BrowseCandidate,
    HotTopic,
    MediaRef,
    VideoAuthor,
    VideoDigest,
    VideoMedia,
    VideoStats,
    WatchConfig,
)
from video_watch.store import WatchStore


# ---------------------------------------------------------------------------
# Synthetic data helpers
# ---------------------------------------------------------------------------


def _make_bili_media(bvid: str = "BV1Ab411c7m1", *, aid: int = 420001, cid: int = 520001) -> VideoMedia:
    return VideoMedia(
        platform="bilibili",
        media_id=bvid,
        bvid=bvid,
        aid=aid,
        cid=cid,
        media_type="video",
        title="测试视频标题",
        desc="测试视频标题",
        duration_ms=60_000,
        share_url=f"https://www.bilibili.com/video/{bvid}",
        author=VideoAuthor(uid="7788", nickname="测试UP主"),
        stats=VideoStats(play_count=1000, digg_count=50),
    )


def _make_bili_digest(
    bvid: str = "BV1Ab411c7m1",
    *,
    self_score: float = 8.6,
    is_pure_ad: bool = False,
    is_sponsored: bool = False,
    sponsored_ratio: float | None = None,
) -> VideoDigest:
    return VideoDigest(
        platform="bilibili",
        media_id=bvid,
        media_key=f"bilibili:{bvid}",
        title_or_desc="测试视频标题",
        author_name="测试UP主",
        share_url=f"https://www.bilibili.com/video/{bvid}",
        summary="视频内容摘要",
        self_score=self_score,
        is_pure_ad=is_pure_ad,
        is_sponsored=is_sponsored,
        sponsored_ratio=sponsored_ratio,
        confidence="high",
        mode_used="keyframes_audio",
    )


def _make_douyin_media(aweme_id: str = "7345678901234567890") -> VideoMedia:
    return VideoMedia(
        platform="douyin",
        media_id=aweme_id,
        media_type="video",
        title="抖音测试视频",
        desc="抖音测试视频",
        duration_ms=30_000,
        share_url=f"https://www.douyin.com/video/{aweme_id}",
        author=VideoAuthor(uid="dy_001", nickname="抖音作者"),
        stats=VideoStats(play_count=2000, digg_count=100),
    )


def _make_douyin_digest(aweme_id: str = "7345678901234567890") -> VideoDigest:
    return VideoDigest(
        platform="douyin",
        media_id=aweme_id,
        media_key=f"douyin:{aweme_id}",
        title_or_desc="抖音测试视频",
        author_name="抖音作者",
        share_url=f"https://www.douyin.com/video/{aweme_id}",
        summary="抖音视频内容摘要",
        self_score=8.5,
        confidence="high",
        mode_used="keyframes_audio",
    )


class _FakeExecStore:
    """Minimal in-memory store stub supporting execution logs and audit rows."""

    def __init__(self) -> None:
        self.audit_rows: list[dict[str, Any]] = []
        self.skipped: list[dict[str, Any]] = []
        self.shared: list[dict[str, Any]] = []
        self.taste_rows: list[dict[str, Any]] = []
        self.watched_rows: list[dict[str, Any]] = []

    async def is_circuit_open(self, _key: str) -> tuple[bool, str, float]:
        return False, "", 0.0

    async def open_circuit(self, *_a: Any, **_kw: Any) -> None:
        return None

    async def record_gate_audit(
        self,
        media_key: str,
        *,
        gate: str,
        decision: str,
        reason: str = "",
        inputs: dict[str, Any] | None = None,
    ) -> None:
        self.audit_rows.append(
            {
                "media_key": media_key,
                "gate": gate,
                "decision": decision,
                "reason": reason,
                "inputs": dict(inputs or {}),
            }
        )

    async def mark_skipped(self, media_key: str, **kwargs: Any) -> None:
        self.skipped.append({"media_key": media_key, **kwargs})

    async def mark_shared(self, media_key: str, **kwargs: Any) -> None:
        self.shared.append({"media_key": media_key, **kwargs})

    async def record_watch_taste(self, media_key: str, **kwargs: Any) -> None:
        self.taste_rows.append({"media_key": media_key, **kwargs})

    async def mark_watched(self, media_key: str, digest: Any, **kwargs: Any) -> bool:
        self.watched_rows.append({"media_key": media_key, "digest": digest, **kwargs})
        return not kwargs.get("keep_rejected") and not getattr(digest, "is_pure_ad", False)


class _FakeDmClient:
    def __init__(
        self,
        *,
        card_ok: bool = False,
        card_error: str = "card_failed",
        fallback_recommended: bool = True,
        send_text_result: Any = True,
        send_text_exc: BaseException | None = None,
    ) -> None:
        self.card_ok = card_ok
        self.card_error = card_error
        self.fallback_recommended = fallback_recommended
        self.send_text_result = send_text_result
        self.send_text_exc = send_text_exc
        self.card_calls: list[tuple[str, str]] = []
        self.text_calls: list[tuple[str, str]] = []

    async def share_video_card(self, aweme_id: str, friend_name: str) -> Any:
        self.card_calls.append((aweme_id, friend_name))
        return types.SimpleNamespace(
            ok=self.card_ok,
            error=self.card_error,
            fallback_recommended=self.fallback_recommended,
        )

    async def send_text(self, friend_name: str, text: str) -> bool:
        self.text_calls.append((friend_name, text))
        if self.send_text_exc is not None:
            raise self.send_text_exc
        return bool(self.send_text_result)


class _FakeHttpTransport:
    async def fetch_hot_search(self, limit: int = 10) -> list[HotTopic]:
        return []

    async def fetch_media(self, *_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("unused")


class _FakeBridge:
    def __init__(self, *, context: Any = None, submit_outcome: ShareOutcome | None = None) -> None:
        self.context = context
        self.submit_outcome = submit_outcome or ShareOutcome(
            accepted=True, channel="companion_v2", delivered_count=1, reason="queued"
        )
        self.submit_calls: list[dict[str, Any]] = []
        self.watch_records: list[dict[str, Any]] = []

    def resolve_qq_target_umos(self) -> list[str]:
        return ["aiocqhttp:FriendMessage:10001"]

    async def submit_proactive_share(self, digest: Any, **kwargs: Any) -> ShareOutcome:
        self.submit_calls.append({"digest": digest, **kwargs})
        return self.submit_outcome

    async def record_watch_to_companion(self, digest: Any, **kwargs: Any) -> dict[str, Any]:
        self.watch_records.append({"digest": digest, **kwargs})
        return {"ok": True}

    async def send_qq_video_media(self, digest: Any, **kwargs: Any) -> ShareOutcome:
        return self.submit_outcome


def _make_proactive_orch(
    *,
    store: Any,
    bridge: _FakeBridge,
    dm_client: Any = None,
    proactive_config: ProactiveConfig | None = None,
) -> ProactiveBrowseOrchestrator:
    return ProactiveBrowseOrchestrator(
        http_transport=_FakeHttpTransport(),  # type: ignore[arg-type]
        browser_transport=None,
        watch_service=types.SimpleNamespace(),  # type: ignore[arg-type]
        bridge=bridge,  # type: ignore[arg-type]
        store=store,
        watch_config=WatchConfig(),
        proactive_config=proactive_config
        or ProactiveConfig(
            qq_share_mode="message_only",
            douyin_share_mode="card_only",
            douyin_target_friend_name="测试好友",
            douyin_card_fallback_to_link=True,
        ),
        dm_client=dm_client,
    )


# ---------------------------------------------------------------------------
# 1. PR #76: Douyin `card_only` link fallback outcome & counters
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pr76_card_only_link_fallback_success_and_cross_channel_qq() -> None:
    """card_only card fails -> link fallback succeeds -> douyin_link_fallback accepted + QQ still delivers."""
    store = _FakeExecStore()
    bridge = _FakeBridge()
    dm = _FakeDmClient(card_ok=False, card_error="native_card_failed", send_text_result=True)
    orch = _make_proactive_orch(store=store, bridge=bridge, dm_client=dm)

    out = await orch.deliver_cross_channel_share(
        _make_douyin_digest(),
        media=_make_douyin_media(),
        channel_override="all",
    )

    assert out.accepted is True
    assert out.channel == "douyin+qq"
    # 1 link fallback delivered + 1 QQ companion delivered = 2; 1 card failure
    assert out.delivered_count == 2
    assert out.failed_count == 1
    assert out.skipped_count == 0
    assert len(dm.card_calls) == 1
    assert len(dm.text_calls) == 1
    link_outcomes = [o for o in out.outcomes if o.channel == "douyin_link_fallback"]
    assert len(link_outcomes) == 1
    assert link_outcomes[0].accepted is True
    assert link_outcomes[0].reason == "card_fallback_link_sent"


@pytest.mark.asyncio
async def test_pr76_card_only_link_fallback_returns_false_records_outcome_and_counts_failed() -> None:
    """card_only card fails AND send_text returns False -> failed_count==2, douyin_link_fallback outcome recorded."""
    store = _FakeExecStore()
    bridge = _FakeBridge()
    dm = _FakeDmClient(card_ok=False, card_error="native_card_failed", send_text_result=False)
    orch = _make_proactive_orch(store=store, bridge=bridge, dm_client=dm)

    out = await orch.deliver_cross_channel_share(
        _make_douyin_digest(),
        media=_make_douyin_media(),
        channel_override="douyin",
    )

    assert out.accepted is False
    assert out.channel == "douyin"
    assert out.delivered_count == 0
    assert out.failed_count == 2  # douyin_card + douyin_link_fallback
    assert out.skipped_count == 0
    assert out.reason == "delivery_failed"

    channels = [(o.channel, o.accepted, o.skipped, o.reason) for o in out.outcomes]
    assert ("douyin_card", False, False, "native_card_failed") in channels
    assert ("douyin_link_fallback", False, False, "card_fallback_link_rejected") in channels

    issues = orch._extract_non_accepted_channel_issues(out)
    issue_pairs = [(it["channel"], it["status"], it["reason"]) for it in issues]
    assert ("douyin_link_fallback", "failed", "card_fallback_link_rejected") in issue_pairs


@pytest.mark.asyncio
async def test_pr76_card_only_link_fallback_exception_records_outcome_and_fails_safely() -> None:
    """card_only link fallback raising RuntimeError is caught, counted in failed_count, and outcome recorded."""
    store = _FakeExecStore()
    bridge = _FakeBridge()
    dm = _FakeDmClient(
        card_ok=False,
        card_error="native_card_failed",
        send_text_exc=RuntimeError("dm tab crashed"),
    )
    orch = _make_proactive_orch(store=store, bridge=bridge, dm_client=dm)

    out = await orch.deliver_cross_channel_share(
        _make_douyin_digest(),
        media=_make_douyin_media(),
        channel_override="douyin",
    )

    assert out.accepted is False
    assert out.delivered_count == 0
    assert out.failed_count == 2
    assert out.reason == "delivery_failed"
    fallback_outcomes = [o for o in out.outcomes if o.channel == "douyin_link_fallback"]
    assert len(fallback_outcomes) == 1
    assert fallback_outcomes[0].accepted is False
    assert fallback_outcomes[0].reason == "card_fallback_exception:RuntimeError"


@pytest.mark.asyncio
async def test_pr76_card_only_link_fallback_cancelled_error_propagates() -> None:
    """asyncio.CancelledError during card_only link fallback MUST propagate, never be swallowed."""
    store = _FakeExecStore()
    bridge = _FakeBridge()
    dm = _FakeDmClient(
        card_ok=False,
        card_error="native_card_failed",
        send_text_exc=asyncio.CancelledError(),
    )
    orch = _make_proactive_orch(store=store, bridge=bridge, dm_client=dm)

    with pytest.raises(asyncio.CancelledError):
        await orch.deliver_cross_channel_share(
            _make_douyin_digest(),
            media=_make_douyin_media(),
            channel_override="douyin",
        )


# ---------------------------------------------------------------------------
# 2. QQ clean link fallback hardening & CancelledError propagation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_qq_clean_link_fallback_false_exception_and_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """QQ fallback returning False / raising Exception increments failed_total; CancelledError propagates."""
    store = _FakeExecStore()
    bridge = _FakeBridge()
    pcfg2 = ProactiveConfig(
        bilibili_qq_share_mode="smart_miniapp_video_link",
        enable_bili_comment_at_share=False,
        enable_qq_miniapp_card=True,
    )
    orch2 = _make_proactive_orch(store=store, bridge=bridge, proactive_config=pcfg2)
    digest = _make_bili_digest("BV1Ab411c7a1")

    async def _sign_ok(*_a: Any, **_kw: Any) -> tuple[dict[str, Any], str]:
        return {"app": "com.tencent.miniapp_01", "meta": {}}, "ok"

    async def _send_ark_fail(*_a: Any, **_kw: Any) -> tuple[bool, str]:
        return False, "ark_rejected"

    async def _send_text_ok(*_a: Any, **_kw: Any) -> ShareOutcome:
        return ShareOutcome(accepted=True, channel="companion_v2", delivered_count=1, reason="queued")

    async def _wait_confirm(*_a: Any, **_kw: Any) -> tuple[bool, str, Any, list[str] | None]:
        return True, "delivered", None, ["10001"]

    async def _video_fail(*_a: Any, **_kw: Any) -> ShareOutcome:
        return ShareOutcome(accepted=False, channel="qq_media", failed_count=1, reason="video_fail")

    monkeypatch.setattr(proactive_mod, "pre_sign_bili_miniapp_ark", _sign_ok)
    monkeypatch.setattr(proactive_mod, "send_qq_miniapp_ark", _send_ark_fail)
    orch2._invoke_submit_proactive_share = _send_text_ok  # type: ignore[method-assign]
    orch2._confirm_companion_deliveries = _wait_confirm  # type: ignore[method-assign]
    orch2._invoke_send_qq_video_media = _video_fail  # type: ignore[method-assign]

    # A. Fallback returns False -> failed_total incremented
    async def _fb_false(*_a: Any, **_kw: Any) -> bool:
        return False

    monkeypatch.setattr(proactive_mod, "send_qq_plain_link_fallback", _fb_false)
    out_a = await orch2._deliver_bili_qq_smart_chain(
        digest=digest,
        media=None,
        reason="test",
        smart_mode="smart_miniapp_video_link",
        administrator_test=False,
    )
    assert out_a.accepted is True
    assert out_a.failed_count == 2  # media_out.failed_count(1) + fallback failed(1)
    fb_items = [o for o in out_a.outcomes if o.channel == "qq_clean_link_fallback"]
    assert len(fb_items) == 1
    assert fb_items[0].accepted is False
    assert fb_items[0].reason == "url_fallback_failed"
    assert out_a.failed_count == sum(
        1 for o in out_a.outcomes if not o.accepted and not o.skipped
    )

    # B. Fallback raises RuntimeError -> caught, recorded, failed_total incremented
    async def _fb_boom(*_a: Any, **_kw: Any) -> bool:
        raise RuntimeError("send_message exploded")

    monkeypatch.setattr(proactive_mod, "send_qq_plain_link_fallback", _fb_boom)
    out_b = await orch2._deliver_bili_qq_smart_chain(
        digest=digest,
        media=None,
        reason="test",
        smart_mode="smart_miniapp_video_link",
        administrator_test=False,
    )
    assert out_b.accepted is True
    fb_items_b = [o for o in out_b.outcomes if o.channel == "qq_clean_link_fallback"]
    assert len(fb_items_b) == 1
    assert fb_items_b[0].accepted is False
    assert fb_items_b[0].reason == "url_fallback_failed:RuntimeError"
    assert out_b.failed_count == sum(
        1 for o in out_b.outcomes if not o.accepted and not o.skipped
    )

    # C. Fallback raises CancelledError -> MUST propagate!
    async def _fb_cancel(*_a: Any, **_kw: Any) -> bool:
        raise asyncio.CancelledError()

    monkeypatch.setattr(proactive_mod, "send_qq_plain_link_fallback", _fb_cancel)
    with pytest.raises(asyncio.CancelledError):
        await orch2._deliver_bili_qq_smart_chain(
            digest=digest,
            media=None,
            reason="test",
            smart_mode="smart_miniapp_video_link",
            administrator_test=False,
        )


# ---------------------------------------------------------------------------
# 3. Reactive layer (PR #73/#74): ad-exemption, inflight isolation, immutability
# ---------------------------------------------------------------------------


def test_reactive_ad_exempt_sources_and_override_block_sanitization() -> None:
    """Verify AD-exempt source classification and neutral sponsored override formatting."""
    for src in (
        "reactive",
        "llm_tool",
        "command_watch",
        "web_sandbox",
        "webui_retry",
        "webui_retry:admin",
        "manual",
        "manual_share",
        "comment_context",
        "comment_context:owner",
        "refresh",
    ):
        assert is_reactive_watch_source(src) is True, f"expected reactive: {src}"

    for src in ("", None, "proactive", "proactive_bilibili", "proactive_douyin", "watchlist"):
        assert is_reactive_watch_source(src) is False, f"expected proactive: {src}"

    # Sponsored ratio formatting & dirty ratio sanitization
    good = _make_bili_digest("BV1Ab411c7b1", is_sponsored=True, is_pure_ad=False, sponsored_ratio=0.88)
    block_good = build_reactive_override_block([WatchResult(digest=good)])
    assert "商业/推广标记：包含推广或恰饭内容（约 88%）" in block_good

    no_ratio = _make_bili_digest("BV1Ab411c7b2", is_sponsored=True, is_pure_ad=False, sponsored_ratio=None)
    block_none = build_reactive_override_block([WatchResult(digest=no_ratio)])
    assert "商业/推广标记：包含推广或恰饭内容" in block_none
    assert "None" not in block_none

    # Dirty ratios (NaN/inf/negative/bool) via arbitrary object (bypass __post_init__ via replace)
    for dirty in (float("nan"), float("inf"), float("-inf"), -0.5, True):
        dirty_d = _make_bili_digest("BV1Ab411c7b3", is_sponsored=True, is_pure_ad=False)
        object.__setattr__(dirty_d, "sponsored_ratio", dirty)
        block_dirty = build_reactive_override_block([WatchResult(digest=dirty_d)])
        assert "商业/推广标记：包含推广或恰饭内容" in block_dirty
        assert "nan%" not in block_dirty.lower()
        assert "inf%" not in block_dirty.lower()
        assert "商业/推广标记：包含推广或恰饭内容（" not in block_dirty

    # Pure ad is NOT neutral-marked (only non-pure-ad sponsored rows emit the footer)
    pure_ad = _make_bili_digest("BV1Ab411c7b4", is_sponsored=True, is_pure_ad=True, sponsored_ratio=0.95)
    block_pure = build_reactive_override_block([WatchResult(digest=pure_ad)])
    assert "商业/推广标记" not in block_pure

    # neutralize_reactive_sponsored_result never mutates original digest/result
    orig_digest = _make_bili_digest("BV1Ab411c7b5", is_sponsored=True, is_pure_ad=True, sponsored_ratio=0.9)
    orig_res = WatchResult(digest=orig_digest, from_cache=False)
    neut = neutralize_reactive_sponsored_result(orig_res)
    assert orig_digest.is_pure_ad is True  # untouched!
    assert orig_res.digest.is_pure_ad is True
    assert neut is not orig_res
    assert neut.digest is not orig_digest
    assert neut.digest.is_pure_ad is False
    assert neut.digest.is_sponsored is True


@pytest.mark.asyncio
async def test_reactive_and_proactive_inflight_keys_isolate_ad_skip_mode(tmp_path: Path) -> None:
    """Concurrent reactive (allow_pure_ad_skip=False) and proactive (True) watches never share inflight task."""
    store = WatchStore(tmp_path / "inflight.sqlite3")
    await store.initialize()
    t_reac: asyncio.Task[WatchResult] | None = None
    t_pro: asyncio.Task[WatchResult] | None = None
    gate = asyncio.Event()
    try:
        media = _make_bili_media("BV1Ab411c7c1")
        seen_skip_flags: list[bool] = []
        started: list[str] = []
        reac_entered = asyncio.Event()
        pro_entered = asyncio.Event()

        class _FakeBili:
            async def fetch_media(self, ref: Any, **_kw: Any) -> VideoMedia:
                return media

            async def resolve_ref(self, ref: Any) -> MediaRef:
                return ref if isinstance(ref, MediaRef) else MediaRef(platform="bilibili", raw_url=str(ref), media_id="BV1Ab411c7c1")

        async def _fake_understand(
            _media: VideoMedia,
            *,
            analysis_depth: str = "standard",
            allow_pure_ad_skip: bool = True,
            **_kw: Any,
        ) -> VideoDigest:
            seen_skip_flags.append(bool(allow_pure_ad_skip))
            if allow_pure_ad_skip:
                started.append("proactive")
                pro_entered.set()
            else:
                started.append("reactive")
                reac_entered.set()
            await gate.wait()
            return _make_bili_digest(
                "BV1Ab411c7c1",
                is_pure_ad=bool(allow_pure_ad_skip),
                is_sponsored=True,
                sponsored_ratio=0.9,
            )

        svc = VideoWatchService(
            context=types.SimpleNamespace(get_all_providers=lambda: [], get_all_star=lambda: []),
            http_transport=types.SimpleNamespace(),  # type: ignore[arg-type]
            browser_transport=None,
            understand_engine=types.SimpleNamespace(understand=_fake_understand),  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(),
            reactive_config=ReactiveConfig(inject_keyframes_to_chat=False),
            thumb_cache_dir=tmp_path / "thumbs",
            bili_http_client=_FakeBili(),  # type: ignore[arg-type]
        )

        ref_reac = MediaRef(platform="bilibili", raw_url="https://www.bilibili.com/video/BV1Ab411c7c1", media_id="BV1Ab411c7c1")
        ref_pro = MediaRef(platform="bilibili", raw_url="https://www.bilibili.com/video/BV1Ab411c7c1", media_id="BV1Ab411c7c1")

        t_reac = asyncio.create_task(
            svc.watch_ref(ref_reac, source_channel="reactive", collect_thumbs=False, force_refresh=True)
        )
        await asyncio.wait_for(reac_entered.wait(), timeout=5.0)
        t_pro = asyncio.create_task(
            svc.watch_ref(ref_pro, source_channel="proactive_bilibili", collect_thumbs=False, force_refresh=True)
        )
        await asyncio.wait_for(pro_entered.wait(), timeout=5.0)

        # Both tasks must have launched separate understand() calls (isolated inflight keys)
        assert sorted(started) == ["proactive", "reactive"]
        assert sorted(seen_skip_flags) == [False, True]
        gate.set()
        res_reac, res_pro = await asyncio.gather(t_reac, t_pro)
        assert res_pro.digest.is_pure_ad is True
        assert res_reac.digest.is_pure_ad is False
        assert res_reac.digest.is_sponsored is True
        # Yield event loop turns so done_callbacks run deterministically -> _inflight must be clean
        for _ in range(3):
            await asyncio.sleep(0)
        assert svc._inflight == {}
    finally:
        gate.set()
        for task in (t_reac, t_pro):
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except BaseException:
                    pass
        await store.close()


@pytest.mark.asyncio
async def test_group_pending_card_sponsored_watch_does_not_skip_or_mutate_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Group pending card @ follow-up with pure-ad digest from engine is recovered, downgraded neutrally, and never mutates original digest."""
    clock = _FakeClock(5000.0)
    plugin, _watch_calls = await _init_plugin(monkeypatch, tmp_path / "group_card_ad", clock=clock)
    try:
        shared_digest = _make_bili_digest("BV1Ab411c7m1", is_sponsored=True, is_pure_ad=True, sponsored_ratio=0.92)
        seen_sources: list[str] = []

        async def _fake_watch_ref(ref: Any, **kwargs: Any) -> WatchResult:
            seen_sources.append(str(kwargs.get("source_channel") or ""))
            return WatchResult(digest=shared_digest, from_cache=False, ref=ref if isinstance(ref, MediaRef) else None)

        monkeypatch.setattr(plugin.reactive, "watch_ref", _fake_watch_ref)

        card_ev = _FakeGroupEvent(
            message_str="",
            segments=[_bili_card(bvid="BV1Ab411c7m1", desc="群聊带推广视频卡片")],
            group_id="888001",
            sender_id="10001",
            message_id="msg_900",
        )
        await plugin.on_message_hydrate_video_card(card_ev)
        assert len(plugin.reactive.pending_group_cards) == 1

        followup_ev = _FakeGroupEvent(
            message_str="这个视频讲了啥",
            segments=[_FakeAtComp("99999")],
            group_id="888001",
            sender_id="10001",
            message_id="msg_901",
            is_wake=True,
        )
        req = _make_req("这个视频讲了啥")
        results = await plugin.reactive.handle_llm_request(followup_ev, req)

        assert seen_sources == ["reactive"]
        assert len(results) == 1
        # Original shared digest untouched; returned result downgraded to neutral sponsored
        assert shared_digest.is_pure_ad is True
        assert results[0].digest is not shared_digest
        assert results[0].digest.is_pure_ad is False
        assert results[0].digest.is_sponsored is True
        injected_text = "\n".join(str(getattr(p, "text", p)) for p in req.extra_user_content_parts)
        assert "商业/推广标记：包含推广或恰饭内容（约 92%）" in injected_text
        assert "点开没看成" not in injected_text
    finally:
        await plugin.terminate()


# ---------------------------------------------------------------------------
# 4. Proactive pure-ad skip + zero watch heartbeats + zero taste pollution
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_proactive_pure_ad_skips_with_zero_heartbeats_and_zero_taste_pollution(
    tmp_path: Path,
) -> None:
    """Proactive pure_ad digest: skipped_pure_ad, ZERO finish heartbeat, ZERO taste/companion records."""
    store = WatchStore(tmp_path / "pure_ad_proactive.sqlite3")
    await store.initialize()
    try:
        bridge = _FakeBridge()
        cand_media = _make_bili_media("BV1Ab411c7d1", aid=991001, cid=992001)
        cand = BrowseCandidate(
            platform="bilibili",
            media_id="BV1Ab411c7d1",
            media_type="video",
            title="纯广测试片",
            desc="纯广测试片",
            author_name="推广UP",
            share_url="https://www.bilibili.com/video/BV1Ab411c7d1",
            duration_s=60.0,
            source_channel="rcmd",
            media=cand_media,
        )
        pure_ad_digest = _make_bili_digest("BV1Ab411c7d1", is_pure_ad=True, is_sponsored=True, sponsored_ratio=0.95)

        bili_events: list[str] = []

        class _BiliClient:
            async def report_watch_start(self, aid: int, cid: int) -> bool:
                bili_events.append(f"start:{aid}:{cid}")
                return True

            async def report_watch_finish(self, aid: int, cid: int, *, duration_s: int = 0, elapsed_s: float = 0.0) -> bool:
                bili_events.append(f"finish:{aid}:{cid}:{elapsed_s}")
                return True

        class _WatchSvc:
            async def watch_media(self, _media: VideoMedia, **_kw: Any) -> WatchResult:
                return WatchResult(digest=pure_ad_digest, media=cand_media, from_cache=False)

        orch = ProactiveBrowseOrchestrator(
            http_transport=_FakeHttpTransport(),  # type: ignore[arg-type]
            browser_transport=None,
            watch_service=_WatchSvc(),  # type: ignore[arg-type]
            bridge=bridge,  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(),
            proactive_config=ProactiveConfig(
                browse_platforms=["bilibili"],
                browse_sources=["rcmd"],
                qq_share_mode="message_only",
                enable_watch_heartbeat=True,
                enable_bili_rcmd=True,
                enable_frequent_up_follow=False,
                explore_rate=0.0,
                share_min_score=7.0,
            ),
            bili_http_client=_BiliClient(),  # type: ignore[arg-type]
            clock=_FakeClock(1000.0),
        )

        async def _discover(**_kw: Any) -> tuple[list[BrowseCandidate], list[HotTopic], list[str]]:
            return [cand], [], []

        orch._discover_candidates = _discover  # type: ignore[method-assign]
        res = await orch.run_once(dry_run=False, bypass_role_gate=True)

        assert res.status == "skipped_pure_ad"
        assert res.watched_count == 0
        assert res.shared_count == 0
        # Start heartbeat fired before watch, but ZERO finish heartbeat after pure-ad rejection!
        assert bili_events == ["start:991001:992001"]
        # Zero taste pollution, zero companion record, zero share submission
        async with store._lock:
            conn = store._require_conn()
            async with conn.execute("SELECT COUNT(*) AS cnt FROM watch_taste") as cur:
                taste_cnt = int((await cur.fetchone())["cnt"])
        assert taste_cnt == 0
        assert bridge.watch_records == []
        assert bridge.submit_calls == []
        # Pure-ad rejection recorded state='skipped' with pure_ad reason (never watched/shared)
        row = await store.get_video("bilibili:BV1Ab411c7d1")
        assert row is not None
        assert row["state"] == "skipped"
        assert "pure_ad" in str(row.get("last_error") or "")
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_pr77_tally_cross_platform_skipped_and_qq_failure_propagation_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR #77 _tally() end-to-end: cross-platform skipped counts, QQ fallback failure propagation, and non-mutating dy_outcomes."""
    store = _FakeExecStore()
    orig_dy_outcome = ShareTargetOutcome(
        target_redacted="douyin_peer",
        channel="companion_v2",
        accepted=False,
        skipped=True,
        reason="cross_platform_native_card_unsupported",
    )
    bridge_msg = _FakeBridge(
        submit_outcome=ShareOutcome(
            accepted=False,
            channel="companion_v2",
            delivered_count=0,
            skipped_count=1,
            failed_count=0,
            reason="cross_platform_native_card_unsupported",
            outcomes=[orig_dy_outcome],
        ),
    )
    bridge_card = _FakeBridge(
        submit_outcome=ShareOutcome(
            accepted=True,
            channel="companion_v2",
            delivered_count=1,
            reason="queued",
        ),
    )
    dm = _FakeDmClient(card_ok=True, card_error="", fallback_recommended=False)

    # Case A1: Bilibili digest routed to Douyin card_only -> cross-platform skipped via _tally(skipped=1)
    pcfg_card = ProactiveConfig(
        qq_share_mode="message_only",
        douyin_share_mode="card_only",
        douyin_target_friend_name="测试好友",
        douyin_card_fallback_to_link=False,
        enable_qq_miniapp_card=False,
    )
    orch_card = _make_proactive_orch(
        store=store, bridge=bridge_card, dm_client=dm, proactive_config=pcfg_card
    )
    out_card = await orch_card.deliver_cross_channel_share(
        _make_bili_digest("BV1Ab411c7e0"),
        media=None,
        channel_override="douyin",
    )
    assert out_card.accepted is False
    assert out_card.channel == "douyin"
    assert out_card.skipped_count == 1
    assert out_card.delivered_count == 0
    assert out_card.failed_count == 0
    skipped_items = [o for o in out_card.outcomes if o.skipped]
    assert len(skipped_items) == 1
    assert skipped_items[0].channel == "douyin_card"
    assert skipped_items[0].reason == "cross_platform_native_card_unsupported"

    # Case A2: message_only douyin -> dy_outcomes remapped via dataclasses.replace without
    # mutating the original ShareTargetOutcome instance from bridge.submit_outcome.
    pcfg_msg = ProactiveConfig(
        qq_share_mode="message_only",
        douyin_share_mode="message_only",
        douyin_target_friend_name="测试好友",
        douyin_card_fallback_to_link=True,
        enable_qq_miniapp_card=False,
    )
    orch_msg = _make_proactive_orch(
        store=store, bridge=bridge_msg, dm_client=dm, proactive_config=pcfg_msg
    )
    out_msg = await orch_msg.deliver_cross_channel_share(
        _make_bili_digest("BV1Ab411c7e1"),
        media=None,
        channel_override="douyin",
    )
    assert out_msg.accepted is False
    assert out_msg.skipped_count == 1
    # Original outcome object passed from bridge.submit_outcome was NOT mutated in-place
    assert orig_dy_outcome.channel == "companion_v2"
    dy_items = [o for o in out_msg.outcomes if o.channel == "douyin:companion_v2"]
    assert len(dy_items) == 1
    assert dy_items[0].skipped is True
    assert dy_items[0].reason == "cross_platform_native_card_unsupported"

    # Case B: Bilibili QQ smart chain media fails + plain link fallback returns False
    # -> _deliver_bili_qq_smart_chain reports failed_count=2 and delivers outcomes accurately
    pcfg_qq = ProactiveConfig(
        qq_share_mode="smart_miniapp_video_link",
        bilibili_qq_share_mode="smart_miniapp_video_link",
        enable_bili_comment_at_share=False,
        enable_qq_miniapp_card=True,
    )
    orch_qq = _make_proactive_orch(store=store, bridge=bridge_card, proactive_config=pcfg_qq)
    digest = _make_bili_digest("BV1Ab411c7e2")

    async def _sign_ok(*_a: Any, **_kw: Any) -> tuple[dict[str, Any], str]:
        return {"app": "com.tencent.miniapp_01", "meta": {}}, "ok"

    async def _send_ark_fail(*_a: Any, **_kw: Any) -> tuple[bool, str]:
        return False, "ark_rejected"

    async def _send_text_ok(*_a: Any, **_kw: Any) -> ShareOutcome:
        return ShareOutcome(accepted=True, channel="companion_v2", delivered_count=1, reason="queued")

    async def _wait_confirm(*_a: Any, **_kw: Any) -> tuple[bool, str, Any, list[str] | None]:
        return True, "delivered", None, ["10001"]

    async def _video_fail(*_a: Any, **_kw: Any) -> ShareOutcome:
        return ShareOutcome(accepted=False, channel="qq_media", failed_count=1, reason="video_fail")

    async def _fb_false(*_a: Any, **_kw: Any) -> bool:
        return False

    monkeypatch.setattr(proactive_mod, "pre_sign_bili_miniapp_ark", _sign_ok)
    monkeypatch.setattr(proactive_mod, "send_qq_miniapp_ark", _send_ark_fail)
    monkeypatch.setattr(proactive_mod, "send_qq_plain_link_fallback", _fb_false)
    orch_qq._invoke_submit_proactive_share = _send_text_ok  # type: ignore[method-assign]
    orch_qq._confirm_companion_deliveries = _wait_confirm  # type: ignore[method-assign]
    orch_qq._invoke_send_qq_video_media = _video_fail  # type: ignore[method-assign]

    qq_out = await orch_qq._deliver_bili_qq_smart_chain(
        digest=digest,
        media=None,
        reason="test",
        smart_mode="smart_miniapp_video_link",
        administrator_test=False,
    )
    assert qq_out.failed_count == 2
    fb_outcomes = [o for o in qq_out.outcomes if o.channel == "qq_clean_link_fallback"]
    assert len(fb_outcomes) == 1
    assert fb_outcomes[0].accepted is False
    assert fb_outcomes[0].reason == "url_fallback_failed"
    assert qq_out.failed_count == sum(1 for o in qq_out.outcomes if not o.accepted and not o.skipped)
