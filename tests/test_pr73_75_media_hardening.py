"""Stage 1B Shard A hardening tests for PR #73-#75 media understanding, semantic ad_filter, and web/UI layer.

Covers:
1. Gemini Files API & 19 MiB inline guard: timeout budget cap (<1s), domestic proxy boundary isolation,
   endpoint URL validation, secret redaction in exception/log text, remote cleanup on error/CancelledError.
2. OpenAI 3-wire negotiation & silent video-drop sentinel: wire cache endpoint/provider isolation,
   hot-reload invalidation, Responses API reasoning/thought filtering, offline deterministic sentinel.
3. Semantic ad_filter generalization & pure-ad isolation: JEV/SystemOne 16Q & vllm-d3-mini DecisionProvider
   compatibility, dirty is_sponsored/sponsored_ratio sanitization, allow_pure_ad_skip=False across paths,
   error log redaction.
4. Token usage metering (no miss / no duplicate model_key) & redline hygiene (BOM=0, LF, logger-only).
5. `understanding.video_wire_format` schema -> api -> dashboard form contract and modal scroll lock release.
"""

from __future__ import annotations

import asyncio
import json
import re
import types
from pathlib import Path
from typing import Any

import pytest

from tests.test_multimodel_and_hygiene import (
    _FAKE_MP4_BYTES,
    _FakeDecisionProvider,
    _HostBooleanAns,
    _WireStatusError,
    _async_val,
    _fake_runtime_types,
    _make_oai_chat_provider,
)
from tests.test_understand import (
    _FakeContext,
    _FakeGeminiProvider,
    _FakeGeminiResult,
    _install_fake_google_genai,
)
from video_watch.decision_client import AstrBotDecisionClient
from video_watch.media import extractor as extractor_mod
from video_watch.media import understand as understand_mod
from video_watch.media.ad_filter import (
    _resolve_decision_ad_filter_profile,
    filter_sponsored_segments_async,
)
from video_watch.media.extractor import _resolve_pass2_fs_limit_bytes
from video_watch.media.understand import (
    GEMINI_FILES_API_THRESHOLD_BYTES,
    OPENAI_VIDEO_WIRE_IMAGE_URL,
    OPENAI_VIDEO_WIRE_INPUT_VIDEO,
    OPENAI_VIDEO_WIRE_VIDEO_URL,
    VideoUnderstandingEngine,
    _get_provider_endpoint,
    _redact_secret_text,
    _validate_provider_endpoint_url,
    estimate_text_prompt_tokens,
    format_exc_brief,
    is_silent_video_drop,
    parse_digest_response,
)
from video_watch.models import (
    VideoAuthor,
    VideoDigest,
    VideoMedia,
    WatchConfig,
    _safe_bool,
    _safe_float,
    _safe_int,
    _safe_optional_bool,
    _safe_optional_float,
    _safe_optional_ratio,
    _safe_optional_score,
)
from video_watch.network import build_httpx_client
from video_watch.web.api import VideoWatchWebAPI, _validate_config_value

PLUGIN_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Secret Redaction & Endpoint URL Validation / Normalization
# ---------------------------------------------------------------------------


def test_format_exc_brief_and_redact_secret_text_mask_keys_and_bearer() -> None:
    assert format_exc_brief(asyncio.TimeoutError()) == "TimeoutError"
    assert format_exc_brief(TimeoutError("")) == "TimeoutError"
    assert format_exc_brief(RuntimeError("upstream 503")) == "RuntimeError: upstream 503"

    fake_aiza = "AIza" + "SyFakeTestKey" + "1234567890"
    fake_hdr = "AIza" + "HeaderOnlySecret" + "99999999"
    leaked_key = f"https://generativelanguage.googleapis.com/v1beta/files?key={fake_aiza}"
    msg = f"POST {leaked_key} failed with Authorization: Bearer sk-1234567890abcdef and api_key=secret123"
    redacted = _redact_secret_text(msg)
    assert fake_aiza not in redacted
    assert "sk-1234567890abcdef" not in redacted
    assert "secret123" not in redacted
    assert "***" in redacted

    brief = format_exc_brief(RuntimeError(msg))
    assert brief.startswith("RuntimeError: ")
    assert "SyFakeTestKey" not in brief
    assert "sk-1234567890abcdef" not in brief
    assert "secret123" not in brief

    # x-goog-api-key header variant
    hdr = _redact_secret_text("x-goog-api-key: " + fake_hdr)
    assert fake_hdr not in hdr
    assert "***" in hdr


def test_validate_provider_endpoint_url_and_get_provider_endpoint_hardening() -> None:
    # Valid http/https pass
    _validate_provider_endpoint_url(
        types.SimpleNamespace(provider_config={"api_base": "https://api.example.com/v1beta"})
    )
    _validate_provider_endpoint_url(
        types.SimpleNamespace(provider_config={"api_base": "http://127.0.0.1:8317"})
    )

    # Bad schemes / credentials / control chars / missing host rejected
    for bad in (
        "file:///etc/passwd",
        "ftp://proxy.example.com/v1",
        "javascript:alert(1)",
        "https://user:pass@api.example.com/v1",
        "https:///missing-host",
        "https://api.example.com/v1\nbad",
    ):
        with pytest.raises(ValueError):
            _validate_provider_endpoint_url(
                types.SimpleNamespace(provider_config={"api_base": bad})
            )

    # _get_provider_endpoint strips credentials, query, fragment
    prov_cred = types.SimpleNamespace(
        provider_config={"api_base": "https://user:secret@relay.example.com:8443/v1beta?key=abc#frag"}
    )
    ep = _get_provider_endpoint(prov_cred)
    assert ep == "https://relay.example.com:8443/v1beta"
    assert "secret" not in ep
    assert "abc" not in ep

    # Fallback branch also strips credentials/query/fragment
    prov_malformed = types.SimpleNamespace(
        provider_config={"api_base": "https://alice:pw@relay.example.com/v1?k=1#x"}
    )
    ep2 = _get_provider_endpoint(prov_malformed)
    assert "alice" not in ep2 and "pw" not in ep2 and "k=1" not in ep2 and "#x" not in ep2


# ---------------------------------------------------------------------------
# 2. Gemini Files API Timeout Cap, Cleanup & Fail-Closed Proxy
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gemini_files_api_upload_respects_subsecond_timeout_and_cleanup_does_not_swallow_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_google_genai(monkeypatch)

    # 1) Sub-second timeout_s=0.2 must NOT inflate to 1.0s or wait >0.2s when upload hangs
    started_calls: list[float] = []

    class _HangingUploadApi:
        async def upload(self, *, file: Any, **_kw: Any) -> Any:
            started_calls.append(1.0)
            await asyncio.sleep(5.0)

    prov_hang = types.SimpleNamespace(
        provider_config={"id": "gem_hang", "type": "googlegenai_chat_completion"},
        meta=lambda: types.SimpleNamespace(id="gem_hang", type="googlegenai_chat_completion", model="gemini-2.5-flash"),
        client=types.SimpleNamespace(
            models=types.SimpleNamespace(generate_content=lambda **_k: None),
            files=_HangingUploadApi(),
        ),
    )
    eng = VideoUnderstandingEngine(_FakeContext([prov_hang]), WatchConfig(provider_id="gem_hang"))
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    with pytest.raises((asyncio.TimeoutError, TimeoutError)):
        await eng._upload_gemini_video_file(
            prov_hang, video_path=None, mp4_bytes=_FAKE_MP4_BYTES, timeout_s=0.15
        )
    elapsed = loop.time() - t0
    assert started_calls == [1.0]
    assert elapsed < 0.8, f"timeout_s=0.15 inflated to {elapsed:.2f}s"

    # 2) timeout_s <= 0.05 fails fast without invoking upload at all
    invoked_zero = 0

    class _NeverUploadApi:
        async def upload(self, **_kw: Any) -> Any:
            nonlocal invoked_zero
            invoked_zero += 1
            return None

    prov_zero = types.SimpleNamespace(
        provider_config={"id": "gem_zero", "type": "googlegenai_chat_completion"},
        meta=lambda: types.SimpleNamespace(id="gem_zero", type="googlegenai_chat_completion", model="gemini-2.5-flash"),
        client=types.SimpleNamespace(
            models=types.SimpleNamespace(generate_content=lambda **_k: None),
            files=_NeverUploadApi(),
        ),
    )
    eng_zero = VideoUnderstandingEngine(_FakeContext([prov_zero]), WatchConfig(provider_id="gem_zero"))
    with pytest.raises(asyncio.TimeoutError):
        await eng_zero._upload_gemini_video_file(
            prov_zero, video_path=None, mp4_bytes=_FAKE_MP4_BYTES, timeout_s=0.01
        )
    assert invoked_zero == 0

    # 3) Poll failure cleans up uploaded file; cleanup raising CancelledError must never swallow CancelledError
    deleted: list[str] = []

    class _CleanupCancelFilesApi:
        async def upload(self, *, file: Any, **_kw: Any) -> Any:
            return types.SimpleNamespace(
                name="files/cancel-clean",
                uri="https://generativelanguage.googleapis.com/v1beta/files/cancel-clean",
                state="PROCESSING",
            )

        async def get(self, *, name: str) -> Any:
            raise RuntimeError("poll 502")

        async def delete(self, *, name: str) -> None:
            deleted.append(name)
            raise asyncio.CancelledError()

    prov_cc = types.SimpleNamespace(
        provider_config={"id": "gem_cc", "type": "googlegenai_chat_completion"},
        meta=lambda: types.SimpleNamespace(id="gem_cc", type="googlegenai_chat_completion", model="gemini-2.5-flash"),
        client=types.SimpleNamespace(
            models=types.SimpleNamespace(generate_content=lambda **_k: None),
            files=_CleanupCancelFilesApi(),
        ),
    )
    eng_cc = VideoUnderstandingEngine(_FakeContext([prov_cc]), WatchConfig(provider_id="gem_cc"))
    with pytest.raises(asyncio.CancelledError):
        await eng_cc._upload_gemini_video_file(
            prov_cc, video_path=None, mp4_bytes=_FAKE_MP4_BYTES, timeout_s=5.0
        )
    assert deleted == ["files/cancel-clean"]


@pytest.mark.asyncio
async def test_domestic_proxy_boundary_does_not_block_cpa_or_unproxied_gemini_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`network.proxy_url` is scoped to domestic platform scraping/media downloads only;
    it must NOT force proxy on host-managed Gemini LLM providers (e.g. CPA http://127.0.0.1:8317)."""
    _install_fake_google_genai(monkeypatch)

    upload_calls = 0
    gen_calls = 0

    class _TrackFilesApi:
        async def upload(self, *, file: Any, **_kw: Any) -> Any:
            nonlocal upload_calls
            upload_calls += 1
            return types.SimpleNamespace(
                name="files/cpa-ok",
                uri="http://127.0.0.1:8317/v1beta/files/cpa-ok",
                state="ACTIVE",
            )

        async def delete(self, *, name: str) -> None:
            return None

    async def _gen(**kwargs: Any) -> Any:
        nonlocal gen_calls
        gen_calls += 1
        return _FakeGeminiResult(
            [(json.dumps({"summary": "CPA 直连理解成功", "visual_observed": True}, ensure_ascii=False), False)], tokens=120
        )

    prov_cpa = types.SimpleNamespace(
        provider_config={
            "id": "gemini_cpa",
            "type": "googlegenai_chat_completion",
            "api_base": "http://127.0.0.1:8317",
        },
        meta=lambda: types.SimpleNamespace(
            id="gemini_cpa", type="googlegenai_chat_completion", model="gemini-2.5-flash"
        ),
        client=types.SimpleNamespace(
            models=types.SimpleNamespace(generate_content=_gen),
            files=_TrackFilesApi(),
        ),
    )
    eng = VideoUnderstandingEngine(
        _FakeContext([prov_cpa]),
        WatchConfig(provider_id="gemini_cpa", proxy_url="http://127.0.0.1:7890"),
    )

    # 1) Files API upload succeeds without requiring provider-level proxy
    uploaded, files_api = await eng._upload_gemini_video_file(
        prov_cpa, video_path=None, mp4_bytes=_FAKE_MP4_BYTES, timeout_s=5.0
    )
    assert uploaded.name == "files/cpa-ok"
    assert files_api is prov_cpa.client.files

    # 2) _call_gemini_native_video succeeds both over Files API and inline
    text_f, _tok = await eng._call_gemini_native_video(
        prov_cpa, _FAKE_MP4_BYTES, "看视频", max_output_tokens=2048, use_files_api_above_bytes=1
    )
    assert "CPA 直连理解成功" in text_f
    text_i, _tok2 = await eng._call_gemini_native_video(
        prov_cpa, _FAKE_MP4_BYTES, "看视频", max_output_tokens=2048, allow_files_api=False
    )
    assert "CPA 直连理解成功" in text_i
    # 3) _call_gemini_native_multimodal also succeeds under domestic network.proxy_url
    frame = tmp_path / "f.jpg"
    frame.write_bytes(b"\xff\xd8\xff\xe0" + b"0" * 32 + b"\xff\xd9")
    text_m, _tok3 = await eng._call_gemini_native_multimodal(
        prov_cpa, prompt="看帧", image_paths=[str(frame)], max_output_tokens=2048
    )
    assert "CPA 直连理解成功" in text_m
    assert upload_calls == 2
    assert gen_calls == 3

    # 4) Domestic scraping cover download STILL obeys resolve_httpx_proxy_kwargs(self.config)
    # (`_download_cover_image_safe` on VideoUnderstandingEngine)
    seen_proxy_kwargs: list[dict[str, Any]] = []

    class _SpyStreamCtx:
        async def __aenter__(self) -> Any:
            raise RuntimeError("stop-after-kwargs-check")

        async def __aexit__(self, *_a: Any) -> Any:
            return None

    class _SpyHttpxClient:
        def __init__(self, **kwargs: Any) -> None:
            seen_proxy_kwargs.append(kwargs)

        async def __aenter__(self) -> Any:
            return self

        async def __aexit__(self, *_a: Any) -> Any:
            return None

        def stream(self, *_a: Any, **_kw: Any) -> Any:
            return _SpyStreamCtx()

    async def _allow_test_cover_url(raw: str) -> str:
        return str(raw)

    monkeypatch.setattr(understand_mod, "_validate_public_cover_url", _allow_test_cover_url)
    monkeypatch.setattr(understand_mod.httpx, "AsyncClient", _SpyHttpxClient)
    res = await eng._download_cover_image_safe(
        "https://p3-pc-sign.douyinpic.com/cover.jpg",
        workdir=tmp_path,
        platform="douyin",
    )
    assert res is None
    assert seen_proxy_kwargs and seen_proxy_kwargs[0].get("proxy") == "http://127.0.0.1:7890"
    assert seen_proxy_kwargs[0].get("trust_env") is False


# ---------------------------------------------------------------------------
# 3. Single-Hop Monotonic Budget Fast-Fail & Pass-2 -fs Boundaries
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_tier1_fast_fails_before_ffmpeg_when_watch_deadline_expired(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_google_genai(monkeypatch)
    fake_mp4 = tmp_path / "expired.mp4"
    fake_mp4.write_bytes(_FAKE_MP4_BYTES)

    compress_called = 0

    async def _spy_compress(src: Path, dst: Path, **_kw: Any) -> Path:
        nonlocal compress_called
        compress_called += 1
        return src

    monkeypatch.setattr(understand_mod, "compress_for_native_video", _spy_compress)
    now = [500.0]
    prov = _FakeGeminiProvider(
        "gem_exp",
        lambda **_kw: _async_val(_FakeGeminiResult([('{"summary":"x","visual_observed":true}', False)], tokens=10)),
    )
    eng = VideoUnderstandingEngine(_FakeContext([prov]), WatchConfig(provider_id="gem_exp"), clock=lambda: now[0])
    media = VideoMedia(platform="bilibili", media_id="BV1Exp00001", bvid="BV1Exp00001", title="超时", duration_ms=60_000)
    res = await eng._try_tier1_native_video(
        media,
        video_path=fake_mp4,
        workdir=tmp_path,
        preset=understand_mod.ANALYSIS_DEPTH_PRESETS["standard"],
        max_output_tokens=2048,
        native_limit_s=120.0,
        watch_deadline=499.0,  # already expired
    )
    assert res is None
    assert compress_called == 0

    # Direct zero-budget call also fast-fails before network
    with pytest.raises(asyncio.TimeoutError):
        await eng._call_gemini_native_video(
            prov, _FAKE_MP4_BYTES, "看视频", max_output_tokens=2048, timeout_override_s=0.01
        )
    oai = _make_oai_chat_provider("oai_zero", model="qwen3-vl-30b", create_fn=lambda **_k: None)
    with pytest.raises(asyncio.TimeoutError):
        await eng._call_openai_compat_video(
            oai, _FAKE_MP4_BYTES, "看视频", max_output_tokens=2048, timeout_override_s=0.01
        )


def test_resolve_pass2_fs_limit_bytes_edge_boundaries() -> None:
    # Zero / negative inputs never divide by zero or return negative values
    for bad_target in (0, -1, -10_000_000):
        for enc in (None, 0, -5):
            lim = _resolve_pass2_fs_limit_bytes(bad_target, max_encoded_bytes=enc)
            assert isinstance(lim, int) and lim >= 1
    # 100 MiB Files API passthrough keeps 96 MiB
    assert _resolve_pass2_fs_limit_bytes(100 * 1024 * 1024, max_encoded_bytes=None) == int(
        100 * 1024 * 1024 * 0.96
    )
    # Moderate 9.5 MB remains within 18 MiB inline cap
    lim_small = _resolve_pass2_fs_limit_bytes(9_500_000, max_encoded_bytes=None)
    assert 9_500_000 <= lim_small < 18 * 1024 * 1024


# ---------------------------------------------------------------------------
# 4. OpenAI 3-Wire Cache Isolation, Responses Filter & Offline Sentinel
# ---------------------------------------------------------------------------


def test_openai_wire_cache_isolates_provider_and_endpoint_and_hot_reload() -> None:
    eng = VideoUnderstandingEngine(_FakeContext([]), WatchConfig())
    k_a_ep1 = eng._openai_video_wire_cache_key(
        "prov_a", "shared-model", endpoint="https://relay1.example/v1", protocol="chat"
    )
    k_a_ep2 = eng._openai_video_wire_cache_key(
        "prov_a", "shared-model", endpoint="https://relay2.example/v1", protocol="chat"
    )
    k_b_ep1 = eng._openai_video_wire_cache_key(
        "prov_b", "shared-model", endpoint="https://relay1.example/v1", protocol="chat"
    )
    k_resp = eng._openai_video_wire_cache_key(
        "prov_a", "shared-model", endpoint="https://relay1.example/v1", protocol="responses"
    )
    assert len({k_a_ep1, k_a_ep2, k_b_ep1, k_resp}) == 4

    eng._set_cached_openai_video_wire(
        "prov_a", "shared-model", OPENAI_VIDEO_WIRE_IMAGE_URL, endpoint="https://relay1.example/v1"
    )
    eng._set_cached_openai_video_wire(
        "prov_a", "shared-model", OPENAI_VIDEO_WIRE_VIDEO_URL, endpoint="https://relay2.example/v1"
    )
    eng._set_cached_openai_video_wire(
        "prov_b", "shared-model", OPENAI_VIDEO_WIRE_INPUT_VIDEO, endpoint="https://relay1.example/v1"
    )
    assert (
        eng._get_cached_openai_video_wire(
            "prov_a", "shared-model", endpoint="https://relay1.example/v1"
        )
        == OPENAI_VIDEO_WIRE_IMAGE_URL
    )
    assert (
        eng._get_cached_openai_video_wire(
            "prov_a", "shared-model", endpoint="https://relay2.example/v1"
        )
        == OPENAI_VIDEO_WIRE_VIDEO_URL
    )
    assert (
        eng._get_cached_openai_video_wire(
            "prov_b", "shared-model", endpoint="https://relay1.example/v1"
        )
        == OPENAI_VIDEO_WIRE_INPUT_VIDEO
    )
    # Keep cache when config change does not touch video_wire_format
    eng.update_config(WatchConfig(video_wire_format="auto"))
    assert (
        eng._get_cached_openai_video_wire(
            "prov_a", "shared-model", endpoint="https://relay1.example/v1"
        )
        == OPENAI_VIDEO_WIRE_IMAGE_URL
    )
    # Clear on wire format change
    eng.update_config(WatchConfig(video_wire_format="video_url"))
    assert len(eng._openai_video_wire_cache) == 0


@pytest.mark.asyncio
async def test_estimate_and_silent_drop_stay_offline_and_responses_reasoning_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _NoTiktoken:
        @staticmethod
        def get_encoding(_name: str) -> Any:
            raise AssertionError("tiktoken must not be used")

    import sys

    monkeypatch.setitem(sys.modules, "tiktoken", _NoTiktoken())
    est = estimate_text_prompt_tokens("系统规则" * 50, "用户内容" * 40, model_name="gemini-2.5-flash")
    assert est > 0
    assert is_silent_video_drop(est + 5, system_prompt="系统规则" * 50, user_prompt="用户内容" * 40) is True
    assert is_silent_video_drop(est + 2000, system_prompt="系统规则" * 50, user_prompt="用户内容" * 40) is False

    # Responses API extracts only message output_text; reasoning / reasoning_text items are ignored.
    seen: list[Any] = []

    async def _resp(**kwargs: Any) -> Any:
        seen.append(kwargs)
        return types.SimpleNamespace(
            output_text="",
            output=[
                types.SimpleNamespace(type="reasoning", content=[types.SimpleNamespace(type="reasoning_text", text="思考过程")]),
                types.SimpleNamespace(
                    type="message",
                    content=[
                        types.SimpleNamespace(type="reasoning_text", text="不应混入"),
                        types.SimpleNamespace(
                            type="output_text",
                            text=json.dumps({"summary": "真实正文总结", "visual_highlights": ["[画面] 猫"], "visual_observed": True}, ensure_ascii=False),
                        ),
                    ],
                ),
            ],
            usage=types.SimpleNamespace(input_tokens=3500, output_tokens=100, total_tokens=3600),
        )

    prov = _make_oai_chat_provider(
        "resp_prov", model="doubao-seed-1-6", api_base="https://relay.example/v1", create_fn=_resp
    )
    prov.client = types.SimpleNamespace(
        responses=types.SimpleNamespace(create=_resp),
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=_resp)),
    )
    eng = VideoUnderstandingEngine(_FakeContext([prov]), WatchConfig())
    prov.provider_config["use_responses_api"] = True
    text, tokens = await eng._call_openai_compat_video(
        prov, _FAKE_MP4_BYTES, "看视频", max_output_tokens=2048, timeout_override_s=15.0
    )
    assert "真实正文总结" in text
    assert "思考过程" not in text and "不应混入" not in text
    assert tokens == 3600


# ---------------------------------------------------------------------------
# 5. Dirty Value Sanitization & Pure-Ad Isolation Across Paths
# ---------------------------------------------------------------------------


def test_dirty_sponsored_and_score_value_sanitization_in_models_and_parser() -> None:
    assert _safe_optional_ratio(float("nan")) is None
    assert _safe_optional_ratio(float("inf")) is None
    assert _safe_optional_ratio(float("-inf")) is None
    assert _safe_optional_ratio(True) is None
    assert _safe_optional_ratio(False) is None
    assert _safe_optional_ratio(-0.2) == 0.0
    assert _safe_optional_ratio(2.5) == 0.025
    assert _safe_optional_ratio(150.0) == 1.0
    assert _safe_optional_ratio("85") == 0.85
    assert _safe_optional_ratio("85%") == 0.85
    assert _safe_optional_ratio("bad") is None
    assert _safe_optional_ratio(0.88) == pytest.approx(0.88)

    assert _safe_optional_score(float("inf")) is None
    assert _safe_optional_score(float("-inf")) is None
    assert _safe_optional_score(float("nan")) is None
    assert _safe_optional_score(True) is None
    assert _safe_optional_float(float("inf")) is None
    assert _safe_optional_bool(float("inf")) is None
    assert _safe_bool(float("nan"), False) is False
    assert _safe_bool("invalid", True) is True
    assert _safe_int(float("inf"), 7) == 7
    assert _safe_float(float("inf"), 1.5) == 1.5

    # Direct VideoDigest construction with dirty values is sanitized
    d = VideoDigest(
        platform="douyin",
        media_id="7341234567890123456",
        is_sponsored=1,
        is_pure_ad=0,
        sponsored_ratio=float("inf"),
        self_score=float("inf"),
        should_share_qq=float("nan"),
    )
    assert d.is_sponsored is True
    assert d.is_pure_ad is False
    assert d.sponsored_ratio is None
    assert d.self_score is None
    assert d.should_share_qq is None

    # parse_digest_response handles dirty is_sponsored & sponsored_ratio
    media = VideoMedia(
        platform="bilibili",
        media_id="BV1Dirty0001",
        bvid="BV1Dirty0001",
        title="脏值测试",
        duration_ms=30_000,
        author=VideoAuthor(uid="1", nickname="UP"),
    )
    dirty_json = json.dumps(
        {
            "summary": "正常总结内容",
            "visual_highlights": ["[画面] 测试镜头"],
            "visual_observed": True,
            "is_sponsored": "maybe-not-bool",
            "sponsored_ratio": "NaN",
        },
        ensure_ascii=False,
    )
    parsed = parse_digest_response(
        dirty_json,
        media,
        mode_used="native_video_gemini",
        confidence="high",
        analysis_depth="standard",
        provider_id="gem",
    )
    assert parsed.is_sponsored is False
    assert parsed.sponsored_ratio is None

    # "70%" string ratio triggers neutral sponsorship inference when is_sponsored omitted
    pct_json = json.dumps(
        {
            "summary": "正常总结内容",
            "visual_highlights": ["[画面] 测试镜头"],
            "visual_observed": True,
            "sponsored_ratio": "70%",
        },
        ensure_ascii=False,
    )
    parsed_pct = parse_digest_response(
        pct_json,
        media,
        mode_used="native_video_gemini",
        confidence="high",
        analysis_depth="standard",
        provider_id="gem",
    )
    assert parsed_pct.sponsored_ratio == pytest.approx(0.7)
    assert parsed_pct.is_sponsored is True


@pytest.mark.asyncio
async def test_decision_provider_generalization_including_vllm_d3_mini_and_error_redaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1) vllm-d3-mini style system_one_decision provider (advertised max_questions=16) works in ad_filter
    seen_q: list[int] = []

    def _handler(questions: dict[str, Any], _state: Any, _req: Any) -> dict[str, Any]:
        seen_q.append(len(questions))
        return {k: _HostBooleanAns(probability=0.05) for k in questions}

    vllm_prov = _FakeDecisionProvider(
        "local-d3-mini",
        ptype="system_one_decision",
        model="vllm-d3-mini-Q4_K_M",
        supports_multimodal=True,
        handler=_handler,
    )
    dc = AstrBotDecisionClient(
        context=None,
        config=WatchConfig(decision_provider_id="local-d3-mini"),
        runtime_types=_fake_runtime_types(),
        mock_providers=[vllm_prov],
    )
    enabled, source_tag, max_q, require_fast = _resolve_decision_ad_filter_profile(dc, "taste_and_gate")
    assert enabled is True
    assert source_tag == "decision"
    assert max_q == 16
    assert require_fast is False

    lines = [f"[00:{i:02d}] 这是一句普通科普讲解内容，讨论猫咪与日常家居布置技巧。" for i in range(25)]
    res = await filter_sponsored_segments_async(
        lines,
        title="猫咪家居小知识",
        desc="正常科普",
        decision_client=dc,
    )
    assert res.source == "decision"
    assert len(seen_q) == 1
    assert seen_q[0] <= 16
    assert res.removed_count == 0

    # 2) Exception during ask_batch redacts API key / Bearer tokens in debug log
    captured_logs: list[str] = []

    class _LeakyFailClient:
        def is_available_for(self, _scene: str) -> bool:
            return True

        def inspect_catalog(self) -> dict[str, Any]:
            return {
                "effective_provider_inst": vllm_prov,
                "effective_decision_provider_id": "local-d3-mini",
                "available": True,
            }

        async def ask_batch(self, **_kw: Any) -> Any:
            fake_key = "AIza" + "LeakKey" + "1234567890abcd"
            raise RuntimeError(f"relay failed: ?key={fake_key} Authorization: Bearer tok_super_secret")

    orig_debug = understand_mod.logger.debug
    # Patch ad_filter logger via monkeypatch fixture alternative: attach handler list
    import video_watch.media.ad_filter as ad_filter_mod

    monkeypatch_list: list[Any] = []

    def _cap(msg: Any, *a: Any, **_kw: Any) -> None:
        try:
            captured_logs.append(str(msg) % a if a else str(msg))
        except Exception:
            captured_logs.append(f"{msg} {a}")

    orig_ad_debug = ad_filter_mod.logger.debug
    ad_filter_mod.logger.debug = _cap  # type: ignore[assignment]
    try:
        res_fb = await filter_sponsored_segments_async(
            "评论区置顶领券下单立减 " * 8,
            title="好物分享",
            desc="领券购买",
            decision_client=_LeakyFailClient(),
        )
    finally:
        ad_filter_mod.logger.debug = orig_ad_debug  # type: ignore[assignment]
    assert res_fb.source == "regex"
    joined = "\n".join(captured_logs)
    assert ("AIza" + "LeakKey" + "1234567890abcd") not in joined
    assert "tok_super_secret" not in joined
    assert "***" in joined


@pytest.mark.asyncio
async def test_allow_pure_ad_skip_false_never_skips_in_precheck_or_decision_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_google_genai(monkeypatch)
    fake_mp4 = tmp_path / "reactive_ad.mp4"
    fake_mp4.write_bytes(_FAKE_MP4_BYTES)
    monkeypatch.setattr(
        understand_mod,
        "compress_for_native_video",
        lambda src, dst, **_kw: _async_val(dst.write_bytes(src.read_bytes()) and dst or dst),
    )

    # Pre-check pure-ad subtitles + DecisionProvider says commercial ad, yet allow_pure_ad_skip=False
    # must run full VLM understand and return is_pure_ad=False, is_sponsored=True, cacheable=True.
    vlm_calls = 0

    async def _gen_vlm(**_kw: Any) -> Any:
        nonlocal vlm_calls
        vlm_calls += 1
        payload = json.dumps(
            {
                "summary": "用户主动点播的降噪耳机开箱视频",
                "visual_highlights": ["[画面] 主播展示耳机包装与参数"],
                "visual_observed": True,
                "is_sponsored": True,
                "sponsored_ratio": 0.95,
            },
            ensure_ascii=False,
        )
        return _FakeGeminiResult([(payload, False)], tokens=200)

    def _dec_handler(_q: dict[str, Any], _s: Any, _r: Any) -> dict[str, Any]:
        return {
            "persona_affinity": types.SimpleNamespace(choice="neutral", probability=0.6, probabilities={"neutral": 0.6}),
            "calibrated_score": types.SimpleNamespace(score=5.0, legend={}, probabilities={}),
            "is_commercial_ad": _HostBooleanAns(probability=0.98),
            "should_share_qq": _HostBooleanAns(probability=0.2),
            "worth_companion_memory": _HostBooleanAns(probability=0.2),
        }

    dec_prov = _FakeDecisionProvider(
        "dec_vllm",
        ptype="system_one_decision",
        model="vllm-d3-mini-Q4_K_M",
        supports_multimodal=False,
        handler=_dec_handler,
    )
    dc = AstrBotDecisionClient(
        context=None,
        config=WatchConfig(decision_provider_id="dec_vllm"),
        runtime_types=_fake_runtime_types(),
        mock_providers=[dec_prov],
    )
    eng = VideoUnderstandingEngine(
        _FakeContext([_FakeGeminiProvider("gem_react", _gen_vlm)]),
        WatchConfig(provider_id="gem_react", enable_ad_filter=True),
        decision_client=dc,
    )
    media = VideoMedia(
        platform="bilibili",
        media_id="BV1ReactAd01",
        bvid="BV1ReactAd01",
        title="降噪耳机开箱",
        subtitles=["[00:01] 评论区置顶领券下单立减", "[00:05] 点击下方链接购买", "[00:10] 专属优惠码报暗号减200"],
        duration_ms=40_000,
        author=VideoAuthor(uid="1", nickname="数码UP"),
    )
    digest = await eng.understand(media, local_video_path=fake_mp4, allow_pure_ad_skip=False)
    assert vlm_calls == 1
    assert digest.is_pure_ad is False
    assert digest.is_sponsored is True
    assert digest.cacheable is True
    assert "降噪耳机" in digest.summary


# ---------------------------------------------------------------------------
# 6. Token Usage Metering & Web Dashboard Contract
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_three_wire_retry_and_decision_provider_usage_metering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1) 3-wire retry records one call per wire attempt with no duplicate model_key
    recorded: list[dict[str, Any]] = []

    async def _fake_record(**kwargs: Any) -> None:
        recorded.append(kwargs)

    monkeypatch.setattr(understand_mod, "record_llm_call", _fake_record)

    attempts = 0

    async def _wire_err_then_ok(**kwargs: Any) -> Any:
        nonlocal attempts
        attempts += 1
        part = kwargs["messages"][1]["content"][1]
        if attempts == 1:
            raise _WireStatusError("Error code: 422 - unknown variant video_url", 422)
        return types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(
                    message=types.SimpleNamespace(
                        content=json.dumps({"summary": "成功", "visual_highlights": ["[画面] ok"], "visual_observed": True}, ensure_ascii=False)
                    )
                )
            ],
            usage=types.SimpleNamespace(prompt_tokens=3200, total_tokens=3300),
        )

    prov = _make_oai_chat_provider(
        "relay/wire-test",
        model="qwen3-vl-30b",
        api_base="https://relay.example/v1",
        create_fn=_wire_err_then_ok,
    )
    eng = VideoUnderstandingEngine(_FakeContext([prov]), WatchConfig())
    text, _tok = await eng._call_openai_compat_video(
        prov, _FAKE_MP4_BYTES, "看视频", max_output_tokens=2048, timeout_override_s=15.0
    )
    assert "成功" in text
    assert len(recorded) == 2
    assert [r["status"] for r in recorded] == ["error", "ok"]
    assert all(r["provider_id"] == "relay/wire-test" and r["model_name"] == "qwen3-vl-30b" for r in recorded)

    # Ensure split_model_identity does not duplicate provider prefix in model_key
    from video_watch.usage_tracker import format_model_key

    assert format_model_key("relay/wire-test", "qwen3-vl-30b") == "relay/wire-test/qwen3-vl-30b"
    assert format_model_key("relay", "relay/qwen3-vl-30b") == "relay/qwen3-vl-30b"


def test_video_wire_format_schema_api_dashboard_contract_and_modal_scroll_lock() -> None:
    schema = json.loads((PLUGIN_ROOT / "_conf_schema.json").read_text(encoding="utf-8"))
    wire_meta = schema["understanding"]["items"]["video_wire_format"]
    assert wire_meta["options"] == ["auto", "video_url", "input_video", "image_url"]
    assert wire_meta["default"] == "auto"

    # API validation accepts all 4 options and rejects invalid values
    for opt in ("auto", "video_url", "input_video", "image_url"):
        assert _validate_config_value("understanding", "video_wire_format", opt, wire_meta) == opt
    with pytest.raises(ValueError, match="仅支持以下选项"):
        _validate_config_value("understanding", "video_wire_format", "bogus_wire", wire_meta)

    # Full config view and status expose video_wire_format
    class _FakePlugin:
        def __init__(self) -> None:
            self.config: dict[str, Any] = {"understanding": {"video_wire_format": "input_video"}}

    api = VideoWatchWebAPI(_FakePlugin())  # type: ignore[arg-type]
    view = api._build_full_config_view()
    assert view["understanding"]["video_wire_format"] == "input_video"

    # Dashboard HTML exposes data-cfg select with all 4 options
    html = (PLUGIN_ROOT / "views" / "dashboard" / "index.html").read_text(encoding="utf-8")
    assert 'data-cfg="understanding.video_wire_format"' in html
    for opt in ("auto", "video_url", "input_video", "image_url"):
        assert f'value="{opt}"' in html

    # Dashboard JS initializes, normalizes, and binds via generic [data-cfg] form logic
    app_js = (PLUGIN_ROOT / "views" / "dashboard" / "app.js").read_text(encoding="utf-8")
    assert 'video_wire_format: "auto"' in app_js
    assert 'cfg.understanding.video_wire_format = "auto"' in app_js
    assert 'form.querySelectorAll("[data-cfg]")' in app_js
    assert 'form.querySelectorAll("[data-cfg]").forEach((el) => {' in app_js

    # Modal background scroll lock CSS + all 3 modals hidden by default and released via hidden toggles
    css = (PLUGIN_ROOT / "views" / "dashboard" / "styles.css").read_text(encoding="utf-8")
    assert re.search(
        r"html:has\(\.modal-backdrop:not\(\[hidden\]\)\),\s*body:has\(\.modal-backdrop:not\(\[hidden\]\)\)\s*\{[^}]*overflow:\s*hidden;",
        css,
        flags=re.S,
    )
    for mid in ("qr-modal", "confirm-modal", "history-detail-modal"):
        assert f'id="{mid}" class="modal-backdrop" hidden' in html
    # All close paths set hidden = true (closeConfirm / closeQrModal / closeHistoryDetailModal + ESC handler)
    assert '$("confirm-modal").hidden = true;' in app_js
    assert '$("qr-modal").hidden = true;' in app_js
    assert "modal.hidden = true;" in app_js
    assert 'if (ev.key === "Escape")' in app_js
    assert "state.qr.runToken += 1;" in app_js
    # Error/catch path in startQrSession & pollQrOnce preserves valid modal open state; close paths all use hidden
    assert '/\\.modal-backdrop:not\\(\\[hidden\\]\\)/' not in app_js


def test_shard_a_redline_hygiene_zero_bom_lf_no_banned_imports() -> None:
    shard_files = [
        "video_watch/media/__init__.py",
        "video_watch/media/ad_filter.py",
        "video_watch/media/extractor.py",
        "video_watch/media/understand.py",
        "video_watch/models.py",
        "main.py",
        "video_watch/web/api.py",
        "views/dashboard/app.js",
        "views/dashboard/index.html",
        "views/dashboard/styles.css",
        "_conf_schema.json",
    ]
    for rel in shard_files:
        data = (PLUGIN_ROOT / rel).read_bytes()
        assert not data.startswith(b"\xef\xbb\xbf"), f"{rel} contains UTF-8 BOM"
        text = data.decode("utf-8")
        assert "logging.getLogger" not in text, f"{rel} must use astrbot.api.logger"
        assert "tempfile.gettempdir" not in text, f"{rel} must not use tempfile.gettempdir()"
        assert "tiktoken" not in text, f"{rel} must not reference tiktoken"
        assert "stream=True" not in text, f"{rel} must not use streaming LLM calls"
    # Files modified/created in this Shard A pass must be strictly LF
    for rel in (
        "video_watch/media/ad_filter.py",
        "video_watch/media/understand.py",
        "video_watch/models.py",
        "tests/test_pr73_75_media_hardening.py",
    ):
        text = (PLUGIN_ROOT / rel).read_bytes().decode("utf-8")
        assert "\r\n" not in text, f"{rel} contains CRLF (must be LF)"
