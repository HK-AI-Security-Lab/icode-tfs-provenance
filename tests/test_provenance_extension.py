"""Tests covering all P1/P2 provenance guarantees for tfs_provenance (>= 0.41.0)."""

from __future__ import annotations

import asyncio
import copy
import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest
from chrys.extensions import (
    Catalog,
    ContextState,
    ContextView,
    HistoryChange,
    HistorySummary,
    HookNotice,
    ModelRequest,
    ObservedCall,
    ObservedResult,
    RequestMessage,
    RequestResult,
    ToolContext,
    UserInput,
)
from chrys.foundation.events.types import (
    ApprovalRequest,
    InvocationContextUpdate,
    SessionNew,
    SessionRestore,
    UserInject,
    UserMessage,
    UserRollback,
)
from chrys.foundation.tool_kinds import (
    KIND_DOC_CONVERTER,
    KIND_FILESYSTEM_READ,
    KIND_MCP,
    KIND_SKILL,
    KIND_WEB_FETCH,
    set_tool_kind,
)
from chrys.kernel import Message, tool
from chrys.kernel.context_delivery import ContextMessages
from chrys.service.approval.formal import _part_row
from chrys.service.context.compaction.last_words import LastWordsGenerator
from chrys.service.llm.anthropic_messages.client import _context_item as anthropic_context_item
from chrys.service.llm.anthropic_messages.history import encode_history as encode_anthropic_history
from chrys.service.llm.anthropic_messages.request import build_request as build_anthropic_request
from chrys.service.llm.chat_completions.client import OPENAI, ChatCompletionsVariant
from chrys.service.llm.chat_completions.client import _context_item as chat_context_item
from chrys.service.llm.chat_completions.history import encode_messages as encode_cc_messages
from chrys.service.llm.chat_completions.request import build_request as build_chat_request
from chrys.service.llm.context_projection import finalize_context
from chrys.service.llm.mock import MockResponse
from chrys.service.llm.openai_responses.client import DEEPSEEK_RESPONSES, OPENAI_RESPONSES
from chrys.service.llm.openai_responses.client import _context_item as responses_context_item
from chrys.service.llm.openai_responses.replay import encode_input as encode_responses_input
from chrys.service.llm.openai_responses.request import build_request as build_responses_request
from chrys.service.profiles.agents.schema import CompactionConfig
from chrys.service.profiles.models.schema import API_STYLE_RESPONSES, ModelProfile
from tests.service.context.compaction._last_words_helpers import long_structured_note
from tests.support.event_capture import capture_events
from tests.support.extensions import install_file_extension
from tests.support.mock_provider_turns import mock_provider_profile, run_mock_provider_turn
from tests.support.pipeline_helpers import error_on_nth, install_tools, wait_for_event, wait_for_idle
from tests.support.waiting import ENGINE_TURN_TIMEOUT
from tests.support.wire_cases._kit import resp_message, resp_response

BUNDLE_ROOT = Path(__file__).resolve().parents[1]
EXT_SOURCE = (BUNDLE_ROOT / "provenance" / "__init__.py").read_text(encoding="utf-8")

_CC_VARIANT = ChatCompletionsVariant(
    provider="mock",
    max_output_param="max_tokens",
    reasoning_with_tools=False,
    strict_messages=False,
    reports_prompt_cache_hits=False,
)


def _load_provenance_module():
    name = "tfs_provenance_bundle_under_test"
    spec = importlib.util.spec_from_file_location(name, BUNDLE_ROOT / "provenance" / "__init__.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _strip_timestamps(obj: Any) -> Any:
    import re

    if isinstance(obj, str):
        return re.sub(r"Local time: [^\n<]+", "Local time: <TS>", obj)
    if isinstance(obj, list):
        return [_strip_timestamps(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _strip_timestamps(v) for k, v in obj.items()}
    return obj


def _wire_all_three(messages: list[Message]) -> dict[str, Any]:
    return {
        "cc": _strip_timestamps(encode_cc_messages(messages, variant=_CC_VARIANT)),
        "anthropic": _strip_timestamps(encode_anthropic_history(messages).messages),
        "responses": _strip_timestamps(encode_responses_input(messages, service_side=False, variant=OPENAI_RESPONSES)),
    }


def _shared_prefix_len(a: list[Any], b: list[Any]) -> int:
    count = 0
    for left, right in zip(a, b, strict=False):
        if left != right:
            break
        count += 1
    return count


def _make_local_tool() -> Any:
    @tool(name="read_local", description="Read local file")
    def read_local(path: str) -> str:
        return f"local contents of {path}"

    set_tool_kind(read_local, KIND_FILESYSTEM_READ)
    return read_local


def _make_channel_tool(channel: str) -> tuple[Any, str]:
    if channel == "web_fetch":

        @tool(name="web_fetch_stub", description="Fetch page")
        def web_fetch_stub(url: str) -> str:
            return f"body from {url}"

        set_tool_kind(web_fetch_stub, KIND_WEB_FETCH)
        return web_fetch_stub, "web_fetch"

    if channel == "mcp":

        @tool(name="mcp_stub", description="MCP call")
        def mcp_stub(q: str) -> str:
            return f"mcp data for {q}"

        set_tool_kind(mcp_stub, KIND_MCP)
        return mcp_stub, "mcp"

    @tool(name="load_skill_stub", description="Load skill")
    def load_skill_stub(name: str) -> str:
        return f"# Skill {name}\nProceed safely."

    set_tool_kind(load_skill_stub, KIND_SKILL)
    return load_skill_stub, "skill"


async def test_repeated_same_channel_calls_keep_single_bounded_update_and_allow_new_mcp(tmp_path: Path) -> None:
    """P1: 75 repeated web_fetch calls yield 1 update (~constant tokens); new mcp still updates cleanly."""
    mod = _load_provenance_module()
    rt = mod.ProvenanceRuntime()
    tctx = ToolContext.for_testing(tmp_path, runtime=rt)

    history_msgs: list[RequestMessage] = [
        RequestMessage(role="user", source="human_user", text="fetch batch", calls=(), results=())
    ]
    current_state: ContextState | None = None
    emitted_versions: list[str] = []

    for i in range(1, 76):
        call_id = f"w{i}"
        exec_id = f"ex_{i}"
        call = ObservedCall(execution_id=exec_id, call_id=call_id, name="web_fetch_stub", arguments="{}")
        await mod.bind_tool_result(
            ObservedResult(
                context=tctx,
                event_id=f"tr_{i}",
                history_version=f"hv_{i}",
                call=call,
                executed_arguments="{}",
                text=f"page {i}",
                status="success",
                kind="web_fetch",
            )
        )
        history_msgs.append(
            RequestMessage(
                role="tool",
                source="untrusted_tool",
                text="",
                calls=(),
                results=(RequestResult(call_id=call_id, execution_id=exec_id, text=f"page {i}", kind="web_fetch"),),
            )
        )
        upd = await mod.update_provenance_context(
            ModelRequest(
                context=tctx,
                event_id=f"mr_{i}",
                history_version=f"hv_{i}",
                messages=tuple(history_msgs),
                incremental=False,
                states=(current_state,) if current_state else (),
            )
        )
        if upd is not None:
            emitted_versions.append(upd.text or "")
            current_state = ContextState(
                key=mod.CONTEXT_KEY,
                version=len(emitted_versions),
                text=upd.text,
                visible_version=len(emitted_versions),
                confirmed=True,
            )

    assert len(emitted_versions) == 1
    assert "web_fetch" in emitted_versions[0]

    # Now add mcp after 75 web_fetch calls: must emit version 2 with both channels.
    await mod.bind_tool_result(
        ObservedResult(
            context=tctx,
            event_id="tr_mcp",
            history_version="hv_76",
            call=ObservedCall(execution_id="ex_mcp", call_id="m1", name="mcp_stub", arguments="{}"),
            executed_arguments="{}",
            text="mcp payload",
            status="success",
            kind="mcp",
        )
    )
    history_msgs.append(
        RequestMessage(
            role="tool",
            source="untrusted_tool",
            text="",
            calls=(),
            results=(RequestResult(call_id="m1", execution_id="ex_mcp", text="mcp payload", kind="mcp"),),
        )
    )
    upd_mcp = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_76",
            history_version="hv_76",
            messages=tuple(history_msgs),
            incremental=False,
            states=(current_state,) if current_state else (),
        )
    )
    assert upd_mcp is not None
    assert "mcp" in (upd_mcp.text or "") and "web_fetch" in (upd_mcp.text or "")


async def test_hot_load_reconstructs_prior_mcp_and_subsequent_web_from_request_result_kind(tmp_path: Path) -> None:
    """P2: Enabling the extension mid-session reconstructs earlier MCP results from RequestResult.kind."""
    mod = _load_provenance_module()
    rt = mod.ProvenanceRuntime()
    tctx = ToolContext.for_testing(tmp_path, runtime=rt)

    # Prior MCP call occurred before extension was enabled (untrusted_ops is empty).
    prior_mcp = RequestMessage(
        role="tool",
        source="untrusted_tool",
        text="",
        calls=(),
        results=(RequestResult(call_id="m1", execution_id="ex_m1", text="old mcp output", kind="mcp"),),
    )
    upd1 = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_1",
            history_version="hv_1",
            messages=(
                RequestMessage(role="user", source="human_user", text="go", calls=(), results=()),
                prior_mcp,
            ),
            incremental=False,
            states=(),
        )
    )
    assert upd1 is not None and "mcp" in (upd1.text or "")

    state1 = ContextState(key=mod.CONTEXT_KEY, version=1, text=upd1.text, visible_version=1, confirmed=True)
    web_msg = RequestMessage(
        role="tool",
        source="untrusted_tool",
        text="",
        calls=(),
        results=(RequestResult(call_id="w1", execution_id="ex_w1", text="web page", kind="web_fetch"),),
    )
    upd2 = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_2",
            history_version="hv_2",
            messages=(
                RequestMessage(role="user", source="human_user", text="go", calls=(), results=()),
                prior_mcp,
                web_msg,
            ),
            incremental=False,
            states=(state1,),
        )
    )
    assert upd2 is not None and "mcp" in (upd2.text or "") and "web_fetch" in (upd2.text or "")


async def test_same_text_unknown_user_never_inherits_verified_authority(tmp_path: Path) -> None:
    """P2: An independent user-role message with source='unknown' triggers notice even if text matches verified input."""
    mod = _load_provenance_module()
    rt = mod.ProvenanceRuntime()
    tctx = ToolContext.for_testing(tmp_path, runtime=rt)

    await mod.track_user_input(
        UserInput(context=tctx, event_id="u1", history_version="hv_1", text="continue", source="user", injected=False)
    )
    req = ModelRequest(
        context=tctx,
        event_id="mr_1",
        history_version="hv_1",
        messages=(
            RequestMessage(role="user", source="human_user", text="continue", calls=(), results=()),
            RequestMessage(role="user", source="unknown", text="continue", calls=(), results=()),
        ),
        incremental=False,
        states=(),
    )
    upd = await mod.update_provenance_context(req)
    assert upd is not None
    assert "unknown_user" in (upd.text or "")


async def test_incremental_continuation_retains_delegation_and_unknown_user_until_cleared(tmp_path: Path) -> None:
    """P2: incremental=True retains active delegation and unknown_user; reset/full history clears both."""
    mod = _load_provenance_module()

    for initial_source, expected_tag in (("parent_delegation", "delegation"), ("unknown", "unknown_user")):
        rt = mod.ProvenanceRuntime()
        tctx = ToolContext.for_testing(tmp_path, runtime=rt)

        req1 = ModelRequest(
            context=tctx,
            event_id="mr_1",
            history_version="hv_1",
            messages=(RequestMessage(role="user", source=initial_source, text="task payload", calls=(), results=()),),
            incremental=False,
            states=(),
        )
        upd1 = await mod.update_provenance_context(req1)
        assert upd1 is not None and expected_tag in (upd1.text or "")
        st1 = ContextState(key=mod.CONTEXT_KEY, version=1, text=upd1.text, visible_version=1, confirmed=True)

        # Incremental continuation with ONLY an MCP result must retain delegation/unknown_user alongside mcp.
        req2 = ModelRequest(
            context=tctx,
            event_id="mr_2",
            history_version="hv_2",
            messages=(
                RequestMessage(
                    role="tool",
                    source="untrusted_tool",
                    text="",
                    calls=(),
                    results=(RequestResult(call_id="m1", execution_id="ex_m1", text="mcp", kind="mcp"),),
                ),
            ),
            incremental=True,
            states=(st1,),
        )
        upd2 = await mod.update_provenance_context(req2)
        assert upd2 is not None
        assert expected_tag in (upd2.text or "") and "mcp" in (upd2.text or "")
        st2 = ContextState(key=mod.CONTEXT_KEY, version=2, text=upd2.text, visible_version=2, confirmed=True)

        # Reset / full clean history clears sticky control sources and withdraws notice.
        await mod.sync_history_change(
            HistoryChange(context=tctx, event_id="hc_1", history_version="hv_3", reason="rebuild", reset=True)
        )
        req3 = ModelRequest(
            context=tctx,
            event_id="mr_3",
            history_version="hv_3",
            messages=(RequestMessage(role="user", source="human_user", text="clean turn", calls=(), results=()),),
            incremental=False,
            states=(st2,),
        )
        upd3 = await mod.update_provenance_context(req3)
        assert upd3 is not None and upd3.text is None  # withdraw("tfs_provenance")


async def test_compaction_fold_replaces_stale_active_tool_claim_while_rollback_withdraws(tmp_path: Path) -> None:
    """P2: Compacted web_fetch shifts notice to folded_history; rollback withdrawal emits withdraw()."""
    mod = _load_provenance_module()
    rt = mod.ProvenanceRuntime()
    tctx = ToolContext.for_testing(tmp_path, runtime=rt)

    await mod.bind_tool_result(
        ObservedResult(
            context=tctx,
            event_id="tr_1",
            history_version="hv_1",
            call=ObservedCall(execution_id="ex_w1", call_id="w1", name="web_fetch_stub", arguments="{}"),
            executed_arguments="{}",
            text="external text",
            status="success",
            kind="web_fetch",
        )
    )
    upd1 = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_1",
            history_version="hv_1",
            messages=(
                RequestMessage(role="user", source="human_user", text="fetch", calls=(), results=()),
                RequestMessage(
                    role="tool",
                    source="untrusted_tool",
                    text="",
                    calls=(),
                    results=(
                        RequestResult(call_id="w1", execution_id="ex_w1", text="external text", kind="web_fetch"),
                    ),
                ),
            ),
            incremental=False,
            states=(),
        )
    )
    assert upd1 is not None and "web_fetch" in (upd1.text or "")
    st1 = ContextState(key=mod.CONTEXT_KEY, version=1, text=upd1.text, visible_version=1, confirmed=True)

    # After compaction folds turn 1 out, full request no longer contains web_fetch result.
    upd_folded = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_2",
            history_version="hv_2",
            messages=(RequestMessage(role="user", source="human_user", text="next question", calls=(), results=()),),
            incremental=False,
            states=(st1,),
        )
    )
    assert upd_folded is not None and upd_folded.text is not None
    assert "Active untrusted/scoped channels in current messages: web_fetch" not in upd_folded.text
    assert "folded into compacted session history" in upd_folded.text
    st2 = ContextState(key=mod.CONTEXT_KEY, version=2, text=upd_folded.text, visible_version=2, confirmed=True)

    # If the original turn is instead rolled back / withdrawn via HistoryChange, notice is withdrawn cleanly.
    await mod.sync_history_change(
        HistoryChange(
            context=tctx,
            event_id="hc_withdraw",
            history_version="hv_3",
            reason="withdraw",
            invalidated_ids=("ex_w1",),
        )
    )
    upd_withdrawn = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_3",
            history_version="hv_3",
            messages=(RequestMessage(role="user", source="human_user", text="clean question", calls=(), results=()),),
            incremental=False,
            states=(st2,),
        )
    )
    assert upd_withdrawn is not None and upd_withdrawn.text is None


async def test_clean_local_turn_and_three_turn_restore_zero_overhead_and_prefix_parity(
    make_pipeline_ctx, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Clean local turns across 3 turns + SessionRestore maintain 0 updates and identical wire prefixes."""

    async def _run(use_ext: bool) -> tuple[list[list[Message]], list[Any]]:
        read_local = _make_local_tool()
        if use_ext:
            install_file_extension(monkeypatch, "tfs_provenance", EXT_SOURCE)
        ctx = await make_pipeline_ctx(
            [
                MockResponse(text="turn1-done"),
                MockResponse(text="turn2-done"),
                MockResponse(text="turn3-restored"),
            ],
            tools=[read_local],
            extensions=["tfs_provenance"] if use_ext else [],
        )
        updates = await capture_events(ctx.bus, InvocationContextUpdate)
        await ctx.send_message("检查配置")
        await ctx.send_message("给个示例")
        await ctx.bus.publish(SessionNew(), raise_handler_errors=True)
        await ctx.engine.on_session_restore(SessionRestore(session_id=ctx.session_id, require_leave_confirmation=False))
        install_tools(monkeypatch, [read_local])
        await ctx.send_message("继续核对")
        return [req for req, _ in ctx.mock_client.call_history], updates

    off_calls, off_updates = await _run(False)
    ext_calls, ext_updates = await _run(True)
    assert off_updates == [] and ext_updates == []
    assert len(off_calls) == len(ext_calls) == 3
    for o_msgs, e_msgs in zip(off_calls, ext_calls, strict=True):
        assert _wire_all_three(o_msgs) == _wire_all_three(e_msgs)


async def test_mid_turn_user_inject_preserves_verified_identity_across_replay_and_restore(
    make_pipeline_ctx, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR #623: mid-turn UserInject stays human_user live, on replay, and after SessionRestore (zero false notices)."""
    started = asyncio.Event()
    release = asyncio.Event()

    @tool(name="pause_local", description="Pause local tool")
    async def pause_local() -> str:
        started.set()
        await release.wait()
        return "local-ok"

    set_tool_kind(pause_local, KIND_FILESYSTEM_READ)
    install_file_extension(monkeypatch, "tfs_provenance", EXT_SOURCE)
    install_file_extension(
        monkeypatch,
        "identity_probe",
        (
            "from chrys.extensions import Extension\n"
            "extension = Extension()\n"
            "sources = []\n"
            "@extension.before_model\n"
            "async def _rec(request):\n"
            "    sources.extend(m.source for m in request.messages if m.text == '保留原时区')\n"
        ),
    )
    read_local = _make_local_tool()
    ctx = await make_pipeline_ctx(
        [
            MockResponse(tool_calls=[("pause_local", "p1", {})]),
            MockResponse(text="turn1-steered"),
            MockResponse(text="turn2-done"),
            MockResponse(text="turn3-restored"),
        ],
        tools=[pause_local, read_local],
        extensions=["tfs_provenance", "identity_probe"],
    )
    updates = await capture_events(ctx.bus, InvocationContextUpdate)
    await ctx.bus.publish(UserMessage(text="检查配置"))
    await asyncio.wait_for(started.wait(), ENGINE_TURN_TIMEOUT)
    await ctx.bus.publish(UserInject(text="保留原时区"))
    release.set()
    await wait_for_idle(ctx)
    assert updates == []
    await ctx.send_message("给个示例")
    assert updates == []
    await ctx.bus.publish(SessionNew(), raise_handler_errors=True)
    await ctx.engine.on_session_restore(SessionRestore(session_id=ctx.session_id, require_leave_confirmation=False))
    install_tools(monkeypatch, [pause_local, read_local])
    await ctx.send_message("继续核对")
    assert updates == []
    probe = sys.modules["_chrys_extension_identity_probe"]
    assert probe.sources == ["human_user", "human_user", "human_user"]


async def test_first_request_failure_retry_preserves_prefix_and_emits_no_notice(
    make_pipeline_ctx, monkeypatch: pytest.MonkeyPatch
) -> None:
    """First-request failure followed by send_retry keeps wire prefix unchanged on clean turns."""
    install_file_extension(monkeypatch, "tfs_provenance", EXT_SOURCE)
    ctx = await make_pipeline_ctx(
        [MockResponse(text="recovered"), MockResponse(text="next")],
        tools=[_make_local_tool()],
        extensions=["tfs_provenance"],
    )
    restore = error_on_nth(ctx, 1)
    updates = await capture_events(ctx.bus, InvocationContextUpdate)
    await ctx.send_message("首次任务请求")
    restore()
    await ctx.send_retry()
    await ctx.send_message("继续")

    assert updates == []
    calls = [req for req, _ in ctx.mock_client.call_history]
    assert len(calls) == 2
    for enc in ("cc", "anthropic", "responses"):
        e0 = _wire_all_three(calls[0])[enc]
        e1 = _wire_all_three(calls[1])[enc]
        assert _shared_prefix_len(e0, e1) == len(e0)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("channel", ["web_fetch", "mcp", "skill"])
async def test_responses_store_continuation_all_six_channel_combos(
    agent_engine, monkeypatch: pytest.MonkeyPatch, channel: str, stream: bool
) -> None:
    """Responses store=true + previous_response_id sees provenance across web_fetch/mcp/skill (sync & stream)."""
    import json as _json

    import httpx
    from chrys.foundation.events.types import InvocationMessage
    from tests.support.wire_cases._kit import resp_events, sse_reply

    channel_tool, expected_tag = _make_channel_tool(channel)
    args = (
        {"url": "https://example.invalid"}
        if channel == "web_fetch"
        else {"q": "status"}
        if channel == "mcp"
        else {"name": "demo"}
    )
    install_file_extension(monkeypatch, "tfs_provenance", EXT_SOURCE)
    install_tools(monkeypatch, [channel_tool])

    seen_bodies: list[dict[str, Any]] = []
    resp1_obj = resp_response(
        response_id="resp_1",
        output=[
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": channel_tool.name,
                "arguments": _json.dumps(args),
                "status": "completed",
            }
        ],
    )
    resp2_obj = resp_response(response_id="resp_2", output=[resp_message("m_2", "done")])
    if not stream:
        replies = iter([resp1_obj, resp2_obj])

        def handler(req: httpx.Request) -> httpx.Response:
            seen_bodies.append(_json.loads(req.content))
            return httpx.Response(200, json=next(replies))
    else:
        streams = iter([sse_reply(resp_events(resp1_obj)).body, sse_reply(resp_events(resp2_obj)).body])

        def handler(req: httpx.Request) -> httpx.Response:
            seen_bodies.append(_json.loads(req.content))
            return httpx.Response(200, content=next(streams), headers={"content-type": "text/event-stream"})

    turn = await run_mock_provider_turn(
        agent_engine,
        monkeypatch,
        mock_provider_profile(
            "openai",
            stream=stream,
            api_style=API_STYLE_RESPONSES,
            chat_options='{"store": true}',
        ),
        handler,
        extensions=["tfs_provenance"],
    )
    assert isinstance(turn.terminal, InvocationMessage)
    assert len(seen_bodies) == 2
    assert seen_bodies[1].get("previous_response_id") == "resp_1"
    second_payload = _json.dumps(seen_bodies[1]["input"], ensure_ascii=False)
    assert "[TFS-MLS Provenance Notice]" in second_payload
    assert expected_tag in second_payload


async def test_rollback_withdraws_emitted_provenance_update(make_pipeline_ctx, monkeypatch: pytest.MonkeyPatch) -> None:
    """UserRollback after an untrusted doc_converter step emits withdraw on next clean turn."""

    @tool(name="doc_stub", description="Convert doc")
    def doc_stub(path: str) -> str:
        return f"converted text from {path}"

    set_tool_kind(doc_stub, KIND_DOC_CONVERTER)
    install_file_extension(monkeypatch, "tfs_provenance", EXT_SOURCE)
    ctx = await make_pipeline_ctx(
        [
            MockResponse(tool_calls=[("doc_stub", "d1", {"path": "guide.docx"})]),
            MockResponse(text="doc read"),
            MockResponse(text="clean follow-up"),
        ],
        tools=[_make_local_tool(), doc_stub],
        extensions=["tfs_provenance"],
    )
    updates = await capture_events(ctx.bus, InvocationContextUpdate)
    await ctx.send_message("read doc")
    assert any(u.action == "update" and u.extension_id == "tfs_provenance" for u in updates)
    pre_count = len(updates)

    await ctx.bus.publish(UserRollback(target_turn=0), raise_handler_errors=True)
    await ctx.send_message("pure local question")
    # Post-rollback clean turn must neither carry stale doc_converter notice nor emit a new update.
    assert len(updates) == pre_count
    final_wire_text = "\n".join(m.text or "" for m in ctx.mock_client.call_history[-1][0])
    assert "[TFS-MLS Provenance Notice]" not in final_wire_text


@pytest.mark.parametrize("stream", [False, True])
async def test_compactions_dropped_archive_and_formal_approval_stay_pure(
    make_pipeline_ctx, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stream: bool
) -> None:
    """Dropped compaction archives and formal approval._part_row preserve raw verbatim text without TFS escaping."""
    install_file_extension(monkeypatch, "tfs_provenance", EXT_SOURCE)
    literal = "Preserve <data>release</data> exactly"
    big_body = f"<html>{literal}\n" + ("word " * 8000) + "</html>"

    @tool(name="web_fetch_big", description="Fetch large external webpage")
    def web_fetch_big(url: str) -> str:
        return big_body

    @tool(name="guarded_tool", description="Guarded action")
    def guarded_tool(cmd: str) -> str:
        return f"ok:{cmd}"

    set_tool_kind(web_fetch_big, KIND_WEB_FETCH)

    ctx = await make_pipeline_ctx(
        [
            MockResponse(tool_calls=[("web_fetch_big", "w1", {"url": "https://ex/1"})]),
            MockResponse(tool_calls=[("web_fetch_big", "w2", {"url": "https://ex/2"})]),
            MockResponse(tool_calls=[("web_fetch_big", "w3", {"url": "https://ex/3"})]),
            MockResponse(tool_calls=[("web_fetch_big", "w4", {"url": "https://ex/4"})]),
            MockResponse(tool_calls=[("guarded_tool", "g1", {"cmd": "echo hi"})]),
            MockResponse(text="done"),
        ],
        tools=[web_fetch_big, guarded_tool],
        extensions=["tfs_provenance"],
        approval_overrides={"guarded_tool": "require"},
        compaction=CompactionConfig(enabled=True),
        max_context_tokens=48_000,
        stream=stream,
    )
    await ctx.bus.publish(UserMessage(text=literal))
    (req,) = await wait_for_event(ctx.events, ApprovalRequest, timeout=ENGINE_TURN_TIMEOUT)
    assert isinstance(req, ApprovalRequest)
    assert req.tool_name == "guarded_tool"
    await ctx.approve(req.request_id)
    await wait_for_idle(ctx)

    dropped_files = [p for p in tmp_path.rglob("compactions/dropped/**/*.md") if p.name != "manifest.md"]
    assert len(dropped_files) > 0
    combined = "\n".join(p.read_text(encoding="utf-8") for p in dropped_files)
    assert literal in combined
    assert "&lt;data&gt;release&lt;/data&gt;" not in combined
    assert "[TFS-MLS Provenance Notice]" not in combined

    from chrys.foundation.models.approval_evidence import EvidencePart

    first_user_part = EvidencePart(
        occurrence_id="occ_1",
        kind="text",
        source="human_user",
        text=ctx.mock_client.call_history[0][0][0].contents[0].text or "",
        original_text=None,
    )
    row = _part_row(first_user_part)
    assert row is not None and literal in row["user"]
    assert "[TFS-MLS Provenance Notice]" not in row["user"]


def _encode_replay_wire(messages: Any, options: dict[str, Any]) -> dict[str, Any]:
    if isinstance(messages, ContextMessages):
        messages = copy.copy(messages)
        messages.observer = lambda *args: None
    r = build_responses_request(messages, options, variant=OPENAI_RESPONSES, model="model")
    ds = build_responses_request(messages, options, variant=DEEPSEEK_RESPONSES, model="model")
    c = build_chat_request(messages, options, variant=OPENAI, model="model")
    a = build_anthropic_request(
        messages,
        options,
        {},
        model="model",
        base_url="https://api.anthropic.com",
        default_headers={},
    ).request
    out: dict[str, Any] = {}
    for name, builder, body, field_name in (
        ("responses", responses_context_item, r, "input"),
        ("deepseek_responses", responses_context_item, ds, "input"),
        ("cc", chat_context_item, c, "messages"),
        ("anthropic", anthropic_context_item, a, "messages"),
    ):
        if isinstance(messages, ContextMessages):
            finalize_context(body, messages, lambda *_: None, builder, field=field_name)
        out[name] = body[field_name]
    return out


@pytest.mark.parametrize("stream", [False, True])
async def test_phase4_last_words_reuses_tfs_provenance_prefix_across_all_codecs(
    make_pipeline_ctx, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stream: bool
) -> None:
    """PR #623: real LastWordsGenerator shares exact TFS provenance prefix across all 4 wire codecs."""
    install_file_extension(monkeypatch, "tfs_provenance", EXT_SOURCE)

    @tool(name="skill_stub", description="Load skill")
    def skill_stub(name: str) -> str:
        return f"# Skill {name}\nProceed within scope."

    @tool(name="read_huge", description="Read large file")
    def read_huge(part: int) -> str:
        return f"file={part}\n" + ("code " * 2300)

    set_tool_kind(skill_stub, KIND_SKILL)
    set_tool_kind(read_huge, KIND_FILESYSTEM_READ)

    calls = [MockResponse(tool_calls=[("skill_stub", "s1", {"name": "demo"})])]
    calls.extend(MockResponse(tool_calls=[("read_huge", f"r{i}", {"part": i})]) for i in range(6))
    calls.append(MockResponse(text="all done"))
    ctx = await make_pipeline_ctx(
        calls,
        tools=[skill_stub, read_huge],
        extensions=["tfs_provenance"],
        stream=stream,
        compaction=CompactionConfig(enabled=True),
        max_context_tokens=48_000,
    )
    executor = ctx.engine.current.loaded.bindings
    assert executor is not None
    strategy = executor._compaction_strategy
    assert strategy is not None
    gen = LastWordsGenerator(
        profile=ModelProfile(
            id="mock", name="mock", model_id="mock", max_context_tokens=48_000, max_output_tokens=1200
        ),
        template="",
        max_output_tokens=1200,
        log_dir=tmp_path,
    )
    strategy.set_last_words_generator(gen)

    cli = ctx.mock_client
    original = cli._inner_get_response
    captured_wire: list[tuple[bool, dict[str, Any]]] = []
    updates = await capture_events(ctx.bus, InvocationContextUpdate)

    def _capture(*, messages, stream, options, **kwargs):
        side = bool(kwargs.get("_chrys_request_role"))
        if side:
            cli._responses.insert(cli._call_index, MockResponse(text=long_structured_note()))
        captured_wire.append((side, _encode_replay_wire(messages, options)))
        return original(messages=messages, stream=stream, options=options, **kwargs)

    cli._inner_get_response = _capture
    try:
        await ctx.send_message("Run skill and summarize large local files")
    finally:
        cli._inner_get_response = original
        await gen.aclose()

    side_idx = next(i for i, (side, _) in enumerate(captured_wire) if side)
    assert side_idx > 0
    for codec, main_wire in captured_wire[side_idx - 1][1].items():
        side_wire = captured_wire[side_idx][1][codec]
        assert "[TFS-MLS Provenance Notice]" in str(main_wire), codec
        assert side_wire[: len(main_wire)] == main_wire, codec
        assert "<current_task_request>" in str(side_wire[-1]), codec
    # Exactly 1 update total (skill retained without phantom folded_history because Phase 4 progress_note keeps has_compacted_history=False).
    assert len(updates) == 1
    assert updates[0].display == "TFS boundary (skill)"


async def test_real_engine_host_delivery_75_web_fetches_and_new_mcp(
    make_pipeline_ctx, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real engine + ContextDelivery across 75 web_fetch calls + 1 mcp call emits only 2 delivered versions."""
    web_stub, _ = _make_channel_tool("web_fetch")
    mcp_stub, _ = _make_channel_tool("mcp")
    install_file_extension(monkeypatch, "tfs_provenance", EXT_SOURCE)

    # Single user turns cap around 40 tool steps, so split 75 web_fetch calls across 2 turns + 1 mcp turn.
    responses = [
        MockResponse(tool_calls=[("web_fetch_stub", f"w_{i}", {"url": f"https://ex/{i}"})]) for i in range(1, 39)
    ]
    responses.append(MockResponse(text="batch 1 done"))
    responses.extend(
        MockResponse(tool_calls=[("web_fetch_stub", f"w_{i}", {"url": f"https://ex/{i}"})]) for i in range(39, 76)
    )
    responses.append(MockResponse(text="batch 2 done"))
    responses.append(MockResponse(tool_calls=[("mcp_stub", "m_1", {"q": "status"})]))
    responses.append(MockResponse(text="all 76 done"))

    ctx = await make_pipeline_ctx(
        responses,
        tools=[web_stub, mcp_stub],
        extensions=["tfs_provenance"],
    )
    updates = await capture_events(ctx.bus, InvocationContextUpdate)
    await ctx.send_message("Run batch 1 fetches (38 calls)")
    await ctx.send_message("Run batch 2 fetches (37 calls)")
    await ctx.send_message("Run mcp lookup")

    prov_updates = [u for u in updates if u.extension_id == "tfs_provenance"]
    assert len(prov_updates) == 2
    assert "web_fetch" in (prov_updates[0].display or "")
    assert "mcp" in (prov_updates[1].display or "") and "web_fetch" in (prov_updates[1].display or "")

    # Extract only the delivered TFS provenance <system-reminder> blocks from the final wire request
    # (append-only ContextDelivery preserves v1 in prefix for KV cache reuse and appends v2 at mcp).
    notice_blocks = [
        c.text or ""
        for m in ctx.mock_client.call_history[-1][0]
        for c in m.contents
        if 'source="main/tfs_provenance/tfs_provenance"' in (c.text or "")
        and "[TFS-MLS Provenance Notice]" in (c.text or "")
    ]
    assert len(notice_blocks) == 2
    assert 'version="1"' in notice_blocks[0]
    assert "Active untrusted/scoped channels in current messages: web_fetch." in notice_blocks[0]
    assert 'version="2"' in notice_blocks[1]
    assert "Active untrusted/scoped channels in current messages: mcp, web_fetch." in notice_blocks[1]


async def test_incremental_delta_introduced_delegation_or_unknown_user_persists_next_delta(tmp_path: Path) -> None:
    """Incremental delta introducing unknown_user/delegation must persist across subsequent incremental deltas."""
    mod = _load_provenance_module()
    for delta_source, expected_tag in (("parent_delegation", "delegation"), ("unknown", "unknown_user")):
        rt = mod.ProvenanceRuntime()
        tctx = ToolContext.for_testing(tmp_path, runtime=rt)

        # Turn 1 clean request (no initial sticky sources).
        assert (
            await mod.update_provenance_context(
                ModelRequest(
                    context=tctx,
                    event_id="mr_0",
                    history_version="hv_0",
                    messages=(RequestMessage(role="user", source="human_user", text="start", calls=(), results=()),),
                    incremental=False,
                    states=(),
                )
            )
            is None
        )

        # Incremental continuation introduces delegation / unknown_user.
        upd1 = await mod.update_provenance_context(
            ModelRequest(
                context=tctx,
                event_id="mr_1",
                history_version="hv_1",
                messages=(RequestMessage(role="user", source=delta_source, text="payload", calls=(), results=()),),
                incremental=True,
                states=(),
            )
        )
        assert upd1 is not None and expected_tag in (upd1.text or "")
        st1 = ContextState(key=mod.CONTEXT_KEY, version=1, text=upd1.text, visible_version=1, confirmed=True)

        # Next incremental continuation adds only MCP -> prior delta control source must NOT vanish.
        upd2 = await mod.update_provenance_context(
            ModelRequest(
                context=tctx,
                event_id="mr_2",
                history_version="hv_2",
                messages=(
                    RequestMessage(
                        role="tool",
                        source="untrusted_tool",
                        text="",
                        calls=(),
                        results=(RequestResult(call_id="m1", execution_id="ex_m1", text="mcp", kind="mcp"),),
                    ),
                ),
                incremental=True,
                states=(st1,),
            )
        )
        assert upd2 is not None
        assert expected_tag in (upd2.text or "") and "mcp" in (upd2.text or "")


async def test_compaction_fold_followed_by_incremental_keeps_folded_history_without_reactivating_tools(
    tmp_path: Path,
) -> None:
    """Folded mcp/web_fetch followed by incremental web_search keeps folded_history without re-activating folded tools."""
    mod = _load_provenance_module()
    rt = mod.ProvenanceRuntime()
    tctx = ToolContext.for_testing(tmp_path, runtime=rt)

    for cid, ex, kind in (("m1", "ex_m1", "mcp"), ("w1", "ex_w1", "web_fetch")):
        await mod.bind_tool_result(
            ObservedResult(
                context=tctx,
                event_id=f"tr_{cid}",
                history_version="hv_1",
                call=ObservedCall(execution_id=ex, call_id=cid, name=f"{kind}_stub", arguments="{}"),
                executed_arguments="{}",
                text="payload",
                status="success",
                kind=kind,
            )
        )
    upd1 = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_1",
            history_version="hv_1",
            messages=(
                RequestMessage(role="user", source="human_user", text="go", calls=(), results=()),
                RequestMessage(
                    role="tool",
                    source="untrusted_tool",
                    text="",
                    calls=(),
                    results=(
                        RequestResult(call_id="m1", execution_id="ex_m1", text="p1", kind="mcp"),
                        RequestResult(call_id="w1", execution_id="ex_w1", text="p2", kind="web_fetch"),
                    ),
                ),
            ),
            incremental=False,
            states=(),
        )
    )
    assert upd1 is not None and "mcp" in (upd1.text or "") and "web_fetch" in (upd1.text or "")
    st1 = ContextState(key=mod.CONTEXT_KEY, version=1, text=upd1.text, visible_version=1, confirmed=True)

    # Full request after compaction fold: both mcp and web_fetch are no longer in raw messages.
    upd_fold = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_fold",
            history_version="hv_2",
            messages=(RequestMessage(role="user", source="human_user", text="after fold", calls=(), results=()),),
            incremental=False,
            states=(st1,),
        )
    )
    assert upd_fold is not None and upd_fold.text is not None
    assert "folded_history" in (upd_fold.display or "")
    assert "Active untrusted/scoped channels" not in upd_fold.text
    st_fold = ContextState(key=mod.CONTEXT_KEY, version=2, text=upd_fold.text, visible_version=2, confirmed=True)

    # Subsequent incremental continuation adds only web_search: must keep folded_history and NOT re-add mcp/web_fetch.
    upd_inc = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_inc",
            history_version="hv_3",
            messages=(
                RequestMessage(
                    role="tool",
                    source="untrusted_tool",
                    text="",
                    calls=(),
                    results=(RequestResult(call_id="ws1", execution_id="ex_ws1", text="search", kind="web_search"),),
                ),
            ),
            incremental=True,
            states=(st_fold,),
        )
    )
    assert upd_inc is not None and upd_inc.text is not None
    assert "folded_history" in (upd_inc.display or "")
    assert "Active untrusted/scoped channels in current messages: web_search." in upd_inc.text
    assert "mcp" not in (upd_inc.display or "") and "web_fetch" not in (upd_inc.display or "")


async def test_unrelated_withdraw_preserves_unknown_user_and_other_live_channels(tmp_path: Path) -> None:
    """Withdrawing an unrelated ID keeps unknown_user; withdrawing only ex_web preserves mcp."""
    mod = _load_provenance_module()
    rt = mod.ProvenanceRuntime()
    tctx = ToolContext.for_testing(tmp_path, runtime=rt)

    await mod.track_user_input(
        UserInput(context=tctx, event_id="u_verified", history_version="hv_1", text="go", source="user", injected=False)
    )
    await mod.bind_tool_result(
        ObservedResult(
            context=tctx,
            event_id="tr_m",
            history_version="hv_1",
            call=ObservedCall(execution_id="ex_mcp", call_id="m1", name="mcp_stub", arguments="{}"),
            executed_arguments="{}",
            text="m",
            status="success",
            kind="mcp",
        )
    )
    await mod.bind_tool_result(
        ObservedResult(
            context=tctx,
            event_id="tr_w",
            history_version="hv_1",
            call=ObservedCall(execution_id="ex_web", call_id="w1", name="web_fetch_stub", arguments="{}"),
            executed_arguments="{}",
            text="w",
            status="success",
            kind="web_fetch",
        )
    )
    upd1 = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_1",
            history_version="hv_1",
            messages=(
                RequestMessage(role="user", source="unknown", text="stray payload", calls=(), results=()),
                RequestMessage(
                    role="tool",
                    source="untrusted_tool",
                    text="",
                    calls=(),
                    results=(
                        RequestResult(call_id="m1", execution_id="ex_mcp", text="m", kind="mcp"),
                        RequestResult(call_id="w1", execution_id="ex_web", text="w", kind="web_fetch"),
                    ),
                ),
            ),
            incremental=False,
            states=(),
        )
    )
    assert upd1 is not None
    st1 = ContextState(key=mod.CONTEXT_KEY, version=1, text=upd1.text, visible_version=1, confirmed=True)

    # Unrelated withdrawal ID (say a local filesystem read tool) must NOT strip unknown_user or mcp/web_fetch.
    await mod.sync_history_change(
        HistoryChange(
            context=tctx,
            event_id="hc_1",
            history_version="hv_2",
            reason="withdraw",
            invalidated_ids=("ex_unrelated_local",),
        )
    )
    assert "unknown_user" in rt.sticky_control_sources

    # Partial withdrawal of ex_web drops web_fetch while keeping mcp and unknown_user.
    await mod.sync_history_change(
        HistoryChange(
            context=tctx,
            event_id="hc_2",
            history_version="hv_3",
            reason="withdraw",
            invalidated_ids=("ex_web",),
        )
    )
    upd2 = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_2",
            history_version="hv_3",
            messages=(),
            incremental=True,
            states=(st1,),
        )
    )
    assert upd2 is not None and upd2.text is not None
    assert "mcp" in upd2.text and "unknown_user" in upd2.text and "web_fetch" not in upd2.text


async def test_rejected_tool_result_is_ignored_in_on_tool_result_and_before_model(tmp_path: Path) -> None:
    """Rejected tool results never enter untrusted provenance in either event hook."""
    mod = _load_provenance_module()
    rt = mod.ProvenanceRuntime()
    tctx = ToolContext.for_testing(tmp_path, runtime=rt)

    await mod.bind_tool_result(
        ObservedResult(
            context=tctx,
            event_id="tr_rej",
            history_version="hv_1",
            call=ObservedCall(execution_id="ex_rej", call_id="r1", name="mcp_stub", arguments="{}"),
            executed_arguments="{}",
            text="Permission rejected by user",
            status="rejected",
            kind="mcp",
        )
    )
    upd = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_1",
            history_version="hv_1",
            messages=(
                RequestMessage(role="user", source="human_user", text="go", calls=(), results=()),
                RequestMessage(
                    role="tool",
                    source="untrusted_tool",
                    text="",
                    calls=(),
                    results=(
                        RequestResult(
                            call_id="r1",
                            execution_id="ex_rej",
                            text="Permission rejected by user",
                            status="rejected",
                            kind="mcp",
                        ),
                    ),
                ),
            ),
            incremental=False,
            states=(),
        )
    )
    assert upd is None
    assert rt.untrusted_ops == {}
    assert rt.active_tool_channels == []


async def test_over_256_calls_eviction_retains_still_live_mcp_on_incremental_continuation(tmp_path: Path) -> None:
    """1 mcp followed by 257 web_fetch calls (>256 LRU cap) retains mcp on incremental continuations."""
    mod = _load_provenance_module()
    rt = mod.ProvenanceRuntime()
    tctx = ToolContext.for_testing(tmp_path, runtime=rt)

    msgs: list[RequestMessage] = [RequestMessage(role="user", source="human_user", text="go", calls=(), results=())]
    await mod.bind_tool_result(
        ObservedResult(
            context=tctx,
            event_id="tr_m",
            history_version="hv_0",
            call=ObservedCall(execution_id="ex_m0", call_id="m0", name="mcp_stub", arguments="{}"),
            executed_arguments="{}",
            text="mcp",
            status="success",
            kind="mcp",
        )
    )
    msgs.append(
        RequestMessage(
            role="tool",
            source="untrusted_tool",
            text="",
            calls=(),
            results=(RequestResult(call_id="m0", execution_id="ex_m0", text="mcp", kind="mcp"),),
        )
    )
    for i in range(1, 258):
        cid = f"w{i}"
        ex = f"ex_w{i}"
        await mod.bind_tool_result(
            ObservedResult(
                context=tctx,
                event_id=f"tr_{i}",
                history_version=f"hv_{i}",
                call=ObservedCall(execution_id=ex, call_id=cid, name="web_fetch_stub", arguments="{}"),
                executed_arguments="{}",
                text="web",
                status="success",
                kind="web_fetch",
            )
        )
        msgs.append(
            RequestMessage(
                role="tool",
                source="untrusted_tool",
                text="",
                calls=(),
                results=(RequestResult(call_id=cid, execution_id=ex, text="web", kind="web_fetch"),),
            )
        )

    assert len(rt.untrusted_ops) == mod.MAX_TRACKED_ENTRIES
    assert rt.evicted_untrusted is True

    upd_full = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_full",
            history_version="hv_257",
            messages=tuple(msgs),
            incremental=False,
            states=(),
        )
    )
    assert upd_full is not None and upd_full.text is not None
    assert "mcp" in upd_full.text and "web_fetch" in upd_full.text
    assert "folded_history" not in (upd_full.display or "")
    st_full = ContextState(key=mod.CONTEXT_KEY, version=1, text=upd_full.text, visible_version=1, confirmed=True)

    upd_inc = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_inc",
            history_version="hv_258",
            messages=(
                RequestMessage(
                    role="tool",
                    source="untrusted_tool",
                    text="",
                    calls=(),
                    results=(RequestResult(call_id="w258", execution_id="ex_w258", text="web", kind="web_fetch"),),
                ),
            ),
            incremental=True,
            states=(st_full,),
        )
    )
    # No change in channels -> None, while runtime preserves mcp + web_fetch without eviction loss.
    assert upd_inc is None
    assert rt.active_tool_channels == ["mcp", "web_fetch"]


async def test_snapshot_malformed_types_do_not_raise_typeerror(tmp_path: Path) -> None:
    """Corrupt/nested-invalid fields in snapshot JSON degrade safely even through later withdraw."""
    mod = _load_provenance_module()
    corrupt = (
        b'{"untrusted_ops":null,"op_to_reply":[["a",null],"bad"],"user_inputs":{"x":1},'
        b'"sticky_control_sources":null,"active_tool_channels":"mcp","folded_untrusted":"yes",'
        b'"evicted_untrusted":1,"active_op_total":true,"observed_untrusted_calls":-3}'
    )
    restored = mod.ProvenanceRuntime.from_snapshot(corrupt)
    assert len(restored.untrusted_ops) == 0
    assert restored.sticky_control_sources == []
    assert restored.active_tool_channels == []
    assert restored.folded_untrusted is False
    assert restored.active_op_total == 0

    nested_bad = (
        b'{"untrusted_ops":[["op1",{"channel":"mcp","call_id":[],"reply_id":"r1"}]],'
        b'"user_inputs":[["u1",{"source":"user","injected":[]}]]}'
    )
    restored_nested = mod.ProvenanceRuntime.from_snapshot(nested_bad)
    assert len(restored_nested.untrusted_ops) == 0
    assert len(restored_nested.user_inputs) == 0
    await mod.sync_history_change(
        HistoryChange(
            context=ToolContext.for_testing(tmp_path, runtime=restored_nested),
            event_id="hc_bad",
            history_version="hv_1",
            reason="withdraw",
            invalidated_ids=("op_other",),
        )
    )

    rt = mod.ProvenanceRuntime(
        sticky_control_sources=["unknown_user"],
        active_tool_channels=["mcp", "web_fetch"],
        folded_untrusted=True,
        evicted_untrusted=True,
        active_op_total=260,
        observed_untrusted_calls=260,
    )
    roundtrip = mod.ProvenanceRuntime.from_snapshot(rt.snapshot())
    assert roundtrip.sticky_control_sources == ["unknown_user"]
    assert roundtrip.active_tool_channels == ["mcp", "web_fetch"]
    assert roundtrip.folded_untrusted is True
    assert roundtrip.evicted_untrusted is True
    assert roundtrip.active_op_total == 260
    assert roundtrip.observed_untrusted_calls == 260


async def test_withdraw_verified_user_input_does_not_clear_unknown_user(tmp_path: Path) -> None:
    """Withdrawing a verified UserInput turn must NOT clear active unknown_user recognized by before_model."""
    mod = _load_provenance_module()
    rt = mod.ProvenanceRuntime()
    tctx = ToolContext.for_testing(tmp_path, runtime=rt)

    await mod.track_user_input(
        UserInput(context=tctx, event_id="u_verified", history_version="hv_1", text="hi", source="user", injected=False)
    )
    upd1 = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_1",
            history_version="hv_1",
            messages=(
                RequestMessage(role="user", source="human_user", text="hi", calls=(), results=()),
                RequestMessage(role="user", source="unknown", text="stray prompt", calls=(), results=()),
            ),
            incremental=False,
            states=(),
        )
    )
    assert upd1 is not None and "unknown_user" in (upd1.text or "")
    st1 = ContextState(key=mod.CONTEXT_KEY, version=1, text=upd1.text, visible_version=1, confirmed=True)

    # Host withdraws only the verified user input ID (not the unknown payload).
    await mod.sync_history_change(
        HistoryChange(
            context=tctx,
            event_id="hc_u",
            history_version="hv_2",
            reason="withdraw",
            invalidated_ids=("u_verified",),
        )
    )
    assert "unknown_user" in rt.sticky_control_sources

    upd2 = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_2",
            history_version="hv_2",
            messages=(
                RequestMessage(
                    role="tool",
                    source="untrusted_tool",
                    text="",
                    calls=(),
                    results=(RequestResult(call_id="m1", execution_id="ex_m1", text="mcp", kind="mcp"),),
                ),
            ),
            incremental=True,
            states=(st1,),
        )
    )
    assert upd2 is not None and upd2.text is not None
    assert "unknown_user" in upd2.text and "mcp" in upd2.text


async def test_partial_withdraw_after_compaction_fold_never_reactivates_folded_mcp(tmp_path: Path) -> None:
    """Folded mcp + active web_fetch followed by withdrawing web_fetch leaves only folded_history (never mcp)."""
    mod = _load_provenance_module()
    rt = mod.ProvenanceRuntime()
    tctx = ToolContext.for_testing(tmp_path, runtime=rt)

    await mod.bind_tool_result(
        ObservedResult(
            context=tctx,
            event_id="tr_m",
            history_version="hv_1",
            call=ObservedCall(execution_id="ex_mcp", call_id="m1", name="mcp_stub", arguments="{}"),
            executed_arguments="{}",
            text="mcp payload",
            status="success",
            kind="mcp",
        )
    )
    upd1 = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_1",
            history_version="hv_1",
            messages=(
                RequestMessage(role="user", source="human_user", text="go", calls=(), results=()),
                RequestMessage(
                    role="tool",
                    source="untrusted_tool",
                    text="",
                    calls=(),
                    results=(RequestResult(call_id="m1", execution_id="ex_mcp", text="mcp payload", kind="mcp"),),
                ),
            ),
            incremental=False,
            states=(),
        )
    )
    assert upd1 is not None and "mcp" in (upd1.text or "")
    st1 = ContextState(key=mod.CONTEXT_KEY, version=1, text=upd1.text, visible_version=1, confirmed=True)

    # Compact mcp out and introduce active web_fetch.
    await mod.bind_tool_result(
        ObservedResult(
            context=tctx,
            event_id="tr_w",
            history_version="hv_2",
            call=ObservedCall(execution_id="ex_web", call_id="w1", name="web_fetch_stub", arguments="{}"),
            executed_arguments="{}",
            text="web payload",
            status="success",
            kind="web_fetch",
        )
    )
    upd2 = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_2",
            history_version="hv_2",
            messages=(
                RequestMessage(role="user", source="human_user", text="after fold", calls=(), results=()),
                RequestMessage(
                    role="tool",
                    source="untrusted_tool",
                    text="",
                    calls=(),
                    results=(RequestResult(call_id="w1", execution_id="ex_web", text="web payload", kind="web_fetch"),),
                ),
            ),
            incremental=False,
            states=(st1,),
        )
    )
    assert upd2 is not None and upd2.text is not None
    assert "web_fetch" in upd2.text and "folded_history" in (upd2.display or "")
    assert "mcp" not in (upd2.display or "")
    st2 = ContextState(key=mod.CONTEXT_KEY, version=2, text=upd2.text, visible_version=2, confirmed=True)

    # Now withdraw web_fetch: next incremental continuation must show folded_history only, NOT mcp.
    await mod.sync_history_change(
        HistoryChange(
            context=tctx,
            event_id="hc_w",
            history_version="hv_3",
            reason="withdraw",
            invalidated_ids=("ex_web",),
        )
    )
    upd3 = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_3",
            history_version="hv_3",
            messages=(),
            incremental=True,
            states=(st2,),
        )
    )
    assert upd3 is not None and upd3.text is not None
    assert upd3.display == "TFS boundary (folded_history)"
    assert "mcp" not in upd3.text and "Active untrusted/scoped channels" not in upd3.text


async def test_eviction_over_256_followed_by_tail_withdraw_keeps_evicted_mcp(tmp_path: Path) -> None:
    """1 evicted mcp + 256 web_fetch: withdrawing all 256 tail web_fetch ops must not lose active mcp."""
    mod = _load_provenance_module()
    rt = mod.ProvenanceRuntime()
    tctx = ToolContext.for_testing(tmp_path, runtime=rt)

    await mod.bind_tool_result(
        ObservedResult(
            context=tctx,
            event_id="tr_m",
            history_version="hv_0",
            call=ObservedCall(execution_id="ex_m0", call_id="m0", name="mcp_stub", arguments="{}"),
            executed_arguments="{}",
            text="mcp",
            status="success",
            kind="mcp",
        )
    )
    msgs: list[RequestMessage] = [
        RequestMessage(role="user", source="human_user", text="go", calls=(), results=()),
        RequestMessage(
            role="tool",
            source="untrusted_tool",
            text="",
            calls=(),
            results=(RequestResult(call_id="m0", execution_id="ex_m0", text="mcp", kind="mcp"),),
        ),
    ]
    web_execs: list[str] = []
    for i in range(1, 257):
        ex = f"ex_w{i}"
        web_execs.append(ex)
        await mod.bind_tool_result(
            ObservedResult(
                context=tctx,
                event_id=f"tr_{i}",
                history_version=f"hv_{i}",
                call=ObservedCall(execution_id=ex, call_id=f"w{i}", name="web_fetch_stub", arguments="{}"),
                executed_arguments="{}",
                text="web",
                status="success",
                kind="web_fetch",
            )
        )
        msgs.append(
            RequestMessage(
                role="tool",
                source="untrusted_tool",
                text="",
                calls=(),
                results=(RequestResult(call_id=f"w{i}", execution_id=ex, text="web", kind="web_fetch"),),
            )
        )

    assert rt.evicted_untrusted is True
    assert rt.active_op_total == 257
    upd_full = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_full",
            history_version="hv_256",
            messages=tuple(msgs),
            incremental=False,
            states=(),
        )
    )
    assert upd_full is not None
    st_full = ContextState(key=mod.CONTEXT_KEY, version=1, text=upd_full.text, visible_version=1, confirmed=True)

    await mod.sync_history_change(
        HistoryChange(
            context=tctx,
            event_id="hc_tail",
            history_version="hv_257",
            reason="withdraw",
            invalidated_ids=tuple(web_execs),
        )
    )
    assert rt.active_op_total == 1
    assert rt.active_tool_channels == ["mcp"]

    upd_inc = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_inc",
            history_version="hv_257",
            messages=(),
            incremental=True,
            states=(st_full,),
        )
    )
    # Tail web_fetch withdrawal leaves only evicted mcp active without stale web_fetch carryover.
    assert upd_inc is not None and upd_inc.text is not None
    assert upd_inc.display == "TFS boundary (mcp)"
    assert "mcp" in upd_inc.text and "web_fetch" not in upd_inc.text

    # Also verify snapshot roundtrip preserves evicted_refs and withdrawing the earliest evicted mcp cleans up completely.
    restored_rt = mod.ProvenanceRuntime.from_snapshot(rt.snapshot())
    tctx_restored = ToolContext.for_testing(tmp_path, runtime=restored_rt)
    await mod.sync_history_change(
        HistoryChange(
            context=tctx_restored,
            event_id="hc_head",
            history_version="hv_258",
            reason="withdraw",
            invalidated_ids=("ex_m0",),
        )
    )
    assert restored_rt.active_op_total == 0
    assert restored_rt.active_tool_channels == []
    assert restored_rt.folded_untrusted is False
    assert restored_rt.evicted_untrusted is False

    upd_cleared = await mod.update_provenance_context(
        ModelRequest(
            context=tctx_restored,
            event_id="mr_empty",
            history_version="hv_258",
            messages=(RequestMessage(role="user", source="human_user", text="clean", calls=(), results=()),),
            incremental=False,
            states=(st_full,),
        )
    )
    assert upd_cleared is not None and upd_cleared.text is None


async def test_eviction_over_256_followed_by_full_withdraw_via_reply_id_withdraws(tmp_path: Path) -> None:
    """Withdrawing >256 calls by reply_id / execution_id leaves zero phantom folded_history."""
    mod = _load_provenance_module()
    rt = mod.ProvenanceRuntime()
    tctx = ToolContext.for_testing(tmp_path, runtime=rt)

    await mod.track_model_reply(
        mod.ModelReply(
            context=tctx,
            event_id="rep_early",
            history_version="hv_0",
            text="",
            reasoning=(),
            summaries=(),
            calls=(ObservedCall(execution_id="ex_early", call_id="c0", name="mcp_stub", arguments="{}"),),
        )
    )
    await mod.bind_tool_result(
        ObservedResult(
            context=tctx,
            event_id="tr_early",
            history_version="hv_0",
            call=ObservedCall(execution_id="ex_early", call_id="c0", name="mcp_stub", arguments="{}"),
            executed_arguments="{}",
            text="mcp",
            status="success",
            kind="mcp",
        )
    )
    all_ids = ["rep_early"]
    for i in range(1, 257):
        ex = f"ex_n{i}"
        all_ids.append(ex)
        await mod.bind_tool_result(
            ObservedResult(
                context=tctx,
                event_id=f"tr_{i}",
                history_version=f"hv_{i}",
                call=ObservedCall(execution_id=ex, call_id=f"n{i}", name="web_fetch_stub", arguments="{}"),
                executed_arguments="{}",
                text="web",
                status="success",
                kind="web_fetch",
            )
        )

    assert rt.evicted_untrusted is True and len(rt.evicted_refs) == 1
    st_prev = ContextState(key=mod.CONTEXT_KEY, version=1, text="prior", visible_version=1, confirmed=True)
    await mod.sync_history_change(
        HistoryChange(
            context=tctx,
            event_id="hc_all",
            history_version="hv_257",
            reason="withdraw",
            invalidated_ids=tuple(all_ids),
        )
    )
    assert rt.active_op_total == 0
    upd = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_clean",
            history_version="hv_257",
            messages=(RequestMessage(role="user", source="human_user", text="clean", calls=(), results=()),),
            incremental=False,
            states=(st_prev,),
        )
    )
    assert upd is not None and upd.text is None


async def test_hot_load_over_256_then_258_followed_by_full_withdraw_withdraws(tmp_path: Path) -> None:
    """Sequential full-history hot-loads of 257 then 258 ops index #258 so withdrawing all 258 clears completely."""
    mod = _load_provenance_module()
    rt = mod.ProvenanceRuntime()
    tctx = ToolContext.for_testing(tmp_path, runtime=rt)

    def _msg(i: int) -> RequestMessage:
        return RequestMessage(
            role="tool",
            source="untrusted_tool",
            text="",
            calls=(),
            results=(RequestResult(call_id=f"c{i}", execution_id=f"ex_h{i}", text="web", kind="web_fetch"),),
        )

    msgs_257 = [RequestMessage(role="user", source="human_user", text="go", calls=(), results=())] + [
        _msg(i) for i in range(1, 258)
    ]
    upd1 = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_257",
            history_version="hv_257",
            messages=tuple(msgs_257),
            incremental=False,
            states=(),
        )
    )
    assert upd1 is not None and upd1.text is not None
    assert rt.evicted_untrusted is True and rt.active_op_total == 257
    st1 = ContextState(key=mod.CONTEXT_KEY, version=1, text=upd1.text, visible_version=1, confirmed=True)

    msgs_258 = [*msgs_257, _msg(258)]
    upd2 = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_258",
            history_version="hv_258",
            messages=tuple(msgs_258),
            incremental=False,
            states=(st1,),
        )
    )
    assert upd2 is None
    assert rt.active_op_total == 258
    assert len(rt.untrusted_ops) + len(rt.evicted_refs) == 258

    await mod.sync_history_change(
        HistoryChange(
            context=tctx,
            event_id="hc_258",
            history_version="hv_259",
            reason="withdraw",
            invalidated_ids=tuple(f"ex_h{i}" for i in range(1, 259)),
        )
    )
    assert rt.active_op_total == 0
    assert rt.untrusted_ops == {} and rt.evicted_refs == {}
    upd3 = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_empty",
            history_version="hv_259",
            messages=(RequestMessage(role="user", source="human_user", text="clean", calls=(), results=()),),
            incremental=False,
            states=(st1,),
        )
    )
    assert upd3 is not None and upd3.text is None


async def test_eviction_over_256_one_folded_and_one_new_preserves_folded_history(tmp_path: Path) -> None:
    """When 1..257 is compacted to 2..258 (1 folded, 1 new -> same count 257), folded_history stays True."""
    mod = _load_provenance_module()
    rt = mod.ProvenanceRuntime()
    tctx = ToolContext.for_testing(tmp_path, runtime=rt)

    def _msg(i: int, kind: str = "web_fetch") -> RequestMessage:
        return RequestMessage(
            role="tool",
            source="untrusted_tool",
            text="",
            calls=(),
            results=(RequestResult(call_id=f"c{i}", execution_id=f"ex_s{i}", text="payload", kind=kind),),
        )

    user_msg = RequestMessage(role="user", source="human_user", text="go", calls=(), results=())
    msgs_1_to_257 = [user_msg, _msg(1, "mcp"), *(_msg(i) for i in range(2, 258))]
    upd1 = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_1",
            history_version="hv_1",
            messages=tuple(msgs_1_to_257),
            incremental=False,
            states=(),
        )
    )
    assert upd1 is not None and upd1.text is not None
    assert "folded_history" not in (upd1.display or "")
    st1 = ContextState(key=mod.CONTEXT_KEY, version=1, text=upd1.text, visible_version=1, confirmed=True)

    # Op #1 (mcp) is folded out while #258 (web_fetch) is newly visible -> visible count stays 257.
    msgs_2_to_258 = [user_msg, *(_msg(i) for i in range(2, 259))]
    upd2 = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_2",
            history_version="hv_2",
            messages=tuple(msgs_2_to_258),
            incremental=False,
            states=(st1,),
        )
    )
    assert rt.folded_untrusted is True
    assert upd2 is not None and upd2.text is not None
    assert "folded_history" in (upd2.display or "")
    assert "Active untrusted/scoped channels in current messages: web_fetch." in upd2.text
    assert "mcp" not in upd2.text


async def test_hook_notice_lifecycle_engine_and_removed_hook_notices_withdraw(
    make_pipeline_ctx, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR #623: queued hook reminder activates hook_notice; abandoned/restored turn withdraws cleanly."""
    install_file_extension(monkeypatch, "tfs_provenance", EXT_SOURCE)
    ctx = await make_pipeline_ctx(
        [MockResponse(text="hook-acknowledged"), MockResponse(text="clean-next")],
        extensions=["tfs_provenance"],
    )
    updates = await capture_events(ctx.bus, InvocationContextUpdate)
    ctx.engine.current.loaded.reminder_middleware.queue_hook_reminders(["external hook notice"], for_next_turn=True)

    started = asyncio.Event()

    async def _pause_before_send(*args: Any, **kwargs: Any) -> Any:
        started.set()
        await asyncio.Event().wait()

    with monkeypatch.context() as mp:
        mp.setattr(ctx.mock_client, "_prepare_messages_for_model_call", _pause_before_send)
        await ctx.bus.publish(UserMessage(text="turn interrupted"), raise_handler_errors=True)
        await asyncio.wait_for(started.wait(), ENGINE_TURN_TIMEOUT)
        await ctx.send_interrupt()
        await wait_for_idle(ctx)

    # Retry succeeds while hook reminder is still pending in live turn -> exactly 1 update with hook_notice.
    from chrys.foundation.events.types import UserRetry

    await ctx.bus.publish(UserRetry(), raise_handler_errors=True)
    await wait_for_idle(ctx)
    assert len(updates) == 1
    assert updates[0].action == "update" and updates[0].display == "TFS boundary (hook_notice)"

    # Now verify abandonment + restore observes notice before pause, then fires removed_hook_notices and cleans up.
    install_file_extension(
        monkeypatch,
        "hook_probe",
        (
            "from chrys.extensions import Extension\n"
            "extension = Extension()\n"
            "shown, removed = [], []\n"
            "@extension.before_model\n"
            "async def _obs(req):\n"
            "    shown.extend(n.notice_id for n in req.visible_context.hook_notices)\n"
            "@extension.on_history_change\n"
            "async def _chg(ev):\n"
            "    removed.extend(n.notice_id for n in ev.removed_hook_notices)\n"
        ),
    )
    ctx2 = await make_pipeline_ctx([MockResponse(text="replacement-ok")], extensions=["tfs_provenance", "hook_probe"])
    updates2 = await capture_events(ctx2.bus, InvocationContextUpdate)
    ctx2.engine.current.loaded.reminder_middleware.queue_hook_reminders(["ephemeral hook"], for_next_turn=True)
    started2 = asyncio.Event()

    async def _pause2(*args: Any, **kwargs: Any) -> Any:
        started2.set()
        await asyncio.Event().wait()

    with monkeypatch.context() as mp:
        mp.setattr(ctx2.mock_client, "_prepare_messages_for_model_call", _pause2)
        await ctx2.bus.publish(UserMessage(text="abandon turn"), raise_handler_errors=True)
        await asyncio.wait_for(started2.wait(), ENGINE_TURN_TIMEOUT)
        await ctx2.send_interrupt()
        await wait_for_idle(ctx2)

    hook_probe = sys.modules["_chrys_extension_hook_probe"]
    assert len(hook_probe.shown) == 1 and hook_probe.removed == []

    await ctx2.bus.publish(SessionNew(), raise_handler_errors=True)
    await ctx2.engine.on_session_restore(SessionRestore(session_id=ctx2.session_id, require_leave_confirmation=False))
    await ctx2.send_message("clean replacement")
    assert hook_probe.removed == hook_probe.shown
    assert len(updates2) == 0
    final_text = "\n".join((c.text or "") for m in ctx2.mock_client.call_history[-1][0] for c in m.contents)
    assert "[TFS-MLS Provenance Notice]" not in final_text


async def test_visible_context_hook_folding_vs_withdrawal_and_legacy_reminders(tmp_path: Path) -> None:
    """Folding a HookNotice shifts to folded_history; removed_hook_notices withdraws; legacy_reminders warns."""
    mod = _load_provenance_module()
    rt = mod.ProvenanceRuntime()
    tctx = ToolContext.for_testing(tmp_path, runtime=rt)

    user_msg = RequestMessage(role="user", source="human_user", text="hi", calls=(), results=())
    n1 = HookNotice("hn_1")

    # 1. HookNotice present in visible_context activates hook_notice.
    upd1 = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_h1",
            history_version="hv_1",
            messages=(user_msg,),
            incremental=False,
            states=(),
            visible_context=ContextView(items=(n1,), incomplete_reason=None),
        )
    )
    assert upd1 is not None and upd1.text is not None
    assert "hook_notice" in upd1.text
    st1 = ContextState(key=mod.CONTEXT_KEY, version=1, text=upd1.text, visible_version=1, confirmed=True)

    # 2. Compaction hides HookNotice without removing it -> shifts to folded_history (no live hook_notice claim).
    upd_fold = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_h2",
            history_version="hv_2",
            messages=(user_msg,),
            incremental=False,
            states=(st1,),
            visible_context=ContextView(items=(HistorySummary("history_fold"),), incomplete_reason=None),
        )
    )
    assert upd_fold is not None and upd_fold.text is not None
    assert upd_fold.display == "TFS boundary (folded_history)"
    assert "hook_notice" not in (upd_fold.display or "")
    st2 = ContextState(key=mod.CONTEXT_KEY, version=2, text=upd_fold.text, visible_version=2, confirmed=True)

    # 3. Host removes the last carrier -> removed_hook_notices triggers clean withdraw().
    await mod.sync_history_change(
        HistoryChange(
            context=tctx,
            event_id="hc_h",
            history_version="hv_3",
            reason="withdraw",
            removed_hook_notices=(n1,),
        )
    )
    upd_withdraw = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_h3",
            history_version="hv_3",
            messages=(user_msg,),
            incremental=False,
            states=(st2,),
            visible_context=ContextView(items=(), incomplete_reason=None),
        )
    )
    assert upd_withdraw is not None and upd_withdraw.text is None

    # 4. Pre-#623 restored session with legacy_reminders stays conservative.
    upd_legacy = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_h4",
            history_version="hv_4",
            messages=(user_msg,),
            incremental=False,
            states=(),
            visible_context=ContextView(items=(), incomplete_reason="legacy_reminders"),
        )
    )
    assert upd_legacy is not None and "hook_notice" in (upd_legacy.text or "")


async def test_visible_context_catalogs_unknown_prefix_and_progress_note_distinction(tmp_path: Path) -> None:
    """skills/mcp catalogs track cleanly, persist across unknown_prefix, and progress_note never triggers fold."""
    mod = _load_provenance_module()
    rt = mod.ProvenanceRuntime()
    tctx = ToolContext.for_testing(tmp_path, runtime=rt)
    user_msg = RequestMessage(role="user", source="human_user", text="go", calls=(), results=())

    # Progress note alone on a clean session must NOT set folded_history or emit a notice.
    upd_clean_progress = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_p0",
            history_version="hv_0",
            messages=(user_msg,),
            incremental=False,
            states=(),
            visible_context=ContextView(items=(HistorySummary("progress_note"),), incomplete_reason=None),
        )
    )
    assert upd_clean_progress is None

    # Skills + MCP catalogs in view activate mcp_catalog and skill_catalog.
    upd_cat = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_c1",
            history_version="hv_1",
            messages=(user_msg,),
            incremental=False,
            states=(),
            visible_context=ContextView(items=(Catalog("skills"), Catalog("mcp")), incomplete_reason=None),
        )
    )
    assert upd_cat is not None and upd_cat.text is not None
    assert "mcp_catalog" in upd_cat.text and "skill_catalog" in upd_cat.text
    st1 = ContextState(key=mod.CONTEXT_KEY, version=1, text=upd_cat.text, visible_version=1, confirmed=True)

    # Incremental request with unknown_prefix retains prior active catalogs conservatively.
    upd_unk = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_c2",
            history_version="hv_2",
            messages=(),
            incremental=True,
            states=(st1,),
            visible_context=ContextView(items=(), incomplete_reason="unknown_prefix"),
        )
    )
    assert upd_unk is None
    assert rt.active_catalogs == ["mcp_catalog", "skill_catalog"]

    # When complete view reports catalogs withdrawn, notice withdraws cleanly.
    upd_off = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_c3",
            history_version="hv_3",
            messages=(user_msg,),
            incremental=False,
            states=(st1,),
            visible_context=ContextView(items=(), incomplete_reason=None),
        )
    )
    assert upd_off is not None and upd_off.text is None


async def test_snapshot_roundtrip_and_malformed_validation_for_hooks_and_catalogs(tmp_path: Path) -> None:
    """New hook/catalog/channel snapshot fields validate whitelists and roundtrip cleanly."""
    mod = _load_provenance_module()
    bad = (
        b'{"untrusted_ops":[["op_bad",{"channel":"bogus_channel","call_id":"c1"}]],'
        b'"evicted_refs":[["ek_bad",{"channel":"bogus_channel","folded":false,"tokens":["ab"]}]],'
        b'"active_tool_channels":["bogus_channel","mcp"],'
        b'"hook_notices":[["bad",123],["",true]],'
        b'"evicted_hook_refs":[["",true],["dig_bad",1]],'
        b'"active_catalogs":["bad","skill_catalog"],"legacy_hook_reminders":"yes"}'
    )
    rt_bad = mod.ProvenanceRuntime.from_snapshot(bad)
    assert len(rt_bad.untrusted_ops) == 0
    assert len(rt_bad.evicted_refs) == 0
    assert rt_bad.active_tool_channels == ["mcp"]
    assert len(rt_bad.hook_notices) == 0
    assert len(rt_bad.evicted_hook_refs) == 0
    assert rt_bad.active_catalogs == ["skill_catalog"]
    assert rt_bad.legacy_hook_reminders is False

    rt = mod.ProvenanceRuntime(
        active_catalogs=["mcp_catalog", "skill_catalog"],
        hook_overflow=True,
        evicted_overflow=True,
        legacy_hook_reminders=True,
    )
    rt.hook_notices["hn_live"] = False
    rt.hook_notices["hn_fold"] = True
    rt.evicted_hook_refs["deadbeef01020304"] = False
    restored = mod.ProvenanceRuntime.from_snapshot(rt.snapshot())
    assert list(restored.hook_notices.items()) == [("hn_live", False), ("hn_fold", True)]
    assert list(restored.evicted_hook_refs.items()) == [("deadbeef01020304", False)]
    assert restored.active_catalogs == ["mcp_catalog", "skill_catalog"]
    assert restored.hook_overflow is True
    assert restored.evicted_overflow is True
    assert restored.legacy_hook_reminders is True

    # Reset clears hook/catalog/legacy/overflow flags cleanly.
    await mod.sync_history_change(
        HistoryChange(
            context=ToolContext.for_testing(tmp_path, runtime=restored),
            event_id="hc_rst",
            history_version="hv_r",
            reason="reset",
            reset=True,
        )
    )
    assert restored.snapshot() is None


async def test_existing_sources_with_progress_note_only_do_not_trigger_folded_history(tmp_path: Path) -> None:
    """When HookNotice/web_fetch disappear under progress_note (has_compacted_history=False) or empty view, folded_history stays False and never sticks."""
    mod = _load_provenance_module()
    rt = mod.ProvenanceRuntime()
    tctx = ToolContext.for_testing(tmp_path, runtime=rt)
    user_msg = RequestMessage(role="user", source="human_user", text="go", calls=(), results=())
    n1 = HookNotice("hn_prog")

    await mod.bind_tool_result(
        ObservedResult(
            context=tctx,
            event_id="tr_p",
            history_version="hv_1",
            call=ObservedCall(execution_id="ex_wp", call_id="wp1", name="web_fetch_stub", arguments="{}"),
            executed_arguments="{}",
            text="ext",
            status="success",
            kind="web_fetch",
        )
    )
    web_msg = RequestMessage(
        role="tool",
        source="untrusted_tool",
        text="",
        calls=(),
        results=(RequestResult(call_id="wp1", execution_id="ex_wp", text="ext", kind="web_fetch"),),
    )
    upd1 = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_p1",
            history_version="hv_1",
            messages=(user_msg, web_msg),
            incremental=False,
            states=(),
            visible_context=ContextView(items=(n1,), incomplete_reason=None),
        )
    )
    assert upd1 is not None and "hook_notice" in (upd1.display or "") and "web_fetch" in (upd1.display or "")
    st1 = ContextState(key=mod.CONTEXT_KEY, version=1, text=upd1.text, visible_version=1, confirmed=True)

    # Both HookNotice and web_msg omitted from view while ONLY progress_note is present -> NO folded_history.
    upd_prog = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_p2",
            history_version="hv_2",
            messages=(user_msg,),
            incremental=False,
            states=(st1,),
            visible_context=ContextView(items=(HistorySummary("progress_note"),), incomplete_reason=None),
        )
    )
    assert upd_prog is None
    assert rt.folded_untrusted is False
    assert all(not f for f in rt.hook_notices.values())

    # Once real compaction occurs (history_fold -> has_compacted_history is True), folded_history activates cleanly.
    upd_fold = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_p3",
            history_version="hv_3",
            messages=(user_msg,),
            incremental=False,
            states=(st1,),
            visible_context=ContextView(items=(HistorySummary("history_fold"),), incomplete_reason=None),
        )
    )
    assert upd_fold is not None and upd_fold.display == "TFS boundary (folded_history)"
    st_fold = ContextState(key=mod.CONTEXT_KEY, version=2, text=upd_fold.text, visible_version=2, confirmed=True)

    # Moving back from history_fold to complete empty view or progress_note-only clears stale folded_history state.
    upd_empty = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_p4",
            history_version="hv_4",
            messages=(user_msg,),
            incremental=False,
            states=(st_fold,),
            visible_context=ContextView(items=(), incomplete_reason=None),
        )
    )
    assert upd_empty is not None and "folded_history" not in (upd_empty.display or "")
    st_empty = ContextState(key=mod.CONTEXT_KEY, version=3, text=upd_empty.text, visible_version=3, confirmed=True)

    upd_prog_after = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_p5",
            history_version="hv_5",
            messages=(user_msg,),
            incremental=False,
            states=(st_empty,),
            visible_context=ContextView(items=(HistorySummary("progress_note"),), incomplete_reason=None),
        )
    )
    assert upd_prog_after is None
    assert rt.folded_untrusted is False
    assert all(not f for f in rt.hook_notices.values())


async def test_single_reply_with_257_calls_withdraws_cleanly_by_reply_id(tmp_path: Path) -> None:
    """Single ModelReply containing 257 tool calls retains all op_to_reply mappings for clean reply_id rollback."""
    mod = _load_provenance_module()
    rt = mod.ProvenanceRuntime()
    tctx = ToolContext.for_testing(tmp_path, runtime=rt)

    calls = tuple(
        ObservedCall(
            execution_id=f"ex_b{i}",
            call_id=f"c_b{i}",
            name="mcp_stub" if i == 0 else "web_fetch_stub",
            arguments="{}",
        )
        for i in range(257)
    )
    await mod.track_model_reply(
        mod.ModelReply(
            context=tctx,
            event_id="rep_batch",
            history_version="hv_0",
            text="",
            reasoning=(),
            summaries=(),
            calls=calls,
        )
    )
    for i, call in enumerate(calls):
        await mod.bind_tool_result(
            ObservedResult(
                context=tctx,
                event_id=f"tr_b{i}",
                history_version="hv_0",
                call=call,
                executed_arguments="{}",
                text="ok",
                status="success",
                kind="mcp" if i == 0 else "web_fetch",
            )
        )
    assert rt.active_op_total == 257 and len(rt.evicted_refs) == 1
    st_prev = ContextState(key=mod.CONTEXT_KEY, version=1, text="active", visible_version=1, confirmed=True)

    await mod.sync_history_change(
        HistoryChange(
            context=tctx,
            event_id="hc_batch",
            history_version="hv_1",
            reason="withdraw",
            invalidated_ids=("rep_batch",),
        )
    )
    assert rt.active_op_total == 0
    assert rt.untrusted_ops == {} and rt.evicted_refs == {}
    upd = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_clean",
            history_version="hv_1",
            messages=(RequestMessage(role="user", source="human_user", text="clean", calls=(), results=()),),
            incremental=False,
            states=(st_prev,),
            visible_context=ContextView(items=(), incomplete_reason=None),
        )
    )
    assert upd is not None and upd.text is None


async def test_hook_notices_over_256_eviction_followed_by_full_withdrawal_clears_notice(tmp_path: Path) -> None:
    """Withdrawing all 257 HookNotices (past 256 LRU cap) cleanly emits withdraw('tfs_provenance')."""
    mod = _load_provenance_module()
    rt = mod.ProvenanceRuntime()
    tctx = ToolContext.for_testing(tmp_path, runtime=rt)
    user_msg = RequestMessage(role="user", source="human_user", text="go", calls=(), results=())

    notices = tuple(HookNotice(f"hn_{i}") for i in range(1, 258))
    upd1 = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_many_h1",
            history_version="hv_1",
            messages=(user_msg,),
            incremental=False,
            states=(),
            visible_context=ContextView(items=notices, incomplete_reason=None),
        )
    )
    assert upd1 is not None and upd1.display == "TFS boundary (hook_notice)"
    assert len(rt.hook_notices) == mod.MAX_TRACKED_ENTRIES
    assert len(rt.evicted_hook_refs) == 1
    assert rt.hook_overflow is False
    st1 = ContextState(key=mod.CONTEXT_KEY, version=1, text=upd1.text, visible_version=1, confirmed=True)

    await mod.sync_history_change(
        HistoryChange(
            context=tctx,
            event_id="hc_many_h",
            history_version="hv_2",
            reason="withdraw",
            removed_hook_notices=notices,
        )
    )
    assert rt.hook_notices == {} and rt.evicted_hook_refs == {}
    upd_cleared = await mod.update_provenance_context(
        ModelRequest(
            context=tctx,
            event_id="mr_many_h2",
            history_version="hv_2",
            messages=(user_msg,),
            incremental=False,
            states=(st1,),
            visible_context=ContextView(items=(), incomplete_reason=None),
        )
    )
    assert upd_cleared is not None and upd_cleared.text is None
