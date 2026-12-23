# TFS-MLS Provenance Plugin Bundle (`hk-ai-security-lab/tfs-provenance`)

A standalone **iCode Plugin Bundle** implementing non-invasive **Token Flow Steering (`TFS-MLS`)** input-source provenance layering on iCode's public `chrys.extensions` API, with zero changes to iCode core.

**Repository:** `https://github.com/HK-AI-Security-Lab/icode-tfs-provenance`  
**License:** Apache-2.0 (aligned with `openJiuwen-ai/iCode`; see [LICENSE](./LICENSE))  
**Minimum supported iCode baseline:** `>= 0.41.0` with Plugin Bundle (#602), `ObservedResult.kind` / `RequestResult.kind`, and Extension Context View & Replay (#623, `openJiuwen-ai/iCode@a78c1af5`).

## Contents

- `icode.plugin.yaml`: Bundle manifest (`plugin_api: 1`, `extension/provenance`, `agent/tfs-code`, optional `agent/tfs-code-fixed` baseline).
- `provenance/__init__.py`: Host extension tracking verified user inputs, `ObservedResult.kind` / `RequestResult.kind`, `ModelRequest.visible_context` (`has_catalog`, `hook_notices`, `has_compacted_history`, `incomplete_reason`), `HistoryChange.removed_hook_notices`, delegation, `unknown`-source payloads, history rollbacks/withdrawals, incremental continuations, and compaction folding.
- `agents/TFS-Code.yaml`: Static input-authority hierarchy + `compaction.last_words_template`, bound to `extension/provenance`.
- `agents/TFS-Code-Fixed.yaml`: Static-only baseline agent (`default_enabled: false`) for A/B comparisons.
- `tests/`: Bundle lifecycle (`validate`, `pack`, `inspect`, `install`, `enable`, `disable`, `uninstall`) and provenance + #623 replay regression suite.

## Validate, Pack, and Install

```bash
# Validate manifest and bundle contents (without running extension code)
icode plugin validate ./tfs-provenance-plugin

# Package a distributable .icode-plugin.zip bundle and inspect it
icode plugin pack ./tfs-provenance-plugin --out ./tfs-provenance.icode-plugin.zip
icode plugin inspect ./tfs-provenance.icode-plugin.zip

# Install into a workspace, confirm the plan digest (interactive prompt or --confirm <digest>), and launch TFS-Code
icode plugin install ./tfs-provenance.icode-plugin.zip --scope workdir --out ./install.json
icode plugin apply ./install.json --confirm "$(python3 -c 'import json; print(json.load(open("./install.json"))["plan_digest"])')"
icode run --agent hk-ai-security-lab/tfs-provenance:agent/tfs-code "Analyze this repository"
```

## Provenance Behavior & Upstream #623 Guarantees

- **Stable Bounded Source Set**: `ContextUpdate("tfs_provenance", ...)` tracks distinct active source categories (`skill`, `web_fetch`, `web_search`, `mcp`, `doc_converter`, `extension`, `hosted`, `delegation`, `unknown_user`, `hook_notice`, `skill_catalog`, `mcp_catalog`, `folded_history`) without per-call counts, preventing linear update growth under repeated tool calls.
- **Zero-Overhead Clean Turns**: Clean local sessions without external tools, catalogs, hooks, delegation, or `unknown` payloads emit zero `ContextUpdate` items and preserve exact KV-cache wire prefixes.
- **Hook Notices & Host Catalog Visibility (#623)**: Uses `request.visible_context` and `HistoryChange.removed_hook_notices` directly—handling live hook notices (with 256 active + 4,096 evicted digest index for full withdrawal up to 4,352 notices), `has_compacted_history` / `progress_note` discrimination vs. withdrawal cleanup, legacy restored sessions (`incomplete_reason == "legacy_reminders"`), and host-injected `skills` / `mcp` catalogs without reading hidden reminder bodies.
- **Hot-Load Resilience**: Reconstructs visible tool channels directly from `RequestResult.kind` even if the extension is enabled mid-session after earlier tool calls.
- **Verified Mid-Turn Steer Replay & Conservative Unknown Notices (#623)**: `UserInject` / `UserRetry` guidance retains `human_user` across replay and `SessionRestore` (zero false notices), while `msg.source == "unknown"` triggers conservative provenance reminders rather than inheriting human authority (never equating same-text matches across turns). Note: these checks validate engineering/context-state regressions; full end-to-end security/cache benchmarks on `0.3.0` remain separate.
- **Phase 4 Prefix Reuse (#623)**: Under 48k compaction with `LastWordsGenerator`, Phase 4 progress-summary requests share confirmed `tfs_provenance` prefix placements across `responses`, `deepseek_responses`, `cc`, and `anthropic` codecs without duplicate `InvocationContextUpdate` events.
- **Compaction vs. Rollback**: Retracts (`withdraw`) provenance when all tracked entries and hook notices are rolled back/removed via `on_history_change` (256-entry active ledger + 4,096-entry evicted metadata/digest index and 4,352-entry `op_to_reply` tracking preserve exact per-channel rollback and full retraction up to 4,352 calls, including single replies emitting >256 calls); folded transitions follow `visible_context.has_compacted_history` (`history_fold` / `tool_group`), while `progress_note` alone or empty summaries never trigger `folded_history`.

## Standalone Tests & Reproducing Evaluation Runs

1. Point `ICODE_REPO_PATH` to a clean iCode checkout at `openJiuwen-ai/iCode@a78c1af5` (`>= 0.41.0` + PR `#623`, GitHub merge `835095b9` / GitCode mirror `!414` commit `a78c1af5`) with `uv sync --dev` installed.
2. Run without creating `.ruff_cache` or `.pytest_cache` inside the bundle directory (so `icode plugin pack` stays clean); the suite currently covers 41 unit, wire-encoding, #623 Phase 4 / hook / catalog / compaction-rollback, and bundle lifecycle tests:

```bash
cd tfs-provenance-plugin
ruff check --no-cache --no-fix .
ruff format --no-cache --check .
for plat in linux darwin win32; do
  PYTHONPATH="../repo-main/src:../repo-main" ty check --error-on-warning --python ../repo-main/.venv/bin/python --python-platform "$plat" provenance tests
done

ICODE_REPO_PATH=../repo-main \
PYTHONPATH=../repo-main/src:../repo-main \
  ../repo-main/.venv/bin/python -m pytest -p no:cacheprovider -v tests/
```

3. CI (`.github/workflows/ci.yml`) runs manifest validation, clean packaging, Ruff, 3-platform `ty`, and `pytest` against pinned `a78c1af56edd5c1c6cd9ddc74ae4d28671a55059` whenever `icode.plugin.yaml`, `provenance/`, `agents/`, or `tests/` change.
4. For benchmark / cache A/B comparisons between `TFS-Code` (dynamic) and `TFS-Code-Fixed` (static-only baseline), install the packed `.icode-plugin.zip` or Git source directly via `icode plugin install` and compare against unmodified upstream `Code`.
