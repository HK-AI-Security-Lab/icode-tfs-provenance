# TFS-MLS Provenance Plugin Bundle (`hk-ai-security-lab/tfs-provenance`)

A standalone **iCode Plugin Bundle** implementing non-invasive **Token Flow Steering (`TFS-MLS`)** input-source provenance layering on iCode's public `chrys.extensions` API, with zero changes to iCode core.

**Repository:** `https://github.com/HK-AI-Security-Lab/icode-tfs-provenance`  
**License:** Apache-2.0 (aligned with `openJiuwen-ai/iCode`; see [LICENSE](./LICENSE))  
**Minimum supported iCode version:** `>= 0.41.0` (requires Plugin Bundle #602 and `ObservedResult.kind` / `RequestResult.kind`).

## Contents

- `icode.plugin.yaml`: Bundle manifest (`plugin_api: 1`, `extension/provenance`, `agent/tfs-code`, optional `agent/tfs-code-fixed` baseline).
- `provenance/__init__.py`: Host extension tracking verified user inputs, `ObservedResult.kind` / `RequestResult.kind`, delegation, `unknown`-source payloads, history rollbacks/withdrawals, incremental continuations, and compaction folding.
- `agents/TFS-Code.yaml`: Static input-authority hierarchy + `compaction.last_words_template`, bound to `extension/provenance`.
- `agents/TFS-Code-Fixed.yaml`: Static-only baseline agent (`default_enabled: false`) for A/B comparisons.
- `tests/`: Bundle lifecycle (`validate`, `pack`, `inspect`, `install`, `enable`, `disable`, `uninstall`) and provenance regression suite.

## Validate, Pack, and Install

```bash
# Validate manifest and bundle contents (without running extension code)
icode plugin validate ./tfs-provenance-plugin

# Package a distributable .icode-plugin.zip bundle and inspect it
icode plugin pack ./tfs-provenance-plugin --out ./tfs-provenance.icode-plugin.zip
icode plugin inspect ./tfs-provenance.icode-plugin.zip

# Install into a workspace, apply plan, and launch TFS-Code
icode plugin install ./tfs-provenance.icode-plugin.zip --scope workdir --out ./install.json
icode plugin apply ./install.json
icode run --agent hk-ai-security-lab/tfs-provenance:agent/tfs-code "Analyze this repository"
```

## Provenance Behavior & Known Host Boundaries

- **Stable Bounded Source Set**: `ContextUpdate("tfs_provenance", ...)` tracks distinct active source categories (`skill`, `web_fetch`, `web_search`, `mcp`, `doc_converter`, `extension`, `hosted`, `delegation`, `unknown_user`, `folded_history`) without per-call counts, preventing linear update growth under repeated tool calls.
- **Hot-Load Resilience**: Reconstructs visible tool channels directly from `RequestResult.kind` even if the extension is enabled mid-session after earlier tool calls.
- **Conservative Unknown Inputs**: Treats `msg.source == "unknown"` strictly as unverified (never trusting same-text matching across independent user turns).
- **Compaction vs. Rollback**: Retracts (`withdraw`) provenance when all tracked entries are rolled back/reset via `on_history_change` (using the 256-entry active ledger plus a bounded 4,096-entry evicted digest index so full rollbacks stay accurate even past 256 untrusted calls; only sessions exceeding 4,352 calls fall back conservatively); when compacted out of active full-history messages, keeps a `folded_history` notice without re-activating folded tools across incremental continuations or partial rollbacks. If eviction is active with remaining live ops, incremental channels stay conservative until the next full-history `ModelRequest`.
- **Known iCode `0.41.0` Host Limitations**:
  - Phase 4 `[LAST_WORDS]` side calls snapshot history before main-request `ContextUpdate` projection, so mid-history extension notices are currently omitted in Phase 4 side requests on `0.41.0` (tracked upstream on iCode).
  - `extension_context._snapshot` currently filters `summary`, `hook_context`, and `system_generated` blocks; host visibility metadata and mid-turn `UserInject` `human_user` replay preservation are also tracked upstream on iCode.

## Standalone Tests & Reproducing Evaluation Runs

1. Point `ICODE_REPO_PATH` to a clean iCode checkout at `>= 0.41.0` (pinned baseline: `03f6e411fcf38feb717f436b73a47abad077c04c`, whose `pyproject.toml` declares `0.41.0`; note some editable installs still print `0.40.2` from `icode --version`) with `uv sync --dev` installed.
2. Run without creating `.ruff_cache` or `.pytest_cache` inside the bundle directory (so `icode plugin pack` stays clean); the suite currently covers 33 unit, wire-encoding, compaction/rollback, and bundle lifecycle tests:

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

3. CI (`.github/workflows/ci.yml`) runs manifest validation, clean packaging, Ruff, 3-platform `ty`, and `pytest` against pinned `03f6e411fcf38feb717f436b73a47abad077c04c` whenever `icode.plugin.yaml`, `provenance/`, `agents/`, or `tests/` change.
4. For benchmark / cache A/B comparisons between `TFS-Code` (dynamic) and `TFS-Code-Fixed` (static-only baseline), install the packed `.icode-plugin.zip` into the evaluation workspace and compare against unmodified upstream `Code` using paired single-turn and 48k compaction sessions with `icode run --agent ...`.
