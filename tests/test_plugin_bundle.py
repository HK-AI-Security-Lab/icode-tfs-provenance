"""End-to-end Plugin Bundle lifecycle tests (validate, pack, inspect, install, enable, disable, uninstall)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

from chrys.foundation.config.settings import Settings
from chrys.foundation.models.invocations import InvocationOrigin
from chrys.foundation.models.session_env import SessionEnvironment
from chrys.foundation.platform import get_platform
from chrys.service.plugins.managed_extensions import (
    check_loaded_extensions,
    prepare_extensions,
    prepared_extension,
)
from chrys.service.plugins.plan import (
    apply_plan,
    plan_disable,
    plan_enable,
    plan_install,
    plan_uninstall,
)
from chrys.service.plugins.resolver import resolve_effective_view, verify_managed_admission
from chrys.service.plugins.runtime import read_catalog
from chrys.service.profiles.agents.schema import ToolsConfig
from chrys.service.tools.packs import ToolBuild, assemble_extensions

BUNDLE_ROOT = Path(__file__).resolve().parents[1]
PLUGIN_ID = "hk-ai-security-lab/tfs-provenance"


def _resolve_icode_src() -> str | None:
    if explicit := os.environ.get("ICODE_SRC_DIR"):
        return str(Path(explicit).resolve())
    if repo_path := os.environ.get("ICODE_REPO_PATH"):
        candidate = Path(repo_path).resolve() / "src"
        if candidate.is_dir():
            return str(candidate)
    sibling = BUNDLE_ROOT.parent / "repo-main" / "src"
    if sibling.is_dir():
        return str(sibling)
    return os.environ.get("PYTHONPATH")


def _run_cli(*args: str, cwd: Path, home: Path) -> subprocess.CompletedProcess[str]:
    merged = dict(os.environ)
    merged["HOME"] = str(home)
    if pythonpath := _resolve_icode_src():
        merged["PYTHONPATH"] = pythonpath
    return subprocess.run(
        [sys.executable, "-m", "chrys.app.cli.app", "plugin", *args],
        cwd=cwd,
        env=merged,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        check=False,
    )


def test_plugin_bundle_cli_validate_pack_and_inspect(tmp_path: Path) -> None:
    """Validate manifest, pack clean zip bundle (no cache junk), and inspect metadata with zero diagnostics."""
    home = tmp_path / "home"
    home.mkdir()
    out_zip = tmp_path / "tfs-provenance.icode-plugin.zip"

    val = _run_cli("validate", str(BUNDLE_ROOT), cwd=BUNDLE_ROOT, home=home)
    assert val.returncode == 0, val.stderr + val.stdout
    assert f"VALID {PLUGIN_ID}@0.3.0" in val.stdout

    pack = _run_cli("pack", str(BUNDLE_ROOT), "--out", str(out_zip), cwd=BUNDLE_ROOT, home=home)
    assert pack.returncode == 0, pack.stderr + pack.stdout
    assert out_zip.exists()

    with zipfile.ZipFile(out_zip) as zf:
        packed_names = zf.namelist()
    assert not any(
        any(part in name for part in (".ruff_cache", ".pytest_cache", "__pycache__")) for name in packed_names
    ), f"Unexpected cache artifacts inside packed zip: {packed_names}"

    insp = _run_cli("inspect", str(out_zip), "--json", cwd=BUNDLE_ROOT, home=home)
    assert insp.returncode == 0, insp.stderr + insp.stdout
    info = json.loads(insp.stdout)
    assert info["diagnostics"] == []
    assert info["manifest"]["id"] == PLUGIN_ID
    comps = {c["id"]: c for c in info["manifest"]["components"]}
    assert comps["extension/provenance"]["supported"] is True
    assert comps["agent/tfs-code"]["supported"] is True
    assert comps["agent/tfs-code-fixed"]["supported"] is True
    assert comps["agent/tfs-code"]["binding_refs"] == ["extension/provenance"]


async def _verify_bound_consumer(config_dir: Path, project: Path) -> None:
    catalog = read_catalog(project)
    consumer = f"chat:{PLUGIN_ID}:agent/tfs-code"
    assert f"chat:{PLUGIN_ID}:agent/tfs-code-fixed" not in catalog.extensions
    entries = tuple(catalog.extensions[consumer])
    assert len(entries) == 1
    await prepare_extensions(entries, str(project))
    check_loaded_extensions(entries)
    build = ToolBuild(ToolsConfig(), "TFS-Code", SessionEnvironment(str(project), get_platform()), Settings())
    parts = await assemble_extensions(build, [], taken=[], managed=entries)
    assert verify_managed_admission(
        config_dir, str(project), skill_pins=None, shortcut_pin=None, extensions=parts.details
    )
    assert parts.details[entries[0].id].observers == [
        "on_user_input",
        "after_model",
        "on_tool_result",
        "on_history_change",
        "before_model",
    ]
    assert prepared_extension(entries[0]) is not None
    scope = parts.new_scope(list(parts.tools))
    await scope.activate(InvocationOrigin("turn", "s1", "turn-1", None))
    await scope.aclose()


async def test_plugin_bundle_install_enable_disable_uninstall_lifecycle(tmp_path: Path) -> None:
    """Install from packed bundle, verify managed extension & reload after re-enable, and uninstall."""
    home = tmp_path / "home"
    home.mkdir()
    project = tmp_path / "project"
    project.mkdir()
    out_zip = tmp_path / "tfs-provenance.icode-plugin.zip"

    pack = _run_cli("pack", str(BUNDLE_ROOT), "--out", str(out_zip), cwd=BUNDLE_ROOT, home=home)
    assert pack.returncode == 0, pack.stderr + pack.stdout

    config_dir = get_platform().config_dir

    # 1. Install into isolated workdir scope and apply plan.
    plan, source = plan_install(config_dir, str(out_zip), scope="workdir", primary_cwd=project)
    apply_plan(config_dir, plan, fetched_source=source, confirm_digest=plan.plan_digest)

    view = resolve_effective_view(config_dir, project)
    assert any(p.plugin_id == PLUGIN_ID and p.status == "active" for p in view.plugins)

    # 2. Verify host admission + check_loaded_extensions + bound extension observers.
    await _verify_bound_consumer(config_dir, project)

    # 3. Disable cleanly, then re-enable and verify full reload + check_loaded_extensions again.
    dis = plan_disable(config_dir, PLUGIN_ID, scope="workdir", primary_cwd=project)
    apply_plan(config_dir, dis, confirm_digest=dis.plan_digest)
    view_dis = resolve_effective_view(config_dir, project)
    assert any(p.plugin_id == PLUGIN_ID and p.status in ("inactive", "masked") for p in view_dis.plugins)
    assert not read_catalog(project).extensions

    ena = plan_enable(config_dir, PLUGIN_ID, scope="workdir", primary_cwd=project)
    apply_plan(config_dir, ena, confirm_digest=ena.plan_digest)
    view_ena = resolve_effective_view(config_dir, project)
    assert any(p.plugin_id == PLUGIN_ID and p.status == "active" for p in view_ena.plugins)
    await _verify_bound_consumer(config_dir, project)

    # 4. Uninstall cleanly.
    uninst = plan_uninstall(config_dir, PLUGIN_ID, scope="workdir", primary_cwd=project)
    apply_plan(config_dir, uninst, confirm_digest=uninst.plan_digest)
    view_un = resolve_effective_view(config_dir, project)
    assert not any(p.plugin_id == PLUGIN_ID for p in view_un.plugins)
