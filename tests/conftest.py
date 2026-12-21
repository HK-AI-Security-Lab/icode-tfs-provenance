"""Shared engine test fixtures for TFS-MLS Provenance Plugin Bundle tests.

Requires ``PYTHONPATH=<ICODE_REPO_PATH>/src:<ICODE_REPO_PATH>`` (or setting
``ICODE_REPO_PATH`` / ``ICODE_SRC_DIR`` for CLI subprocess tests) pointing to an
iCode checkout (>= 0.41.0, e.g., ``03f6e411``) with its test support helpers.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if _repo_env := os.environ.get("ICODE_REPO_PATH"):
    _repo = Path(_repo_env).resolve()
    for _p in (str(_repo / "src"), str(_repo)):
        if _p not in sys.path:
            sys.path.insert(0, _p)

import pytest
from tests.support.pipeline_helpers import PipelineTestContext, create_test_engine, restore_mock_client

from tests.conftest import *

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from chrys.service.llm.mock import MockResponse


@pytest.fixture
async def make_pipeline_ctx(
    tmp_path: Path,
) -> AsyncIterator[Callable[..., Awaitable[PipelineTestContext]]]:
    """Build and tear down an isolated mock-provider engine context per test."""
    contexts: list[PipelineTestContext] = []

    async def _make(responses: list[MockResponse], **kwargs: Any) -> PipelineTestContext:
        ctx = await create_test_engine(responses, tmp_path, **kwargs)
        contexts.append(ctx)
        return ctx

    yield _make

    for ctx in reversed(contexts):
        restore_mock_client(ctx)
        await ctx.cleanup()
