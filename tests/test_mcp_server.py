"""The MCP adapter itself.

Skipped unless the ``mcp`` extra is installed. The tool logic is covered by
``test_mcp_tools.py`` against :class:`ToolSession`; what is checked here is only
that the six tools are actually exposed and callable over the SDK, since the
SDK renamed its server class between 1.x and 2.x and both are in use.
"""

from __future__ import annotations

import asyncio
import json

import pytest
import yaml

from helpers import make_config
from protein_binder.mcp_server import build_server

pytest.importorskip("mcp", reason="install the 'mcp' extra to test the server adapter")

EXPECTED_TOOLS = {
    "diffuse_backbones",
    "design_sequences",
    "predict_complex",
    "score_affinity",
    "apply_filters",
    "get_run_summary",
}


@pytest.fixture
def server(tmp_path, synthetic_target):
    config = make_config(tmp_path, synthetic_target)
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(config.to_dict()), encoding="utf-8")
    return build_server(path, seed=0, runs_dir=tmp_path / "runs")


def test_all_six_tools_are_exposed(server):
    tools = asyncio.run(server.list_tools())
    assert {t.name for t in tools} == EXPECTED_TOOLS


def test_every_tool_carries_a_description_an_agent_can_act_on(server):
    for tool in asyncio.run(server.list_tools()):
        assert tool.description, f"{tool.name} has no description"
        assert len(tool.description) > 40, f"{tool.name}'s description is too thin"


def test_a_tool_call_returns_handles_and_numbers(server):
    result = asyncio.run(
        server.call_tool("diffuse_backbones", {"count": 2, "reason": "opening sweep"})
    )
    text = _text_of(result)
    payload = json.loads(text)
    assert len(payload["backbones"]) == 2
    assert "budget_remaining_s" in payload
    assert "ATOM" not in text


def test_the_loop_runs_over_the_sdk(server):
    diffused = json.loads(
        _text_of(asyncio.run(server.call_tool("diffuse_backbones", {"count": 1})))
    )
    backbone_id = diffused["backbones"][0]["backbone_id"]
    designed = json.loads(
        _text_of(
            asyncio.run(
                server.call_tool("design_sequences", {"backbone_id": backbone_id, "count": 2})
            )
        )
    )
    design_ids = [s["design_id"] for s in designed["sequences"]]
    scored = json.loads(
        _text_of(asyncio.run(server.call_tool("predict_complex", {"design_ids": design_ids})))
    )
    assert scored["n_scored"] == 2
    assert all("interface_pae" in s for s in scored["scores"])

    summary = json.loads(_text_of(asyncio.run(server.call_tool("get_run_summary", {}))))
    assert summary["n_designs"] == 2
    assert summary["budget"]["spent_seconds"] > 0


def _text_of(result) -> str:
    """Pull the JSON text out of whatever shape the SDK returned.

    mcp 1.x returns a list of content blocks; 2.x returns a result object with
    a ``content`` attribute. Both carry the payload as the first text block.
    """
    content = getattr(result, "content", result)
    if isinstance(content, tuple):
        content = content[0]
    block = content[0] if isinstance(content, list) else content
    return block.text
