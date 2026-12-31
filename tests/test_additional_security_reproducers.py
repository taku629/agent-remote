from __future__ import annotations

import asyncio
import threading
from pathlib import Path

import pytest
from starlette.requests import Request

from agent_remote import server


@pytest.fixture
def isolated_state(monkeypatch: pytest.MonkeyPatch) -> server.State:
    state = server.State()
    monkeypatch.setattr(server, "S", state)
    monkeypatch.setattr(server, "TOKEN", "")
    return state


def _request() -> Request:
    return Request(
        {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/",
            "raw_path": b"/",
            "query_string": b"",
            "headers": [],
            "client": ("testclient", 123),
            "server": ("testserver", 80),
        }
    )


def test_fix_race_cannot_overwrite_kill_all_denial(
    monkeypatch: pytest.MonkeyPatch, isolated_state: server.State
) -> None:
    """A completed Fix must not replace the denial written by Kill All."""
    amend_started = threading.Event()
    release_amend = threading.Event()

    def slow_amend(call: dict, instruction: str) -> dict:
        amend_started.set()
        if not release_amend.wait(timeout=5):
            raise TimeoutError("test did not release the amendment")
        return {"args": call["args"], "note": "controlled test rewrite"}

    monkeypatch.setattr(server.llm, "amend", slow_amend)
    cid = "fix-kill-race"
    isolated_state.calls[cid] = {
        "id": cid,
        "agent": "test-agent",
        "goal": "",
        "tool": "write_file",
        "args": {"path": "safe.txt"},
        "status": "pending",
        "created": 0,
    }

    async def exercise() -> dict:
        fix = asyncio.create_task(
            server.decide(
                cid,
                server.DecisionIn(verdict="fix", note="keep the existing safe path"),
                _request(),
            )
        )
        try:
            started = await asyncio.wait_for(
                asyncio.to_thread(amend_started.wait), timeout=2
            )
            assert started
            await server.kill(server.KillIn(on=True), _request())
            assert isolated_state.calls[cid]["status"] == "denied"
        finally:
            release_amend.set()

        with pytest.raises(server.HTTPException) as exc:
            await fix
        assert exc.value.status_code == 409
        return await server.wait_call(cid, _request())

    result = asyncio.run(exercise())

    assert result["status"] == "denied"
    assert result["decided_by"] == "kill switch"
    assert isolated_state.killed is True


def test_stage_escapes_tool_name_before_html_insertion() -> None:
    """The API-controlled tool name must be escaped before the HTML sink."""
    stage = Path(__file__).parents[1] / "agent_remote" / "web" / "stage.html"
    source = stage.read_text(encoding="utf-8")

    assert "→ ${esc(c.tool)} " in source
    assert "term.insertAdjacentHTML('beforeend',line)" in source
    assert "→ ${c.tool} " not in source
