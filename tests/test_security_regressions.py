from __future__ import annotations

import asyncio
import threading

import pytest
from starlette.requests import Request

from agent_remote import llm, server


@pytest.fixture
def isolated_state(monkeypatch: pytest.MonkeyPatch) -> server.State:
    state = server.State()
    monkeypatch.setattr(server, "S", state)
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


def test_kill_all_remains_authoritative_during_in_flight_analysis(
    monkeypatch: pytest.MonkeyPatch, isolated_state: server.State
) -> None:
    analysis_started = threading.Event()
    release_analysis = threading.Event()

    def slow_explain(call: dict, goal: str, lang: str) -> dict:
        analysis_started.set()
        if not release_analysis.wait(timeout=5):
            raise TimeoutError("test did not release the analysis")
        return {"risk": "low"}

    monkeypatch.setattr(server.llm, "explain", slow_explain)

    async def exercise() -> dict:
        pending = asyncio.create_task(
            server.submit_call(
                server.CallIn(tool="read_file", args={"path": "notes.txt"}),
                _request(),
            )
        )
        try:
            started = await asyncio.wait_for(asyncio.to_thread(analysis_started.wait), timeout=2)
            assert started
            await server.kill(server.KillIn(on=True), _request())
        finally:
            release_analysis.set()
        return await pending

    result = asyncio.run(exercise())

    assert result["status"] == "denied"
    assert result["reason"] == "Kill switch"
    assert result["decided_by"] == "kill switch"
    assert isolated_state.killed is True


def test_widens_rejects_changes_to_existing_string_values() -> None:
    problem = llm.widens({"path": "safe.txt"}, {"path": "/etc/passwd"})

    assert problem == "changed string at args.path"


def test_widens_rejects_replacing_an_existing_string_with_another_type() -> None:
    problem = llm.widens({"path": "safe.txt"}, {"path": 42})

    assert problem == "changed string at args.path"


def test_widens_rejects_changes_to_existing_non_string_scalars() -> None:
    problem = llm.widens({"force": False}, {"force": True})

    assert problem == "changed value at args.force"


def test_widens_rejects_scalar_type_changes() -> None:
    problem = llm.widens({"force": False}, {"force": 0})

    assert problem == "args.force changed type"


@pytest.mark.parametrize(
    ("original", "rewritten", "path"),
    [
        ({"options": {"force": False}}, {"options": [False]}, "args.options"),
        ({"paths": ["safe.txt"]}, {"paths": {"first": "safe.txt"}}, "args.paths"),
        ({"force": False}, [False], "args"),
    ],
)
def test_widens_rejects_replacing_containers_with_different_types(
    original: object, rewritten: object, path: str
) -> None:
    assert llm.widens(original, rewritten) == f"{path} changed type"


def test_widens_allows_unchanged_strings_and_removing_scope() -> None:
    original = {
        "path": "safe.txt",
        "paths": ["safe.txt", "notes.txt"],
        "options": {"recursive": False, "force": False},
    }
    narrowed = {
        "path": "safe.txt",
        "paths": ["safe.txt"],
        "options": {"recursive": False},
    }

    assert llm.widens(original, narrowed) == ""


def test_widens_still_rejects_new_keys_and_list_items() -> None:
    assert llm.widens({"path": "safe.txt"}, {"path": "safe.txt", "force": True}) == (
        "new argument args.force"
    )
    assert llm.widens({"paths": ["safe.txt"]}, {"paths": ["safe.txt", "secrets.txt"]}) == (
        "added 'secrets.txt' to args.paths"
    )


def test_widens_rejects_adding_a_duplicate_list_item() -> None:
    assert llm.widens({"paths": ["safe.txt"]}, {"paths": ["safe.txt", "safe.txt"]}) == (
        "added 'safe.txt' to args.paths"
    )


def test_widens_allows_removing_keys_inside_a_retained_list_item() -> None:
    original = {"items": [{"path": "safe.txt", "force": False}, {"path": "notes.txt"}]}
    narrowed = {"items": [{"path": "safe.txt"}]}

    assert llm.widens(original, narrowed) == ""
