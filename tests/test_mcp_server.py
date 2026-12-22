"""Local MCP server (stdio, JSON-RPC 2.0) exposing one tool, search_verses.

Uses a fake search function, so no Ollama is needed. Edge cases:
- initialize returns protocol version, server info and the tools capability
- notifications (no id) get no reply
- tools/list shows exactly one tool with a required "situation" string
- tools/call returns verse text taken from the Bible, as text content
- missing or empty situation -> tool error (isError), not a crash
- k is clamped to 1..10
- unknown method -> JSON-RPC error -32601
"""
import json

from versesearch.mcp_server import handle


def fake_search(situation, k):
    rows = [{"reference": "Psalm 23:1", "text": "Yahweh is my shepherd; I shall lack nothing.", "note": ""}]
    return (rows * 20)[:k]


def call(method, params=None, id_=1):
    msg = {"jsonrpc": "2.0", "method": method}
    if id_ is not None:
        msg["id"] = id_
    if params is not None:
        msg["params"] = params
    return handle(msg, fake_search)


def test_initialize():
    r = call("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}})
    assert r["result"]["protocolVersion"] and "tools" in r["result"]["capabilities"]
    assert r["result"]["serverInfo"]["name"]


def test_notification_gets_no_reply():
    assert call("notifications/initialized", id_=None) is None


def test_tools_list():
    tools = call("tools/list")["result"]["tools"]
    assert [t["name"] for t in tools] == ["search_verses"]
    assert tools[0]["inputSchema"]["required"] == ["situation"]


def test_tools_call_returns_verses():
    r = call("tools/call", {"name": "search_verses", "arguments": {"situation": "I'm scared", "k": 2}})["result"]
    assert not r.get("isError")
    payload = json.loads(r["content"][0]["text"])
    assert [v["reference"] for v in payload["verses"]] == ["Psalm 23:1", "Psalm 23:1"]


def test_empty_situation_is_tool_error():
    r = call("tools/call", {"name": "search_verses", "arguments": {"situation": "  "}})["result"]
    assert r["isError"]


def test_k_is_clamped():
    r = call("tools/call", {"name": "search_verses", "arguments": {"situation": "x", "k": 99}})["result"]
    assert len(json.loads(r["content"][0]["text"])["verses"]) == 10


def test_unknown_method():
    assert call("resources/list")["error"]["code"] == -32601
