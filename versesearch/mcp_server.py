"""Local MCP server over stdio exposing one tool: search_verses(situation, k=5).

    python -m versesearch.mcp_server

Hand-written JSON-RPC 2.0 (newline-delimited messages on stdin/stdout), no SDK dependency.
Runs locally only; it is not deployed anywhere. Verse text in the result comes from the World
English Bible file, never from a model, so a client model can show it without making it up.
"""
from __future__ import annotations

import json
import sys
from typing import Callable

PROTOCOL_VERSION = "2025-06-18"

TOOL = {
    "name": "search_verses",
    "description": (
        "Find Bible verses that speak to a person's situation. Returns references with the exact "
        "World English Bible text. Quote only the returned text; do not quote verses from memory."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "situation": {"type": "string", "description": "The person's situation in their own words."},
            "k": {"type": "integer", "description": "How many verses (1-10, default 5).", "minimum": 1, "maximum": 10},
        },
        "required": ["situation"],
    },
}

SearchFn = Callable[[str, int], list[dict]]


def _result(id_, result):
    return {"jsonrpc": "2.0", "id": id_, "result": result}


def handle(msg: dict, search: SearchFn) -> dict | None:
    method, id_ = msg.get("method"), msg.get("id")
    if id_ is None:  # notification
        return None
    if method == "initialize":
        return _result(id_, {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "verse-search-prototype", "version": "0.1.0"},
        })
    if method == "ping":
        return _result(id_, {})
    if method == "tools/list":
        return _result(id_, {"tools": [TOOL]})
    if method == "tools/call":
        params = msg.get("params") or {}
        if params.get("name") != TOOL["name"]:
            return {"jsonrpc": "2.0", "id": id_, "error": {"code": -32602, "message": f"Unknown tool: {params.get('name')}"}}
        args = params.get("arguments") or {}
        situation = str(args.get("situation") or "").strip()
        if not situation:
            return _result(id_, {"isError": True, "content": [{"type": "text", "text": "situation must be a non-empty string"}]})
        try:
            k = max(1, min(10, int(args.get("k", 5))))
        except (TypeError, ValueError):
            k = 5
        verses = search(situation, k)
        return _result(id_, {"content": [{"type": "text", "text": json.dumps({"verses": verses}, ensure_ascii=False)}]})
    return {"jsonrpc": "2.0", "id": id_, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def _real_search() -> SearchFn:
    from pathlib import Path

    from . import llm
    from .bible import Bible
    from .retrieval import Searcher, load_corpus

    root = Path(__file__).resolve().parent.parent
    bible = Bible.from_vpl(root / "data" / "raw" / "web" / "engwebp_vpl.txt")
    searcher = Searcher(bible, embed_fn=llm.embed)
    notes = {d["ref"]: d["doc"][len(d["verse"]):].strip() for d in load_corpus(bible)}

    import numpy as np

    from .retrieval import QUERY_PREFIX

    def search(situation: str, k: int) -> list[dict]:
        qvec = np.asarray(llm.embed([QUERY_PREFIX + situation])[0], dtype=np.float32)
        qvec /= np.linalg.norm(qvec)
        ranked = searcher.hybrid_rank(situation, qvec)[:k]
        return [{"reference": searcher.refs[i], "text": searcher.corpus[i]["verse"], "note": notes[searcher.refs[i]]} for i in ranked]

    return search


def main() -> None:
    # MCP messages are UTF-8; Windows consoles default to a legacy code page otherwise.
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    search = _real_search()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
        else:
            reply = handle(msg, search)
        if reply is not None:
            sys.stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
