"""Run the whole evaluation and write results/results.md and results/details.jsonl.

    python eval/run_eval.py            # full run (uses cached model replies when present)
    python eval/run_eval.py --limit 5  # quick smoke run on the first 5 situations
    python eval/run_eval.py --no-cache # ask the models again

Needs a local Ollama server with gemma4:e4b and embeddinggemma-local (see README).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from versesearch import llm  # noqa: E402
from versesearch.bible import Bible  # noqa: E402
from versesearch.pipeline import constrained_answer, free_form_answer  # noqa: E402
from versesearch.retrieval import CACHE, Searcher, load_gold, score_ranking  # noqa: E402
from versesearch.verifier import verify_answer  # noqa: E402

K = 5
N_CANDIDATES = 8  # verses offered to the model in the constrained pipeline
N_PICKS = 3
RESULTS = ROOT / "results"


class CachedChat:
    """Deterministic chat calls (temperature 0, fixed seed) stored on disk so reruns are exact."""

    def __init__(self, use_cache: bool):
        self.path = CACHE / "llm_cache.jsonl"
        self.store: dict[str, str] = {}
        self.use_cache, self.calls, self.hits = use_cache, 0, 0
        if use_cache and self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self.store[row["key"]] = row["reply"]

    def __call__(self, messages, schema=None):
        key = hashlib.sha256(json.dumps([llm.CHAT_MODEL, llm.SEED, messages, schema], sort_keys=True).encode()).hexdigest()
        if self.use_cache and key in self.store:
            self.hits += 1
            return self.store[key]
        self.calls += 1
        reply = llm.chat(messages, schema=schema)
        self.store[key] = reply
        CACHE.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "reply": reply}) + "\n")
        return reply


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    bible = Bible.from_vpl(ROOT / "data" / "raw" / "web" / "engwebp_vpl.txt")
    gold = load_gold()
    rows = [json.loads(l) for l in (ROOT / "eval" / "situations.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = rows[: args.limit] if args.limit else rows
    situations = [r["situation"] for r in rows]

    # Guard against easy matches: no word in a situation may start with its topic word's stem
    # (first 5 letters: "anxiety" also catches "anxious"). Generic topic words are skipped.
    import re

    def leaks_topic(r):
        words = re.findall(r"[a-z]+", r["situation"].lower())
        stems = [w.lower()[:5] for w in r["topic"].split() if w.lower() not in {"others", "god"}]
        return any(w.startswith(s) for s in stems for w in words)

    leaks = [r for r in rows if leaks_topic(r)]
    if leaks:
        sys.exit(f"Situations contain their topic word: {leaks}")

    chat = CachedChat(use_cache=not args.no_cache)
    searcher = Searcher(bible, embed_fn=llm.embed, chat_fn=chat)
    qvecs = searcher.query_vectors(situations)

    # ---- 1. retrieval -------------------------------------------------------
    methods = ["bm25", "embed", "hybrid", "hybrid+rerank"]
    sums = {m: Counter() for m in methods}
    details = []
    for i, r in enumerate(rows):
        s, g = r["situation"], gold[r["topic"]]
        ranks = {"bm25": searcher.bm25_rank(s), "embed": searcher.embed_rank(qvecs[i])}
        ranks["hybrid"] = searcher.hybrid_rank(s, qvecs[i])
        ranks["hybrid+rerank"] = searcher.rerank(s, ranks["hybrid"])
        d = {"topic": r["topic"], "situation": s, "top5": {}}
        for m in methods:
            top = [searcher.refs[j] for j in ranks[m][:K]]
            sums[m].update(score_ranking(top, g, K))
            d["top5"][m] = top
        d["_hybrid"] = ranks["hybrid"]
        details.append(d)
        print(f"[retrieval {i + 1}/{len(rows)}] {s[:60]}", flush=True)

    n = len(rows)
    retrieval_table = [
        "| Method | Hit@5 | Precision@5 | MRR@5 |",
        "|---|---|---|---|",
    ]
    labels = {
        "bm25": "Baseline: keyword (BM25)",
        "embed": "Embeddings only (EmbeddingGemma)",
        "hybrid": "Hybrid: BM25 + embeddings (RRF)",
        "hybrid+rerank": "Hybrid + rerank by gemma4:e4b",
    }
    for m in methods:
        retrieval_table.append(
            f"| {labels[m]} | {pct(sums[m]['hit'] / n)} | {pct(sums[m]['precision'] / n)} | {sums[m]['rr'] / n:.3f} |"
        )

    # ---- 2. made-up quotes: free-form vs constrained ---------------------------
    free = Counter()
    cons = Counter()
    for i, d in enumerate(details):
        s = d["situation"]
        answer = free_form_answer(s, chat)
        res = verify_answer(answer, bible)
        quoted = [c for c in res.citations if c.quote is not None]
        free.update(answers=1, citations=len(res.citations), quoted=len(quoted))
        free.update(c.status for c in res.citations)
        free["answers_blocked"] += 0 if res.ok else 1
        d["free_form"] = {"answer": answer, "citations": [c.__dict__ for c in res.citations]}

        cands = [searcher.refs[j] for j in d.pop("_hybrid")[:N_CANDIDATES]]
        out = constrained_answer(s, cands, bible, chat, n_picks=N_PICKS)
        rendered = out.render()
        res2 = verify_answer(rendered, bible)
        cons.update(answers=1, citations=len(res2.citations), quoted=sum(c.quote is not None for c in res2.citations))
        cons.update(c.status for c in res2.citations)
        cons["answers_blocked"] += 0 if res2.ok else 1
        cons["retries"] += out.retries
        cons["answers_retried"] += 1 if out.retries else 0
        cons["failed_validation"] += 1 if out.failed_validation else 0
        cons["first_try_problems"] += len(out.errors[0]) if out.errors else 0
        cons["relevant_picks"] += sum(any(
            __import__("versesearch.retrieval", fromlist=["overlaps"]).overlaps(p.ref, g) for g in gold[d["topic"]]) for p in out.picks)
        d["constrained"] = {"candidates": cands, "answer": rendered, "retries": out.retries,
                            "failed_validation": out.failed_validation, "errors": out.errors,
                            "citations": [c.__dict__ for c in res2.citations]}
        print(f"[quotes {i + 1}/{n}] free blocked={not res.ok} constrained retries={out.retries}", flush=True)

    def wrong(c: Counter) -> int:
        return c["near"] + c["mismatch"] + c["unknown_reference"]

    quote_table = [
        "| | Free-form (model quotes from memory) | Constrained (model picks numbers, code inserts text) |",
        "|---|---|---|",
        f"| Answers | {free['answers']} | {cons['answers']} |",
        f"| Verse citations | {free['citations']} | {cons['citations']} |",
        f"| Exact WEB text (or reference only, verse exists) | {free['exact'] + free['no_quote']} | {cons['exact'] + cons['no_quote']} |",
        f"| Wording close to the verse, not the text (other translation / paraphrase) | {free['near']} | {cons['near']} |",
        f"| Wording not in the cited verse | {free['mismatch']} | {cons['mismatch']} |",
        f"| Verse does not exist | {free['unknown_reference']} | {cons['unknown_reference']} |",
        f"| **Citations blocked by the verifier** | **{wrong(free)} ({pct(wrong(free) / max(free['citations'], 1))})** | **{wrong(cons)} ({pct(wrong(cons) / max(cons['citations'], 1))})** |",
        f"| Answers with at least one blocked citation | {free['answers_blocked']} ({pct(free['answers_blocked'] / n)}) | {cons['answers_blocked']} ({pct(cons['answers_blocked'] / n)}) |",
    ]
    loop_lines = [
        f"- Answers that needed a retry: {cons['answers_retried']} of {n} (total retries {cons['retries']}).",
        f"- Problems found in first replies (bad number, duplicate, quote or extra reference in the explanation): {cons['first_try_problems']}.",
        f"- Answers still failing after 2 retries (bad explanation dropped, verse kept): {cons['failed_validation']}.",
        f"- Picked verses that are in the situation's topic list: {cons['relevant_picks']} of {n * N_PICKS} ({pct(cons['relevant_picks'] / (n * N_PICKS))}).",
    ]

    elapsed = time.time() - t0
    RESULTS.mkdir(exist_ok=True)
    meta = (
        f"Run: {time.strftime('%Y-%m-%d %H:%M')} · situations: {n} · topics: {len({r['topic'] for r in rows})} · "
        f"searchable verses: {len(searcher.refs)} · chat model: {llm.CHAT_MODEL} (temperature 0, seed {llm.SEED}) · "
        f"embedding model: {llm.EMBED_MODEL} · new model calls: {chat.calls}, cached: {chat.hits} · "
        f"{elapsed / 60:.1f} min · {platform.system()} {platform.machine()}"
    )
    md = "\n".join([
        "# Results", "", meta, "",
        f"## 1. Retrieval: situation -> top {K} verses", "",
        "Relevant = the verse (or an overlapping range) is listed under the situation's topic in the dataset's `topic_verses`.", "",
        *retrieval_table, "",
        "## 2. Made-up quotes: free-form vs constrained", "",
        "Every citation is checked by the deterministic verifier against the World English Bible.", "",
        *quote_table, "",
        "Constrained pipeline, check-and-retry loop:", "",
        *loop_lines, "",
    ])
    (RESULTS / "results.md").write_text(md, encoding="utf-8")
    with (RESULTS / "details.jsonl").open("w", encoding="utf-8") as f:
        for d in details:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print("\n" + md)


if __name__ == "__main__":
    main()
