"""Situation -> verses retrieval.

Searchable corpus: every verse reference that appears anywhere in the topic dataset
(topic_verses, verse_meanings, devotionals). Each document's text is the World English Bible
text, plus the plain-English note and takeaway from verse_meanings when the verse has one.
Topic names, topic answers and the topic -> verse lists are never indexed: topic_verses is the
answer key only.

Methods
- bm25            keyword search (baseline)
- embed           EmbeddingGemma vectors, cosine similarity
- hybrid          reciprocal rank fusion of bm25 and embed (k=60, untuned)
- hybrid+rerank   the local chat model reorders hybrid's top RERANK_POOL candidates
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from .bible import Bible, parse_reference

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "cache"
RERANK_POOL = 15

STOP = set(
    "a an the and or but if of to in on at for with from by as is are was were be been being am i me my "
    "mine you your yours he him his she her it its we us our they them their this that these those "
    "what which who whom do does did doing have has had not no so too very just can will would "
    "should could shall may might must up down out over about into than then there here when where "
    "why how all any each every some such only own same other again once more most both few nor "
    "ve ll re s t d m don didn doesn isn aren wasn weren won wouldn couldn shouldn haven hasn hadn "
    "im ive id keep get got go going know feel like really still even".split()
)


def _stem(w: str) -> str:
    for suf in ("ingly", "ing", "edly", "ed", "ies", "es", "s", "ly"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z]+", text.lower().replace("\u2019", "'").replace("'", ""))
    return [_stem(w) for w in words if w not in STOP and len(w) > 1]


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.tf = [Counter(d) for d in docs]
        self.avgdl = sum(len(d) for d in docs) / max(len(docs), 1)
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for tf, d in zip(self.tf, self.docs):
            s = 0.0
            for t in query:
                f = tf.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avgdl))
            out.append(s)
        return out

    def rank(self, query: list[str]) -> list[int]:
        s = self.scores(query)
        return sorted(range(len(s)), key=lambda i: (-s[i], i))


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    score: dict[int, float] = {}
    for ranking in rankings:
        for pos, idx in enumerate(ranking):
            score[idx] = score.get(idx, 0.0) + 1.0 / (k + pos + 1)
    return sorted(score, key=lambda i: (-score[i], i))


# --- scoring -----------------------------------------------------------------

def _verses(label: str) -> set[tuple[str, int, int]]:
    r = parse_reference(label)
    return {(r.book, r.chapter, v) for v in range(r.verse_start, r.verse_end + 1)}


def overlaps(a: str, b: str) -> bool:
    return bool(_verses(a) & _verses(b))


def score_ranking(ranked: list[str], gold: list[str], k: int = 5) -> dict:
    top = ranked[:k]
    rel = [any(overlaps(r, g) for g in gold) for r in top]
    first = next((i for i, x in enumerate(rel) if x), None)
    return {
        "hit": 1.0 if any(rel) else 0.0,
        "precision": sum(rel) / k,
        "rr": 0.0 if first is None else 1.0 / (first + 1),
    }


# --- corpus and searcher -----------------------------------------------------

def _read_csv(name: str) -> list[dict]:
    with open(DATA / "zenodo" / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_gold() -> dict[str, list[str]]:
    gold: dict[str, list[str]] = {}
    for row in _read_csv("topic_verses.csv"):
        gold.setdefault(row["topic"], []).append(row["reference"])
    return gold


def load_corpus(bible: Bible) -> list[dict]:
    notes = {r["reference"]: f'{r["meaning"]} {r["takeaway"]}' for r in _read_csv("verse_meanings.csv")}
    refs: list[str] = []
    for name in ("topic_verses.csv", "verse_meanings.csv", "devotionals.csv"):
        for row in _read_csv(name):
            if row["reference"] not in refs:
                refs.append(row["reference"])
    corpus = []
    for ref in refs:
        text = bible.text_of(ref)
        corpus.append({"ref": ref, "verse": text, "doc": f"{text} {notes.get(ref, '')}".strip()})
    return corpus


def _cached_embeddings(texts: list[str], prefix: str, embed_fn) -> np.ndarray:
    from .llm import EMBED_MODEL

    CACHE.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps([EMBED_MODEL, prefix, texts]).encode()).hexdigest()[:16]
    path = CACHE / f"emb_{key}.npy"
    if path.exists():
        return np.load(path)
    vecs = []
    for i in range(0, len(texts), 32):
        vecs += embed_fn([prefix + t for t in texts[i : i + 32]])
    arr = np.asarray(vecs, dtype=np.float32)
    arr /= np.linalg.norm(arr, axis=1, keepdims=True)
    np.save(path, arr)
    return arr


# EmbeddingGemma's documented retrieval prompts.
QUERY_PREFIX = "task: search result | query: "
DOC_PREFIX = "title: none | text: "

RERANK_SYSTEM = (
    "You rank Bible verses for a Bible app. Given a user's situation and numbered verses, return the "
    "numbers of the 5 verses that speak most directly to the situation, best first."
)
RERANK_SCHEMA = {
    "type": "object",
    "properties": {"numbers": {"type": "array", "items": {"type": "integer"}}},
    "required": ["numbers"],
}


class Searcher:
    def __init__(self, bible: Bible, embed_fn=None, chat_fn=None):
        self.bible = bible
        self.corpus = load_corpus(bible)
        self.refs = [d["ref"] for d in self.corpus]
        self.bm25 = BM25([tokenize(d["doc"]) for d in self.corpus])
        self.embed_fn, self.chat_fn = embed_fn, chat_fn
        self.doc_vecs = None
        if embed_fn is not None:
            self.doc_vecs = _cached_embeddings([d["doc"] for d in self.corpus], DOC_PREFIX, embed_fn)

    def query_vectors(self, situations: list[str]) -> np.ndarray:
        return _cached_embeddings(situations, QUERY_PREFIX, self.embed_fn)

    def bm25_rank(self, situation: str) -> list[int]:
        return self.bm25.rank(tokenize(situation))

    def embed_rank(self, qvec: np.ndarray) -> list[int]:
        sims = self.doc_vecs @ qvec
        return [int(i) for i in np.argsort(-sims, kind="stable")]

    def hybrid_rank(self, situation: str, qvec: np.ndarray) -> list[int]:
        return rrf([self.bm25_rank(situation), self.embed_rank(qvec)])

    def rerank(self, situation: str, ranked: list[int]) -> list[int]:
        pool = ranked[:RERANK_POOL]
        listing = "\n".join(f"{i}. {self.refs[d]}: {self.corpus[d]['verse']}" for i, d in enumerate(pool, 1))
        raw = self.chat_fn(
            [{"role": "system", "content": RERANK_SYSTEM},
             {"role": "user", "content": f'Situation: "{situation}"\n\nVerses:\n{listing}'}],
            schema=RERANK_SCHEMA,
        )
        try:
            nums = [int(n) for n in json.loads(raw)["numbers"]]
        except (ValueError, KeyError, TypeError):
            nums = []
        chosen = []
        for n in nums:
            if 1 <= n <= len(pool) and pool[n - 1] not in chosen:
                chosen.append(pool[n - 1])
        # Anything the model did not pick keeps its hybrid order behind the picks.
        return chosen + [d for d in ranked if d not in chosen]
