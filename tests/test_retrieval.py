"""Retrieval scoring and BM25. Edge cases:
- a retrieved single verse inside a gold range counts as relevant (and the reverse)
- same book/chapter but non-overlapping verses is not relevant
- hit@5 / precision@5 / reciprocal rank on a hand-made ranking
- BM25 ranks the document that shares rare words first; stopwords alone match nothing
- reciprocal rank fusion rewards documents ranked well by both lists
"""
from versesearch.retrieval import BM25, overlaps, rrf, score_ranking, tokenize


def test_overlap_rules():
    assert overlaps("Philippians 4:6", "Philippians 4:6-7")
    assert overlaps("Philippians 4:6-7", "Philippians 4:7")
    assert not overlaps("Philippians 4:6", "Philippians 4:8-9")
    assert not overlaps("Psalm 23:1", "Philippians 4:6")


def test_score_ranking():
    gold = ["Psalm 23:1", "Philippians 4:6-7"]
    s = score_ranking(["John 3:16", "Philippians 4:7", "Psalm 23:1", "Romans 8:28", "Acts 1:1"], gold, k=5)
    assert s["hit"] == 1.0
    assert s["precision"] == 2 / 5
    assert s["rr"] == 1 / 2
    miss = score_ranking(["John 3:16"], gold, k=5)
    assert miss["hit"] == 0.0 and miss["rr"] == 0.0


def test_bm25_prefers_rare_shared_words():
    docs = ["the lord is my shepherd", "be strong and courageous do not be afraid", "the the the"]
    bm = BM25([tokenize(d) for d in docs])
    assert bm.rank(tokenize("I am afraid, help me be courageous"))[0] == 1
    assert all(s == 0 for s in bm.scores(tokenize("the and of")))


def test_rrf_rewards_agreement():
    fused = rrf([[0, 1, 2], [1, 0, 2]], k=60)
    assert set(fused[:2]) == {0, 1} and fused[2] == 2
