"""Constrained answer pipeline: the model picks numbers, code inserts the verse text.

Uses a scripted fake model, so no Ollama is needed. Edge cases:
- clean first reply                              -> no retry, verse text comes from the Bible
- invented quote in the explanation              -> error sent back, fixed on retry
- reply that never gets fixed (3 bad replies)    -> stops after 2 retries, bad explanation dropped
- number outside the candidate list              -> rejected and retried
- duplicate numbers                              -> rejected and retried
- invalid JSON                                   -> retried; if still broken, falls back to the top candidates
- final rendered answer always passes verify_answer, whatever the model wrote
"""
import json

from versesearch.bible import Bible
from versesearch.pipeline import constrained_answer
from versesearch.verifier import verify_answer

VERSES = {
    ("PHI", 4, 6): "In nothing be anxious, but in everything, by prayer and petition with thanksgiving, let your requests be made known to God.",
    ("PSA", 23, 1): "Yahweh is my shepherd; I shall lack nothing.",
    ("JOS", 1, 9): "Haven\u2019t I commanded you? Be strong and courageous. Don\u2019t be afraid. Don\u2019t be dismayed, for Yahweh your God is with you wherever you go.\u201d",
}
CANDIDATES = ["Philippians 4:6", "Psalm 23:1", "Joshua 1:9"]


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, messages, schema=None):
        self.calls.append(messages)
        return self.replies.pop(0)


def reply(*picks):
    return json.dumps({"picks": [{"number": n, "why": w} for n, w in picks]})


def run(replies):
    llm = FakeLLM(replies)
    out = constrained_answer("I have an interview tomorrow and I'm scared.", CANDIDATES, Bible(VERSES), llm, n_picks=2)
    return out, llm


def test_clean_reply_no_retry_and_text_from_bible():
    out, llm = run([reply((1, "Bring the worry to God in prayer."), (3, "God goes with you into the room."))])
    assert out.retries == 0 and len(llm.calls) == 1
    assert [p.ref for p in out.picks] == ["Philippians 4:6", "Joshua 1:9"]
    assert out.picks[0].text == VERSES[("PHI", 4, 6)]
    assert verify_answer(out.render(), Bible(VERSES)).ok


def test_invented_quote_is_sent_back_and_fixed():
    bad = reply((1, 'It promises "God will remove every worry you have today."'), (2, "God provides."))
    good = reply((1, "Bring the worry to God in prayer."), (2, "God provides what you need."))
    out, llm = run([bad, good])
    assert out.retries == 1
    assert "not the exact text" in llm.calls[1][-1]["content"]
    assert verify_answer(out.render(), Bible(VERSES)).ok


def test_gives_up_after_two_retries_and_drops_bad_explanation():
    bad = reply((1, 'It says "God will remove every worry you have today."'), (2, "God provides."))
    out, llm = run([bad, bad, bad])
    assert len(llm.calls) == 3 and out.retries == 2 and out.failed_validation
    assert out.picks[0].why == ""  # explanation removed, verse kept
    assert out.picks[1].why == "God provides."
    assert verify_answer(out.render(), Bible(VERSES)).ok


def test_number_out_of_range_is_retried():
    out, llm = run([reply((9, "x"), (1, "y")), reply((1, "Pray."), (2, "God provides."))])
    assert out.retries == 1 and "9" in llm.calls[1][-1]["content"]


def test_duplicate_numbers_are_retried():
    out, _ = run([reply((1, "a"), (1, "b")), reply((1, "Pray."), (2, "God provides."))])
    assert out.retries == 1 and [p.ref for p in out.picks] == ["Philippians 4:6", "Psalm 23:1"]


def test_broken_json_falls_back_to_top_candidates():
    out, llm = run(["not json", "still not json", "{"])
    assert len(llm.calls) == 3 and out.failed_validation
    assert [p.ref for p in out.picks] == CANDIDATES[:2]
    assert all(p.why == "" for p in out.picks)
    assert verify_answer(out.render(), Bible(VERSES)).ok


def test_rendered_answer_never_contains_unverified_quotes():
    # Model mentions a different reference and quotes a fake line every time.
    bad = reply((1, 'Like John 3:16, "you will get the job for sure today."'), (2, 'Psalm 23:1 says "relax and be happy always."'))
    out, _ = run([bad, bad, bad])
    res = verify_answer(out.render(), Bible(VERSES))
    assert res.ok
