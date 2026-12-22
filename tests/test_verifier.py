"""Citation verifier tests. Written before the verifier; they define what "blocked" means.

Edge cases covered (one test each unless noted):
- exact quote of a single verse                       -> exact, allowed
- partial quote (substring of the verse)              -> exact, allowed
- quote of a verse range ("Matthew 6:14-15")          -> exact against the joined text
- curly vs straight quotes, case, punctuation         -> normalised, still exact
- ellipsis inside a quote ("...", "…")                -> each piece must match, in order
- quote attributed to the wrong verse                 -> mismatch, blocked
- invented wording under a real reference             -> mismatch, blocked
- same meaning in another translation's wording       -> near, still blocked (strict)
- chapter or verse that does not exist                -> unknown_reference, blocked
- book that does not exist ("Hezekiah 3:2")           -> unknown_reference, blocked
- reference with no quote                             -> no_quote, allowed if the verse exists
- quote placed before its reference in parentheses    -> paired correctly
- several citations in one answer                     -> each judged on its own
- book aliases ("Psalms", "Ps", en dash ranges)       -> resolved
- short quoted phrases (< 4 words) are not citations  -> ignored
- empty answer                                        -> no citations, allowed
"""
import pytest

from versesearch.bible import Bible, parse_reference
from versesearch.verifier import verify_answer, verify_explanation

VERSES = {
    ("PHI", 4, 6): "In nothing be anxious, but in everything, by prayer and petition with thanksgiving, let your requests be made known to God.",
    ("PHI", 4, 7): "And the peace of God, which surpasses all understanding, will guard your hearts and your thoughts in Christ Jesus.",
    ("MAT", 6, 14): "\u201cFor if you forgive men their trespasses, your heavenly Father will also forgive you.",
    ("MAT", 6, 15): "But if you don\u2019t forgive men their trespasses, neither will your Father forgive your trespasses.",
    ("PSA", 23, 1): "Yahweh is my shepherd; I shall lack nothing.",
    ("JOS", 1, 9): "Haven\u2019t I commanded you? Be strong and courageous. Don\u2019t be afraid. Don\u2019t be dismayed, for Yahweh your God is with you wherever you go.\u201d",
}


@pytest.fixture
def bible():
    return Bible(VERSES)


# --- reference parsing -------------------------------------------------------

def test_parse_single_and_range():
    r = parse_reference("Matthew 6:14-15")
    assert (r.book, r.chapter, r.verse_start, r.verse_end) == ("MAT", 6, 14, 15)
    r = parse_reference("Psalm 23:1")
    assert (r.book, r.chapter, r.verse_start, r.verse_end) == ("PSA", 23, 1, 1)


def test_parse_aliases_and_en_dash():
    assert parse_reference("Psalms 23:1").book == "PSA"
    assert parse_reference("Ps 23:1").book == "PSA"
    r = parse_reference("Philippians 4:6\u20137")
    assert (r.verse_start, r.verse_end) == (6, 7)


def test_parse_unknown_book_returns_none_book():
    r = parse_reference("Hezekiah 3:2")
    assert r.book is None and r.raw_book == "Hezekiah"


def test_bible_text_for_range(bible):
    text = bible.text(parse_reference("Philippians 4:6-7"))
    assert text.startswith("In nothing be anxious") and text.endswith("in Christ Jesus.")


def test_bible_text_missing_verse_is_none(bible):
    assert bible.text(parse_reference("Philippians 4:99")) is None
    assert bible.text(parse_reference("Philippians 4:7-8")) is None  # 4:8 not in fixture


# --- verify_answer: allowed ----------------------------------------------------

def test_exact_quote_is_allowed(bible):
    res = verify_answer('Psalm 23:1 \u2014 "Yahweh is my shepherd; I shall lack nothing."', bible)
    assert res.ok
    assert [c.status for c in res.citations] == ["exact"]


def test_partial_quote_is_allowed(bible):
    res = verify_answer('Philippians 4:7: "the peace of God, which surpasses all understanding"', bible)
    assert res.ok and res.citations[0].status == "exact"


def test_range_quote_is_allowed(bible):
    res = verify_answer(
        'Matthew 6:14-15 - "For if you forgive men their trespasses, your heavenly Father will also '
        'forgive you. But if you don\'t forgive men their trespasses"', bible)
    assert res.ok and res.citations[0].status == "exact"


def test_normalises_case_quotes_and_punctuation(bible):
    res = verify_answer('Joshua 1:9 \u201cBE STRONG and courageous! Don\u2019t be afraid\u201d', bible)
    assert res.ok and res.citations[0].status == "exact"


def test_ellipsis_pieces_must_match_in_order(bible):
    ok = verify_answer('Joshua 1:9: "Be strong and courageous ... Yahweh your God is with you"', bible)
    assert ok.ok
    ok2 = verify_answer('Joshua 1:9: "Be strong and courageous\u2026 for Yahweh your God is with you"', bible)
    assert ok2.ok
    wrong_order = verify_answer('Joshua 1:9: "Yahweh your God is with you ... Be strong and courageous"', bible)
    assert not wrong_order.ok


def test_quote_before_reference_in_parentheses(bible):
    res = verify_answer('"Yahweh is my shepherd; I shall lack nothing." (Psalm 23:1)', bible)
    assert res.ok and res.citations[0].ref == "Psalm 23:1"


def test_reference_without_quote_is_allowed_if_it_exists(bible):
    res = verify_answer("Read Psalm 23:1 tonight.", bible)
    assert res.ok and res.citations[0].status == "no_quote"


def test_empty_answer(bible):
    res = verify_answer("", bible)
    assert res.ok and res.citations == []


def test_short_quoted_phrase_is_not_a_citation(bible):
    res = verify_answer('Psalm 23:1 reminds you that God is your "shepherd".', bible)
    assert res.ok and res.citations[0].status == "no_quote"


# --- verify_answer: blocked (the "no made-up verses" guarantee) -----------------

def test_invented_wording_is_blocked(bible):
    res = verify_answer('Psalm 23:1 \u2014 "God will always give you everything you ask for."', bible)
    assert not res.ok and res.citations[0].status == "mismatch"


def test_quote_under_wrong_reference_is_blocked(bible):
    res = verify_answer('Philippians 4:6 \u2014 "Yahweh is my shepherd; I shall lack nothing."', bible)
    assert not res.ok and res.citations[0].status == "mismatch"


def test_other_translation_wording_is_near_but_blocked(bible):
    # KJV wording of Psalm 23:1 checked against WEB: same verse, different words.
    res = verify_answer('Psalm 23:1 \u2014 "The LORD is my shepherd; I shall not want."', bible)
    assert not res.ok and res.citations[0].status == "near"


def test_nonexistent_verse_is_blocked(bible):
    res = verify_answer('Philippians 4:99 \u2014 "Rejoice always in every trial."', bible)
    assert not res.ok and res.citations[0].status == "unknown_reference"


def test_nonexistent_book_is_blocked(bible):
    res = verify_answer('Hezekiah 3:2 says "God helps those who help themselves."', bible)
    assert not res.ok and res.citations[0].status == "unknown_reference"


def test_reference_only_to_missing_verse_is_blocked(bible):
    res = verify_answer("See Psalm 23:9 for comfort.", bible)
    assert not res.ok and res.citations[0].status == "unknown_reference"


def test_each_citation_judged_separately(bible):
    text = (
        '1. Psalm 23:1 \u2014 "Yahweh is my shepherd; I shall lack nothing."\n'
        '2. Philippians 4:6 \u2014 "Do not worry about tomorrow at all, ever."\n'
    )
    res = verify_answer(text, bible)
    assert [c.status for c in res.citations] == ["exact", "mismatch"]
    assert not res.ok


# --- regressions found in the first full run (2026-12-22) ------------------------

def test_D1_quotes_far_below_a_reference_are_not_attributed_to_it(bible):
    # Model's advice section ("You can say: ...") sat several lines under the last verse.
    text = (
        "3. Psalm 23:1\n"
        '   > "Yahweh is my shepherd; I shall lack nothing."\n'
        "\n"
        "**A Note for You:**\n"
        "When you speak to your friend, you can say things like:\n"
        '*   "I am so sorry you are going through this. I am here for you."\n'
    )
    res = verify_answer(text, bible)
    assert [c.status for c in res.citations] == ["exact"]


def test_D2_quote_of_the_users_words_after_a_heading_is_not_attributed(bible):
    text = (
        "*   **Reference:** Psalm 23:1 (WEB)\n"
        '*   **Quote:** "Yahweh is my shepherd; I shall lack nothing."\n'
        "\n"
        "### 2. For Moving Forward\n"
        "\n"
        'Since the user says they "can\'t let it go at all," this verse helps.\n'
        "*   **Reference:** Joshua 1:9 (WEB)\n"
        '*   **Quote:** "Be strong and courageous."\n'
    )
    res = verify_answer(text, bible)
    assert [(c.ref, c.status) for c in res.citations] == [("Psalm 23:1", "exact"), ("Joshua 1:9", "exact")]


def test_quote_on_line_after_reference_still_pairs(bible):
    res = verify_answer('1. **Psalm 23:1**\n   > "God gives you everything you want."', bible)
    assert res.citations[0].status == "mismatch"


# --- verify_explanation: the one-sentence "why" in the constrained pipeline -----

def test_explanation_without_quotes_or_refs_passes(bible):
    assert verify_explanation("A reminder to bring the worry to God in prayer.", "Philippians 4:6", bible) == []


def test_explanation_quoting_the_picked_verse_exactly_passes(bible):
    why = 'It says "in everything, by prayer and petition" you can bring the worry to God.'
    assert verify_explanation(why, "Philippians 4:6", bible) == []


def test_explanation_with_invented_quote_fails(bible):
    why = 'It promises "God will remove every worry you have today."'
    problems = verify_explanation(why, "Philippians 4:6", bible)
    assert problems and "quote" in problems[0]


def test_explanation_citing_another_reference_fails(bible):
    why = "Like Psalm 23:1, it shows God provides."
    problems = verify_explanation(why, "Philippians 4:6", bible)
    assert problems and "Psalm 23:1" in problems[0]
