"""Deterministic citation verifier: no model involved.

Every quoted Bible passage in an answer is compared letter by letter (after normalising case,
punctuation and quote styles) with the public-domain World English Bible text of the verse it
is attributed to. Anything that is not an exact match is blocked.

Statuses
- exact              quote is a (piece of the) verse text                         -> allowed
- no_quote           reference only, the verse exists                             -> allowed
- near               most content words match: likely another translation or a
                     paraphrase. Not the text, so still blocked                   -> blocked
- mismatch           wording is not in that verse                                 -> blocked
- unknown_reference  the book, chapter or verse does not exist                    -> blocked
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .bible import Bible, Reference, find_references

ALLOWED = {"exact", "no_quote"}
MIN_QUOTE_WORDS = 4  # shorter quoted phrases ("shepherd") are words, not citations
NEAR_THRESHOLD = 0.5  # share of the quote's content words found in the verse

QUOTE_RE = re.compile(r"\"([^\"\n]+)\"|\u201c([^\u201d\n]+)\u201d")
STOPWORDS = set(
    "the and of to in a is that for you your i me my he his him it be will with not but are on as "
    "all who this they them their we us our have has was were by from at or so do don t s shall "
    "unto thee thou thy ye".split()
)


@dataclass
class Citation:
    ref: str
    quote: str | None
    status: str
    detail: str = ""

    @property
    def allowed(self) -> bool:
        return self.status in ALLOWED


@dataclass
class VerificationResult:
    citations: list[Citation] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(c.allowed for c in self.citations)


def normalise(text: str) -> str:
    text = text.lower()
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = re.sub(r"'", "", text)  # don't -> dont, so both spellings meet
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return text.strip()


# Translations render God's name differently (KJV "LORD", WEB "Yahweh"). Only used to tell
# "near" from "mismatch"; it never makes a quote exact.
SAME_WORD = {"lord": "yahweh", "jehovah": "yahweh"}


def _content_words(text: str) -> list[str]:
    words = [SAME_WORD.get(w, w) for w in normalise(text).split()]
    return [w for w in words if w not in STOPWORDS and len(w) > 2]


def match_quote(quote: str, verse_text: str) -> str:
    """'exact', 'near' or 'mismatch' for a quote against one verse (or joined range)."""
    target = f" {normalise(verse_text)} "
    pieces = [normalise(p) for p in re.split(r"\.\.\.|\u2026", quote)]
    pieces = [p for p in pieces if p]
    pos, exact = 0, bool(pieces)
    for p in pieces:
        idx = target.find(f" {p} ", pos)
        if idx < 0:
            exact = False
            break
        pos = idx + len(p) + 1
    if exact:
        return "exact"
    words = _content_words(quote)
    if not words:
        return "mismatch"
    verse_words = set(_content_words(verse_text))
    share = sum(w in verse_words for w in words) / len(words)
    return "near" if share >= NEAR_THRESHOLD else "mismatch"


def _quotes(text: str) -> list[tuple[int, int, str]]:
    out = []
    for m in QUOTE_RE.finditer(text):
        q = (m.group(1) or m.group(2)).strip()
        if len(normalise(q).split()) >= MIN_QUOTE_WORDS:
            out.append((m.start(), m.end(), q))
    return out


def _judge(ref: Reference, quote: str | None, bible: Bible) -> Citation:
    verse = bible.text(ref)
    if verse is None:
        why = "unknown book" if ref.book is None else "no such chapter/verse"
        return Citation(ref.label, quote, "unknown_reference", why)
    if quote is None:
        return Citation(ref.label, None, "no_quote")
    status = match_quote(quote, verse)
    return Citation(ref.label, quote, status, "" if status == "exact" else f"verse reads: {verse}")


PAIR_LINES_ABOVE = 2  # a quote may sit at most this many non-empty lines below its reference


def _pair(refs, quotes, text):
    """Pair each quote with one reference: the nearest reference on the same line (preferring one
    before the quote), else a reference at most PAIR_LINES_ABOVE non-empty lines above with no
    heading in between. Quotes that pair with nothing are not citations (e.g. the model's advice
    "You can say: ..." or the user's own words); unpaired references stand alone."""
    lines = text.split("\n")
    line_of = lambda pos: text.count("\n", 0, pos)
    pairs: dict[int, list[str]] = {}
    for qs, qe, q in quotes:
        ql = line_of(qs)
        same_line = [i for i, (rs, re_, _) in enumerate(refs) if line_of(rs) == ql]
        before = [i for i in same_line if refs[i][0] < qs]
        after = [i for i in same_line if refs[i][0] > qs]
        idx = before[-1] if before else (after[0] if after else None)
        if idx is None:
            seen, ln = 0, ql - 1
            while ln >= 0 and seen < PAIR_LINES_ABOVE:
                if lines[ln].strip():
                    on_line = [i for i, r in enumerate(refs) if line_of(r[0]) == ln]
                    if on_line:
                        idx = on_line[-1]
                        break
                    if lines[ln].lstrip().startswith("#"):
                        break
                    seen += 1
                ln -= 1
        if idx is not None:
            pairs.setdefault(idx, []).append(q)
    return pairs


def verify_answer(text: str, bible: Bible) -> VerificationResult:
    """Check every reference and every quoted passage in free text."""
    refs = find_references(text or "")
    quotes = _quotes(text or "")
    pairs = _pair(refs, quotes, text or "")
    result = VerificationResult()
    for i, (_, _, ref) in enumerate(refs):
        qs = pairs.get(i)
        if not qs:
            result.citations.append(_judge(ref, None, bible))
        else:
            # A reference with several quotes yields one citation per quote.
            for q in qs:
                result.citations.append(_judge(ref, q, bible))
    return result


def verify_explanation(why: str, picked_ref: str, bible: Bible) -> list[str]:
    """Problems in the one-sentence explanation of a picked verse (empty list = clean).

    The explanation may not name any other reference, and any quotation in it must be the
    picked verse's exact text."""
    problems = []
    verse = bible.text_of(picked_ref)
    for _, _, ref in find_references(why):
        if ref.label != picked_ref:
            problems.append(f"mentions {ref.label}, which is not the verse you picked ({picked_ref})")
    for _, _, q in _quotes(why):
        if verse is None or match_quote(q, verse) != "exact":
            problems.append(f'quote "{q}" is not the exact text of {picked_ref}; do not quote, paraphrase instead')
    return problems
