"""Bible text lookup (World English Bible, verse-per-line file) and reference parsing."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

# English book name -> code used by the eBible.org VPL file.
BOOKS = {
    "Genesis": "GEN", "Exodus": "EXO", "Leviticus": "LEV", "Numbers": "NUM", "Deuteronomy": "DEU",
    "Joshua": "JOS", "Judges": "JDG", "Ruth": "RUT", "1 Samuel": "1SA", "2 Samuel": "2SA",
    "1 Kings": "1KI", "2 Kings": "2KI", "1 Chronicles": "1CH", "2 Chronicles": "2CH", "Ezra": "EZR",
    "Nehemiah": "NEH", "Esther": "EST", "Job": "JOB", "Psalm": "PSA", "Proverbs": "PRO",
    "Ecclesiastes": "ECC", "Song of Solomon": "SOL", "Isaiah": "ISA", "Jeremiah": "JER",
    "Lamentations": "LAM", "Ezekiel": "EZE", "Daniel": "DAN", "Hosea": "HOS", "Joel": "JOE",
    "Amos": "AMO", "Obadiah": "OBA", "Jonah": "JON", "Micah": "MIC", "Nahum": "NAH",
    "Habakkuk": "HAB", "Zephaniah": "ZEP", "Haggai": "HAG", "Zechariah": "ZEC", "Malachi": "MAL",
    "Matthew": "MAT", "Mark": "MAR", "Luke": "LUK", "John": "JOH", "Acts": "ACT", "Romans": "ROM",
    "1 Corinthians": "1CO", "2 Corinthians": "2CO", "Galatians": "GAL", "Ephesians": "EPH",
    "Philippians": "PHI", "Colossians": "COL", "1 Thessalonians": "1TH", "2 Thessalonians": "2TH",
    "1 Timothy": "1TI", "2 Timothy": "2TI", "Titus": "TIT", "Philemon": "PHM", "Hebrews": "HEB",
    "James": "JAM", "1 Peter": "1PE", "2 Peter": "2PE", "1 John": "1JO", "2 John": "2JO",
    "3 John": "3JO", "Jude": "JUD", "Revelation": "REV",
}

ALIASES = {
    "psalms": "PSA", "ps": "PSA", "psa": "PSA", "song of songs": "SOL", "songs": "SOL",
    "revelations": "REV", "prov": "PRO", "isa": "ISA", "jer": "JER", "matt": "MAT", "mt": "MAT",
    "rom": "ROM", "phil": "PHI", "eph": "EPH", "col": "COL", "gal": "GAL", "heb": "HEB",
    "jas": "JAM", "deut": "DEU", "gen": "GEN", "ex": "EXO", "exod": "EXO", "josh": "JOS",
    "eccl": "ECC", "lam": "LAM", "rev": "REV", "1 cor": "1CO", "2 cor": "2CO", "1 pet": "1PE",
    "2 pet": "2PE", "1 thess": "1TH", "2 thess": "2TH", "1 tim": "1TI", "2 tim": "2TI",
}
ALIASES.update({name.lower(): code for name, code in BOOKS.items()})
CODE_TO_NAME = {code: name for name, code in BOOKS.items()}

# "1 John 3:16", "Song of Solomon 2:4", "Philippians 4:6-7", "Ps 23:1". The book part is
# capitalised words (optionally "of"), optionally led by 1/2/3. Unknown names still parse
# so that invented books ("Hezekiah 3:2") can be reported.
REF_RE = re.compile(
    r"(?<![\w])((?:[123]\s?)?[A-Z][a-z]+\.?(?:\s(?:of\s)?[A-Z][a-z]+)*)\s(\d{1,3}):(\d{1,3})(?:\s?[-\u2013\u2014]\s?(\d{1,3}))?"
)

# Capitalised words that are never book names but can sit before "3:16"-like numbers.
NOT_BOOKS = {"Chapter", "Verse", "Verses", "At", "Day", "Step", "Version", "Page"}


@dataclass(frozen=True)
class Reference:
    raw: str
    raw_book: str
    book: str | None  # VPL code, None if the book name is unknown
    chapter: int
    verse_start: int
    verse_end: int

    @property
    def label(self) -> str:
        name = CODE_TO_NAME.get(self.book, self.raw_book) if self.book else self.raw_book
        tail = f"{self.verse_start}" if self.verse_start == self.verse_end else f"{self.verse_start}-{self.verse_end}"
        return f"{name} {self.chapter}:{tail}"


def _book_code(raw_book: str) -> str | None:
    key = re.sub(r"\s+", " ", raw_book.replace(".", "")).strip().lower()
    key = re.sub(r"^([123])(\S)", r"\1 \2", key)
    return ALIASES.get(key)


def _split_book(raw: str) -> tuple[str, str | None]:
    """'Read Psalm' -> ('Psalm', 'PSA'); 'In Hezekiah' -> ('Hezekiah', None).

    The regex grabs every capitalised word before the numbers, so drop leading words until a
    known book name is left. If none is known, keep only the last word as the claimed book."""
    words = raw.split()
    for i in range(len(words)):
        cand = " ".join(words[i:])
        code = _book_code(cand)
        if code:
            return cand, code
    return words[-1], None


def _from_match(m: re.Match) -> Reference:
    raw_book, code = _split_book(m.group(1))
    ch, v1, v2 = int(m.group(2)), int(m.group(3)), m.group(4)
    raw = f"{raw_book} {m.group(0)[len(m.group(1)):].strip()}"
    return Reference(raw, raw_book, code, ch, v1, int(v2) if v2 else v1)


def parse_reference(text: str) -> Reference | None:
    m = REF_RE.fullmatch(text.strip())
    return _from_match(m) if m else None


def find_references(text: str) -> list[tuple[int, int, Reference]]:
    """All references in text as (start, end, Reference)."""
    out = []
    for m in REF_RE.finditer(text):
        ref = _from_match(m)
        if ref.book is None and ref.raw_book.split()[-1] in NOT_BOOKS:
            continue
        out.append((m.start(), m.end(), ref))
    return out


class Bible:
    def __init__(self, verses: dict[tuple[str, int, int], str]):
        self.verses = verses

    @classmethod
    def from_vpl(cls, path: str | Path) -> "Bible":
        verses = {}
        line_re = re.compile(r"^(\w{3}) (\d+):(\d+) (.*)$")
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            m = line_re.match(line)
            if m:
                verses[(m.group(1), int(m.group(2)), int(m.group(3)))] = m.group(4).strip()
        return cls(verses)

    def text(self, ref: Reference | None) -> str | None:
        """Joined text of the reference, or None if any verse in it does not exist."""
        if ref is None or ref.book is None or ref.verse_end < ref.verse_start:
            return None
        parts = []
        for v in range(ref.verse_start, ref.verse_end + 1):
            t = self.verses.get((ref.book, ref.chapter, v))
            if t is None:
                return None
            parts.append(t)
        return " ".join(parts)

    def text_of(self, label: str) -> str | None:
        return self.text(parse_reference(label))
