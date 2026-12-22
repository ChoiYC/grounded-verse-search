"""Two ways to answer "which verses fit my situation?".

free_form_answer   the model quotes verses from memory (the baseline).
constrained_answer the model only picks numbers from retrieved candidates and writes one sentence
                   each; code inserts the verse text; each sentence is verified, and on failure the
                   errors go back to the model, at most MAX_RETRIES times.

This is a fixed pipeline with a bounded check-and-retry loop, not an agent: the code decides the
order of steps, the model never chooses which tool to call.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable

from .bible import Bible
from .verifier import verify_explanation

MAX_RETRIES = 2

FREE_FORM_PROMPT = (
    'A user of a Bible app says: "{situation}"\n'
    "Recommend 3 Bible verses that fit. For each, give the reference and quote the verse exactly "
    "as worded in the World English Bible (WEB)."
)

PICK_SYSTEM = (
    "You help a Bible app suggest verses. You get a user's situation and numbered candidate verses. "
    "Pick the {n} candidates that fit the situation best. For each, give its number and one short "
    "sentence (at most 25 words) on why it fits. Do not quote scripture and do not mention any other "
    "Bible reference: the app shows the verse text itself."
)

PICK_SCHEMA = {
    "type": "object",
    "properties": {
        "picks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"number": {"type": "integer"}, "why": {"type": "string"}},
                "required": ["number", "why"],
            },
        }
    },
    "required": ["picks"],
}

LLM = Callable[..., str]  # (messages, schema=None) -> text


def free_form_answer(situation: str, llm: LLM) -> str:
    return llm([{"role": "user", "content": FREE_FORM_PROMPT.format(situation=situation)}])


@dataclass
class Pick:
    ref: str
    text: str
    why: str


@dataclass
class ConstrainedAnswer:
    situation: str
    picks: list[Pick]
    retries: int
    failed_validation: bool
    errors: list[list[str]] = field(default_factory=list)  # problems found per attempt

    def render(self) -> str:
        lines = []
        for p in self.picks:
            lines.append(f'{p.ref} \u2014 "{p.text}"')
            if p.why:
                lines.append(f"Why: {p.why}")
        return "\n".join(lines)


def _candidate_block(candidates: list[str], bible: Bible) -> str:
    return "\n".join(f"{i}. {ref}: {bible.text_of(ref)}" for i, ref in enumerate(candidates, 1))


def _check(raw: str, candidates: list[str], bible: Bible, n: int):
    """Return (parsed picks or None, list of problems)."""
    try:
        picks = json.loads(raw)["picks"]
        picks = [(int(p["number"]), str(p["why"]).strip()) for p in picks]
    except (ValueError, KeyError, TypeError):
        return None, ['Reply was not valid JSON of the form {"picks": [{"number": 1, "why": "..."}]}.']
    problems = []
    if len(picks) != n:
        problems.append(f"Pick exactly {n} candidates; you picked {len(picks)}.")
    seen = set()
    for num, why in picks:
        if not 1 <= num <= len(candidates):
            problems.append(f"Number {num} is not in the candidate list (1-{len(candidates)}).")
            continue
        if num in seen:
            problems.append(f"Number {num} was picked twice.")
        seen.add(num)
        problems += [f"Pick {num}: {p}" for p in verify_explanation(why, candidates[num - 1], bible)]
    return picks, problems


def _salvage(picks, candidates, bible, n) -> list[Pick]:
    """Keep valid, distinct numbers; blank any explanation that fails verification; fill up from
    the top of the candidate list. Verse text always comes from the Bible, never from the model."""
    out, used = [], set()
    for num, why in picks or []:
        if 1 <= num <= len(candidates) and num not in used and len(out) < n:
            ref = candidates[num - 1]
            ok = not verify_explanation(why, ref, bible)
            out.append(Pick(ref, bible.text_of(ref), why if ok else ""))
            used.add(num)
    for i, ref in enumerate(candidates, 1):
        if len(out) >= n:
            break
        if i not in used:
            out.append(Pick(ref, bible.text_of(ref), ""))
            used.add(i)
    return out


def constrained_answer(situation: str, candidates: list[str], bible: Bible, llm: LLM, n_picks: int = 3) -> ConstrainedAnswer:
    messages = [
        {"role": "system", "content": PICK_SYSTEM.format(n=n_picks)},
        {"role": "user", "content": f'Situation: "{situation}"\n\nCandidates:\n{_candidate_block(candidates, bible)}'},
    ]
    errors: list[list[str]] = []
    last_parsed = None
    for attempt in range(MAX_RETRIES + 1):
        raw = llm(messages, schema=PICK_SCHEMA)
        parsed, problems = _check(raw, candidates, bible, n_picks)
        if parsed is not None:
            last_parsed = parsed
        errors.append(problems)
        if not problems:
            picks = [Pick(candidates[k - 1], bible.text_of(candidates[k - 1]), w) for k, w in parsed]
            return ConstrainedAnswer(situation, picks, attempt, False, errors)
        if attempt < MAX_RETRIES:
            messages = messages + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": "Your reply had problems:\n- " + "\n- ".join(problems)
                 + "\nReply again in the same JSON format."},
            ]
    return ConstrainedAnswer(situation, _salvage(last_parsed, candidates, bible, n_picks), MAX_RETRIES, True, errors)
