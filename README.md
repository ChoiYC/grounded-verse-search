# Situation → Bible verses, without made-up quotes

A small, reproducible prototype that does two things:

1. **Finds verses for a situation.** "I have a job interview tomorrow and I'm scared" → the five most relevant verses.
2. **Keeps the model from misquoting Scripture by design.** The model never writes verse text. It picks numbered candidates and writes one sentence on why each fits. Code inserts the verse text from a public-domain Bible. A deterministic verifier checks every sentence, and if a check fails the errors go back to the model, at most twice.

Everything runs locally with [Ollama](https://ollama.com): `gemma4:e4b` for chat and EmbeddingGemma-300M for embeddings. No API keys, no network calls beyond `localhost`. It is not deployed anywhere.

The searchable verses and the answer key come from an open Bible topic dataset published on Zenodo under CC BY 4.0 (see [Data and attribution](#data-and-attribution)).

## Results (measured)

87 everyday situations that I wrote (3 for each of the dataset's 29 topics; no situation contains its topic word), 451 searchable verses, one full run of about 16 minutes on a Windows PC. Every model reply and embedding is stored in [data/cache/](data/cache/), so `python eval/run_eval.py` reproduces these exact numbers without calling a model. Full output: [results/results.md](results/results.md); every answer: [results/details.jsonl](results/details.jsonl).

### 1. Made-up quotes: free-form vs constrained

Free-form: the model is asked to recommend 3 verses and *quote them exactly as worded in the World English Bible (WEB)*. Constrained: the pipeline above, with the same model choosing from 8 retrieved candidates. Both are checked by the same verifier against the WEB text.

| | Free-form (model quotes from memory) | Constrained (model picks numbers, code inserts text) |
|---|---|---|
| Verse citations | 277 | 261 |
| Exact WEB text (or reference only, verse exists) | 44 | 261 |
| Close to the verse but not its text (another translation or a paraphrase) | 207 | 0 |
| Wording not found in the cited verse | 26 | 0 |
| Verse does not exist | 0 | 0 |
| **Citations blocked by the verifier** | **233 (84.1%)** | **0 (0.0%)** |
| Answers with at least one blocked citation | 85 of 87 (97.7%) | 0 of 87 |

What this shows, and what it does not:

- The small model **never cited a verse that does not exist**. Its failure was quoting other wording (in the replies I read, often a modern translation's) while saying it was WEB. For example, it quoted Jeremiah 29:11 as "plans to prosper you and not to harm you" when the WEB text reads "thoughts of peace, and not of evil". In an app that shows one specific translation, that is still a wrong quote.
- "Close" vs "not found" is a word-overlap heuristic. The verifier knows only the WEB text, so it cannot tell whether a non-matching quote is another real translation or invented wording. Both are blocked.
- In the constrained pipeline, 3 of 87 first replies had a problem. All three picked a candidate number that did not exist (13 or 14 of 8). No explanation contained a quote or another reference. Each problem was fixed by a single retry. None needed the fallback, which drops the bad explanation and keeps the verse.

### 2. Retrieval: situation → top 5 verses

A verse counts as relevant if it (or an overlapping range) is listed under the situation's topic in the dataset's `topic_verses`.

| Method | Hit@5 | Precision@5 | MRR@5 |
|---|---|---|---|
| Baseline: keyword (BM25) | 43.7% | 12.6% | 0.266 |
| Embeddings only (EmbeddingGemma) | **79.3%** | **40.7%** | **0.592** |
| Hybrid: BM25 + embeddings (reciprocal rank fusion) | 56.3% | 23.0% | 0.426 |
| Hybrid + rerank by gemma4:e4b | 69.0% | 32.6% | 0.559 |

I planned "hybrid + rerank" as the improved method, and **it was not the best**. People describe situations in everyday words ("my chest gets tight when I check my email") that rarely appear in Scripture, so keyword search is weak here. Equal-weight fusion gives that weak ranking the same vote as the embedding ranking and pulls it down. I kept the fusion settings I chose before running (RRF k=60, no tuning), because tuning on these same 87 situations would overstate the result. The next step would be to weight or drop BM25 and measure that on a separate set of situations. The constrained pipeline above draws its candidates from the hybrid ranking, so a better retriever would also improve the picks. Currently 79 of 261 picks (30.3%) are on the situation's own topic list.

## How it works

```
situation ──► retrieve candidates ──► model picks numbers + 1 sentence each ──► code inserts verse text
                (BM25 / embeddings)        (JSON schema-constrained)                (World English Bible)
                                                     ▲                                       │
                                                     └── errors (max 2 retries) ◄── verifier checks each sentence
```

**Pipeline, not agent.** The code fixes the order of the steps and the model fills in one step, inside a bounded check-and-retry loop. The model never decides which tool to call. When an assistant such as ChatGPT or Claude calls this search as a tool, the roles flip: the assistant is the agent, and what an app team builds is the tool it calls (an MCP server). `versesearch/mcp_server.py` sketches that tool.

| File | What it does |
|---|---|
| [versesearch/verifier.py](versesearch/verifier.py) | Deterministic citation check: parses references and quotes, compares the text letter by letter (case, punctuation and quote styles normalised), and labels each citation exact / no_quote / near / mismatch / unknown_reference. |
| [versesearch/pipeline.py](versesearch/pipeline.py) | Free-form baseline prompt; constrained pick-numbers pipeline with verification, at most 2 retries, and a safe fallback. |
| [versesearch/retrieval.py](versesearch/retrieval.py) | Corpus building, BM25, EmbeddingGemma search, RRF hybrid, rerank with the chat model, scoring. |
| [versesearch/mcp_server.py](versesearch/mcp_server.py) | Local MCP server (stdio, JSON-RPC 2.0, no SDK) exposing one tool, `search_verses(situation, k)`, that returns verse text from the Bible file, not from a model. |
| [eval/run_eval.py](eval/run_eval.py), [eval/situations.jsonl](eval/situations.jsonl) | The evaluation and its 87 situations. |
| [tests/](tests/) | 46 tests. The verifier and pipeline tests were written before the code they test, and two regressions found in the first full run are pinned as `test_D1_*` and `test_D2_*`. No model is needed to run them. |

## Run it

Requires Python 3.9+ and Ollama.

```sh
pip install -r requirements.txt
sh scripts/fetch_data.sh                     # topic dataset (169 kB) + WEB text (4.3 MB)
ollama pull gemma4:e4b
# Embeddings: the numbers above used a Q8_0 GGUF of EmbeddingGemma-300M, registered with
#   ollama create embeddinggemma-local -f models/Modelfile.embeddinggemma
# Or use Ollama's own build (results may shift slightly):
#   ollama pull embeddinggemma && export VERSE_EMBED_MODEL=embeddinggemma

python -m pytest                             # 46 tests, no model needed
python eval/run_eval.py                      # rebuild results/results.md from the stored replies
python eval/run_eval.py --no-cache           # ask the models again (about 16 min)
python eval/run_eval.py --limit 5            # quick check
python -m versesearch.mcp_server               # local MCP server on stdio
```

## Limitations

- **Small, single-author test set.** 87 situations written by one person, all used for testing; no held-out tuning set. Scores come from one deterministic run (temperature 0, seed 7).
- **Same source for the search space and the answer key.** The searchable verses are exactly the 451 references in the dataset, not the whole Bible, which makes retrieval easier than in production. To limit leakage, the index holds only verse text plus the `verse_meanings` notes; topic names, topic answers and `topic_verses` are used only for scoring.
- **Strict topic labels.** Each situation is scored against one topic. Topics overlap (Fear / Anxiety / Courage, Comfort / Grief), so a fitting verse from a neighbouring topic counts as a miss.
- **A small local model is not a commercial model.** gemma4:e4b's rate of wrong quotes says little about the rate of a large hosted model. The point is the structure: when the model only picks numbers, it has no way to put wrong text in the answer, whatever its size.
- **One translation.** The verifier checks against WEB only. A production check would use the translation the app actually shows.
- **On-device cost.** The embedding model is about 330 MB as Q8_0, large for a mobile app. Whether situation embeddings would run on a server, from precomputed tables, or in an on-device model is a product decision this prototype does not make.
- The dataset's own notes say its content was drafted with AI assistance and edited by its publisher, and has not been reviewed by a theologian.

## Next steps

- **Retrieval:** weight or drop BM25 in the fusion and feed the constrained pipeline from the best retriever, measured on a separate set of situations.
- **Scoring:** let a situation count verses from closely related topics, or have people label relevance directly.
- **Verifier:** check against the translation an app actually displays, and against more than one translation to tell "other translation" from "invented wording".
- **Tool use:** have the MCP tool return verse text and instruct the calling assistant to quote only that text, then measure quote accuracy through the tool the same way.

## Data and attribution

- **Holy Algorithm Bible Topic Index and Verse Notes**, version 1.0. Holy Algorithm, 2026. Zenodo. https://doi.org/10.5281/zenodo.25138091. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Used unmodified: `topic_verses` as the answer key, `verse_meanings` notes in the search index, and all references as the searchable set.
- **World English Bible** (eBible.org, `engwebp`). Public domain. https://ebible.org/Scriptures/engwebp_vpl.zip
- **EmbeddingGemma** is provided under and subject to the Gemma Terms of Use: https://ai.google.dev/gemma/terms. **Gemma 4** is used through Ollama under its own terms.

This is an independent prototype, not affiliated with or endorsed by Holy Algorithm.

## License

The code is released under the [MIT License](LICENSE). The data keeps its own terms: the topic dataset is CC BY 4.0, the World English Bible is public domain, and EmbeddingGemma is subject to the Gemma Terms of Use (see above). The stored model replies in `data/cache/` quote the public-domain World English Bible.
