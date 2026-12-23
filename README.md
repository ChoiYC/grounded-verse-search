# Find a Bible verse for a situation, without misquoting it

Type what is going on in your life, such as "I have a job interview tomorrow and I'm scared", and this prototype finds verses that fit.

Language models often get the wording of a verse wrong when they quote from memory. So here the model never writes verse text. It only picks, and code does the quoting.

## How it works

```
"I have a job interview tomorrow and I'm scared"
        │
        ▼
1. Search          finds 8 verses that may fit
        │
        ▼
2. Model picks     chooses 3 by number, writes one sentence on why each fits  ◄──┐
        │                                                                        │
        ▼                                                                        │ try again
3. Code checks     looks for wrong quotes or references in those sentences  ─────┘ (at most twice)
        │
        ▼
4. Code inserts    adds the exact verse text from the World English Bible (WEB)
```

It runs on your own computer with small, free models. It is a prototype and is not deployed anywhere.

## What I found

I wrote 87 everyday situations and tested two questions.

**Does this stop wrong quotes?** Yes, in this test.

| | Quotes that did not match the Bible text |
|---|---|
| The model quotes from memory | 233 of 277 (84%) |
| The model picks, code inserts the text | **0 of 261** |

The model never cited a verse that does not exist. Its mistake was the wording: it often quoted something close to another translation while calling it the WEB.

**Which search finds fitting verses?** Searching by meaning worked best.

| Search method | Situations with a fitting verse in the top 5 |
|---|---|
| Matching words (BM25) | 44% |
| Matching meaning (embeddings) | **79%** |
| Both combined | 56% |
| Both combined, then reordered by the model | 69% |

I expected the last one to win, and it did not. People say "my chest gets tight when I check my email", and those words rarely appear in Scripture, so word matching pulled the combined results down. Step 2 still picks from the combined search results, so switching it to meaning-only search is the next thing to try.

**Keep in mind:** I wrote all 87 situations myself, the search covers 451 verses rather than the whole Bible, and the model is a small one. The 84% says little about large commercial models. The zero comes from the design, because the model has no way to put its own wording in as verse text.

Full tables, design notes and limitations are in [docs/details.md](docs/details.md). Every model answer is in [results/details.jsonl](results/details.jsonl).

## Where to look in the code

- [versesearch/pipeline.py](versesearch/pipeline.py): the four steps above
- [versesearch/verifier.py](versesearch/verifier.py): the quote checker
- [versesearch/retrieval.py](versesearch/retrieval.py): the search methods
- [versesearch/mcp_server.py](versesearch/mcp_server.py): lets an AI assistant call the search as a tool (runs locally)
- [eval/run_eval.py](eval/run_eval.py): the test behind the numbers

## Run it

You need Python 3.9+ and [Ollama](https://ollama.com). No API keys. The stored model replies are included, so you can rebuild the numbers without running a model.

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

## Data and attribution

- **Holy Algorithm Bible Topic Index and Verse Notes**, version 1.0. Holy Algorithm, 2026. Zenodo. https://doi.org/10.5281/zenodo.25138091. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Used unmodified: `topic_verses` as the answer key, `verse_meanings` notes in the search index, and all references as the searchable set.
- **World English Bible** (eBible.org, `engwebp`). Public domain. https://ebible.org/Scriptures/engwebp_vpl.zip
- **EmbeddingGemma** is provided under and subject to the Gemma Terms of Use: https://ai.google.dev/gemma/terms. **Gemma 4** is used through Ollama under its own terms.

This is an independent prototype, not affiliated with or endorsed by Holy Algorithm.

## License

The code is released under the [MIT License](LICENSE). The data keeps its own terms: the topic dataset is CC BY 4.0, the World English Bible is public domain, and EmbeddingGemma is subject to the Gemma Terms of Use (see above). The stored model replies in `data/cache/` quote the public-domain World English Bible.
