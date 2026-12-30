# rag-bail

A retrieval system over Indian Supreme Court bail and anticipatory bail judgments (2010 to 2025).

Data: [Indian Supreme Court Judgments](https://registry.opendata.aws/indian-supreme-court-judgments/) on AWS Open Data, by Dattam Labs, licensed CC-BY-4.0.

## Layout

```
src/bailrag/ingest/   download, filter, clean, chunk
src/bailrag/retrieve/ embed chunks, store and search the vectors, compare chunkers
eval/                 test questions with known answers
data/raw/             downloaded PDFs (not committed)
data/processed/       cleaned text, metadata, chunks (not committed)
tests/                pytest tests
```

## Setup (Windows, PowerShell)

Needs Python 3.11 or newer (`python --version`).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Run the tests

```powershell
python -m pytest -q
```



## Run the pipeline

```powershell
python -m bailrag.ingest.pipeline
```

This runs every step in order. Each step can also be run on its own:

| Step | Command | Writes |
|---|---|---|
| Download metadata (about 14 MB) | `python -m bailrag.ingest.download metadata` | `data/raw/metadata/` |
| Find bail candidates in headnotes | `python -m bailrag.ingest.filter` | `data/processed/candidates.csv` |
| Download their PDFs (about 180 MB) | `python -m bailrag.ingest.download pdfs` | `data/raw/pdfs/` |
| Keep cases with 3+ "bail" mentions | `python -m bailrag.ingest.confirm` | `data/processed/bail_cases.csv` |
| Clean the text | `python -m bailrag.ingest.clean` | `data/processed/judgments.jsonl` |
| Attach metadata | `python -m bailrag.ingest.metadata` | `data/processed/documents.jsonl` |
| Chunk two ways | `python -m bailrag.ingest.chunk` | `data/processed/chunks_fixed.jsonl`, `chunks_para.jsonl` |

## Try retrieval on 100 chunks

```powershell
python -m bailrag.retrieve.trial
```

Embeds 100 chunks with `BAAI/bge-small-en-v1.5` on the CPU, prints the speed, saves the vectors in `data/processed/chroma/` and runs one question. Add your own question in quotes at the end of the command.

## Embed everything

```powershell
python -m bailrag.retrieve.index
```

Embeds both chunk sets (about 25 minutes on a laptop CPU) into two Chroma collections, `fixed` and `para`. Safe to stop with Ctrl+C and run again: it continues where it stopped.

## Compare the two chunkers

```powershell
python -m bailrag.retrieve.evaluate
```

Runs the questions in `eval/questions.json` against both collections and prints hit@k and MRR. A result counts as correct only if it contains a listed quote, so correct answers found in other judgments are missed and the scores are too low. The questions were drafted by an AI assistant and have not been checked by a lawyer.

## Ask a question

```powershell
python -m bailrag.retrieve.ask "Can a court cancel bail that was already granted?"
```

Searches all judgments (chunker A) with hybrid search: vector search (bge-small) and keyword search (BM25), joined with reciprocal rank fusion. `python -m bailrag.retrieve.compare_search` compares the three on the test questions:

| Automatic marking, 30 questions | hit@5 | hit@10 | MRR |
|---|---|---|---|
| Vector | 33% | 47% | 0.24 |
| Keyword | 30% | 50% | 0.20 |
| Hybrid | 47% | 57% | 0.34 |

## Mark results by hand

```powershell
python -m bailrag.retrieve.marking make
python -m bailrag.retrieve.marking score eval/marks.json
```

`make` writes `eval/marking.html`: the top 3 results of both chunkers, mixed up, without saying which chunker found them. Mark them in a browser, save `marks.json` into `eval/`, then run `score`. Questions that are not fully marked are left out of the scores.

**Result so far** (one person marked all 30 questions, no lawyer review yet): the top result was correct on 47% of questions for A (fixed) and 30% for B (paragraph). A gave more correct results on 8 questions, B on 5, same on 17. This is too close to prove A is better, so A is a provisional choice.

## How bail cases are selected

1. **Headnote filter**: the word "bail", or s.167(2) CrPC ("default bail"), in the title or headnote. 350 candidates. A hand-check of 20 found about 75% were really about bail.
2. **Recall check** (`recall_check.py`): full text of 40 random rejected criminal cases. 1 real miss (default bail), which led to adding s.167(2). Rough estimate: about 70 bail cases still missed across all rejects.
3. **Full-text threshold**: keep cases where "bail" appears at least 3 times. Short bail orders can have as few as 5 mentions, so a higher cut-off would drop real cases. Result: 342 judgments.

Known limits: OCR typos in older PDFs are left as they are; BNSS (2024) bail sections are only caught through the word "bail".
