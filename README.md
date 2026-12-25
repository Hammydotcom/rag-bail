# rag-bail

A retrieval system over Indian Supreme Court bail and anticipatory bail judgments (2010 to 2025).

Data: [Indian Supreme Court Judgments](https://registry.opendata.aws/indian-supreme-court-judgments/) on AWS Open Data, by Dattam Labs, licensed CC-BY-4.0.

## Layout

```
src/bailrag/ingest/   download, filter, clean, chunk
src/bailrag/retrieve/ embed chunks, store and search the vectors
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

## How bail cases are selected

1. **Headnote filter**: the word "bail", or s.167(2) CrPC ("default bail"), in the title or headnote. 350 candidates. A hand-check of 20 found about 75% were really about bail.
2. **Recall check** (`recall_check.py`): full text of 40 random rejected criminal cases. 1 real miss (default bail), which led to adding s.167(2). Rough estimate: about 70 bail cases still missed across all rejects.
3. **Full-text threshold**: keep cases where "bail" appears at least 3 times. Short bail orders can have as few as 5 mentions, so a higher cut-off would drop real cases. Result: 342 judgments.

Known limits: OCR typos in older PDFs are left as they are; BNSS (2024) bail sections are only caught through the word "bail".
