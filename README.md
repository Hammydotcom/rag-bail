# rag-bail

A retrieval system over Indian Supreme Court bail and anticipatory bail judgments (2010 to 2025).

Data: [Indian Supreme Court Judgments](https://registry.opendata.aws/indian-supreme-court-judgments/) on AWS Open Data, by Dattam Labs, licensed CC-BY-4.0.

## Layout

```
src/bailrag/ingest/   download, filter, clean, chunk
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


