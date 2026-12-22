"""Settings shared by every step of the pipeline.

Keeping paths and constants in one place means that when something moves,
we change it here and nowhere else.
"""

from pathlib import Path

# Project root = two folders up from this file (src/bailrag/config.py).
ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
METADATA_DIR = RAW_DIR / "metadata"
PDF_DIR = RAW_DIR / "pdfs"

# The public AWS bucket. It allows anonymous reads, so plain HTTPS works:
# no AWS account or boto3 needed.
BUCKET_URL = "https://indian-supreme-court-judgments.s3.ap-south-1.amazonaws.com"

FIRST_YEAR = 2010
LAST_YEAR = 2025
