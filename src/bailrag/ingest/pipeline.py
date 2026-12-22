"""Run the whole week 1 pipeline, start to finish, with one command.

Each step reads the previous step's output from data/ and writes its own,
so you can also run any step on its own. Downloads skip files you already
have, so running this again is cheap.

Run:  python -m bailrag.ingest.pipeline
"""

from bailrag.ingest import chunk, clean, confirm, download, filter, metadata

STEPS = [
    ("Download metadata tables", download.download_metadata),
    ("Find bail candidates in the headnotes", filter.main),
    ("Download candidate PDFs", download.download_pdfs),
    ("Confirm with full text", confirm.main),
    ("Clean the text", clean.main),
    ("Attach metadata", metadata.main),
    ("Chunk (fixed and paragraph-aware)", chunk.main),
]


def main() -> None:
    for number, (name, step) in enumerate(STEPS, start=1):
        print(f"\n=== Step {number}/{len(STEPS)}: {name} ===")
        step()
    print("\nDone.")


if __name__ == "__main__":
    main()
