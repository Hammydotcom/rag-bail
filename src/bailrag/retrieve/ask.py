"""Search all the judgments from the command line.

Run:  python -m bailrag.retrieve.ask "your question"
"""

import sys
import textwrap

from bailrag.retrieve.hybrid import Searcher


def main() -> None:
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        raise SystemExit('Use: python -m bailrag.retrieve.ask "your question"')
    for rank, hit in enumerate(Searcher().search(question, k=3), start=1):
        print(f"\n{rank}. {hit['case_name']}, {hit['citation']}, paras {hit['para_start']}-{hit['para_end']}")
        print(textwrap.fill(hit["text"], width=100, initial_indent="   ", subsequent_indent="   "))


if __name__ == "__main__":
    main()
