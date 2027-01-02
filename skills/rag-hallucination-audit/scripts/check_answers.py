#!/usr/bin/env python3
"""Check answers a chatbot already gave against its knowledge base.

Input is JSONL, one {"question": ..., "answer": ...} object per line.
Exit codes: 0 nothing flagged, 3 something flagged, 1 bad input.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

INSTALL = 'run: python -m pip install --upgrade "ancora-rag>=0.1.4"'

try:
    from ancora import Ancora, ScriptedProvider, __version__
except ImportError:
    sys.exit(f"error: ancora is not installed; {INSTALL}")
# They let through wrong figures that this must flag
if __version__ in ("0.1.0", "0.1.1", "0.1.2", "0.1.3"):
    sys.exit(f"error: ancora-rag {__version__} is too old for this check; {INSTALL}")


def load_rows(path: str) -> list[tuple[str, str]]:
    rows = []
    # utf-8-sig: spreadsheet and Windows exports often start with a BOM.
    # Split on "\n" only: str.splitlines() also breaks on U+2028 inside answers.
    for number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").split("\n"), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{number}: invalid JSON: {exc}") from exc
        values = [row.get(key) for key in ("question", "answer")] if isinstance(row, dict) else []
        if len(values) != 2 or not all(isinstance(v, str) and v.strip() for v in values):
            raise ValueError(f"{path}:{number}: needs non-empty 'question' and 'answer' strings")
        rows.append((values[0], values[1]))
    if not rows:
        raise ValueError(f"no answers found in {path}")
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("answers", help="JSONL file with question and answer on each line")
    parser.add_argument("--kb", required=True, help="directory of knowledge base text files")
    parser.add_argument("--out", help="write the full audit record of each answer here (JSONL)")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):  # redirected on Windows, it may not take an emoji
        sys.stdout.reconfigure(errors="replace")

    counts = {"pass": 0, "flag": 0, "unchecked": 0}
    records = []
    try:
        rows = load_rows(args.answers)
        engine = Ancora.from_directory(args.kb)
        for question, answer in rows:
            result = engine.ask(question, provider=ScriptedProvider([answer]))
            if not result.is_answerable:
                status = "flag"
            elif result.claim_checks:
                status = "pass"
            else:
                status = "unchecked"  # delivered only because it claims nothing
            counts[status] += 1
            records.append({"status": status, **result.to_dict()})

            print(f"[{status}] {question}")
            if status == "flag":
                print(f"    verdict: {result.verdict.value}")
                print(f"    answer: {answer}")
                for check in result.claim_checks:
                    if not check.supported:
                        print(f"    - {check.claim}\n      {check.reason}")
        if args.out:
            Path(args.out).write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
                encoding="utf-8",
            )
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(
        f"\n{len(rows)} answers | {counts['pass']} pass | "
        f"{counts['flag']} flagged | {counts['unchecked']} unchecked"
    )
    return 3 if counts["flag"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
