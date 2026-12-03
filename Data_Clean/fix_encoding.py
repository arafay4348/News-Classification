"""
fix_encoding.py - Repair broken characters that the cleaning step (ftfy) could not fix.

Some sources (mostly ScienceDaily and BBC) arrived with "lost-byte" mojibake: the
curly apostrophe ’ (3 bytes in UTF-8) lost 2 of its bytes, so only "â" is left
("NASAâs" instead of "NASA's"). ftfy cannot repair this because the information is
gone, so the right character is chosen from the context around "â".

Real words that contain "â" (Château, Lâm, Ucrânia, théâtre ...) are protected.

Run (from the News-Classification folder):
    python Data_Clean/fix_encoding.py                 # fix the default files
    python Data_Clean/fix_encoding.py --dry-run       # only show what would change
"""

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime, timezone

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_FILES = {
    "Processed_Data/processed_data.csv": ["title", "summary", "embedding_text"],
    "Cluster_Data/cluster_data.csv": ["title", "summary"],
}

# names whose letters were lost; fixed one by one
NAME_FIXES = {
    "Ãbrego": "Ábrego", "GarcÃa": "García", "Ãlvaro": "Álvaro", "Ãscar": "Óscar",
    "Ãine": "Áine", "Changâe": "Chang'e", "â¬": "€",
}

# real words with â that must stay as they are (lower case stems)
PROTECTED = re.compile(
    r"(ch[âa]teau|gr[âa]ce|l[âa]m\b|c[âa]nhamo|ch[âa]taign|d[ée]g[âa]ts|j[âa]ms\b|"
    r"ucr[âa]nia|rel[âa]che|th[ée][âa]tre|c[âa]mara|tutanc[âa]mon|dist[âa]ncia|"
    r"zel[âa]ndia|\bâge\b)", re.IGNORECASE)

CONTRACTION = re.compile(r"(?<=[A-Za-z0-9])â(?=(s|t|ll|re|ve|d)(?![A-Za-z]))")
I_AM = re.compile(r"\bIâm(?![A-Za-z])")
FRENCH_ELISION = re.compile(r"\b([dlDL])â(?=[A-ZÀ-Ýa-z])")
NUMBER_RANGE = re.compile(r"(?<=\d)â(?=\d)")
SPACED_DASH = re.compile(r"(?<=\s)â(?=\s)")
OPEN_QUOTE = re.compile(r"(^|(?<=[\s(\[]))â(?=[\w'])")
CLOSE_QUOTE = re.compile(r"(?<=[\w.,!?%)])â(?=[\s.,:;!?)\]\"]|$)")
WORD_DASH = re.compile(r"(?<=[\w)\"])â(?=[\w(])")
SOFT_HYPHEN = re.compile(r"(?<=[a-z])Â(?=[a-z])")


def fix_word_safe(text, pattern, repl):
    """Apply a regex everywhere except inside protected real words."""
    out, last = [], 0
    for m in PROTECTED.finditer(text):
        out.append(pattern.sub(repl, text[last:m.start()]))
        out.append(m.group(0))
        last = m.end()
    out.append(pattern.sub(repl, text[last:]))
    return "".join(out)


def fix_text(text):
    if not text or ("â" not in text and "Ã" not in text and "Â" not in text):
        return text
    for bad, good in NAME_FIXES.items():
        text = text.replace(bad, good)
    text = SOFT_HYPHEN.sub("", text)
    for pattern, repl in [(I_AM, "I'm"), (CONTRACTION, "'"), (FRENCH_ELISION, r"\1'"),
                          (NUMBER_RANGE, "–"), (SPACED_DASH, "-"), (OPEN_QUOTE, "'"),
                          (CLOSE_QUOTE, "'"), (WORD_DASH, " - ")]:
        text = fix_word_safe(text, pattern, repl)
    return text


def fix_file(path, columns, dry_run, examples):
    csv.field_size_limit(10 ** 9)
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)
    changed = Counter()
    for row in rows:
        for col in columns:
            if col not in row:
                continue
            new = fix_text(row[col])
            if new != row[col]:
                changed[col] += 1
                if len(examples) < 12 and col == "title":
                    examples.append((row[col][:90], new[:90]))
                row[col] = new
    if not dry_run and sum(changed.values()):
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp, path)
    return len(rows), dict(changed)


def leftovers(path, columns):
    """Count rows that still contain a suspicious character (for the report)."""
    csv.field_size_limit(10 ** 9)
    left = Counter()
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            for col in columns:
                t = PROTECTED.sub("", row.get(col, "") or "")
                if "â" in t or "Ã" in t:
                    left[col] += 1
    return dict(left)


def main():
    parser = argparse.ArgumentParser(description="Repair lost-byte mojibake in text columns")
    parser.add_argument("--dry-run", action="store_true", help="show changes, write nothing")
    args = parser.parse_args()

    report, examples = {}, []
    for rel, cols in DEFAULT_FILES.items():
        path = os.path.join(PROJECT_DIR, rel)
        if not os.path.exists(path):
            print(f"skip (not found): {rel}")
            continue
        n, changed = fix_file(path, cols, args.dry_run, examples)
        left = {} if args.dry_run else leftovers(path, cols)
        report[rel] = {"rows": n, "changed": changed, "still_suspicious": left}
        print(f"{rel}: {n:,} rows | fixed {changed} | still suspicious {left}")
    print("\nExamples:")
    for old, new in examples:
        print(f"  {old}\n  -> {new}")

    if not args.dry_run:
        summary_path = os.path.join(PROJECT_DIR, "Clean_Data", "summary.json")
        if os.path.exists(summary_path):
            with open(summary_path, "r", encoding="utf-8") as f:
                summary = json.load(f)
            summary["encoding_fix"] = {
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "why": "Lost-byte mojibake (e.g. NASAâs) that ftfy could not repair; the "
                       "right character was chosen from context (apostrophe, quote, dash, "
                       "euro sign, soft hyphen, a few names). Real words with â are protected.",
                "files": report,
            }
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
