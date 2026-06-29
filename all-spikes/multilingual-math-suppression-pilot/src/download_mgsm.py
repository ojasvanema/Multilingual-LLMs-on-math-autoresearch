"""Download MGSM TSV files from google-research/url-nlp.

The MGSM repository stores each language as a two-column TSV file:
question<TAB>answer. This script keeps the raw files and also writes a
normalized CSV for downstream scripts.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pandas as pd
import requests


BASE_URL = "https://raw.githubusercontent.com/google-research/url-nlp/main/mgsm/mgsm_{lang}.tsv"
DEFAULT_LANGUAGES = ["en", "sw", "bn", "de"]


def download_file(lang: str, out_dir: Path) -> Path:
    url = BASE_URL.format(lang=lang)
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    path = out_dir / f"mgsm_{lang}.tsv"
    path.write_text(response.text, encoding="utf-8")
    return path


def read_tsv(path: Path, lang: str) -> pd.DataFrame:
    rows = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        for idx, row in enumerate(reader):
            if len(row) < 2:
                continue
            rows.append(
                {
                    "problem_id": idx,
                    "language": lang,
                    "question": row[0],
                    "answer": row[1],
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/mgsm"))
    parser.add_argument("--languages", nargs="+", default=DEFAULT_LANGUAGES)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    frames = []
    for lang in args.languages:
        path = download_file(lang, args.out)
        frame = read_tsv(path, lang)
        frames.append(frame)
        print(f"{lang}: downloaded {len(frame)} rows -> {path}")

    merged = pd.concat(frames, ignore_index=True)
    normalized = args.out / "mgsm_long.csv"
    merged.to_csv(normalized, index=False)
    print(f"wrote {len(merged)} normalized rows -> {normalized}")


if __name__ == "__main__":
    main()

