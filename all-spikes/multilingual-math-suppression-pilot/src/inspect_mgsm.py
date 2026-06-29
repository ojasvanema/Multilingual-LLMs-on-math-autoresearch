"""Inspect MGSM language coverage and create local figures."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


DEFAULT_LANGUAGES = ["en", "sw", "bn", "de"]


def rough_word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def digit_count(text: str) -> int:
    return len(re.findall(r"\d+", text))


def load_long(data_dir: Path, languages: list[str]) -> pd.DataFrame:
    csv_path = data_dir / "mgsm_long.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        frames = []
        for lang in languages:
            path = data_dir / f"mgsm_{lang}.tsv"
            frame = pd.read_csv(path, sep="\t", names=["question", "answer"], header=None)
            frame["problem_id"] = range(len(frame))
            frame["language"] = lang
            frames.append(frame[["problem_id", "language", "question", "answer"]])
        df = pd.concat(frames, ignore_index=True)
    return df[df["language"].isin(languages)].copy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/mgsm"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--fig-dir", type=Path, default=Path("figures"))
    parser.add_argument("--languages", nargs="+", default=DEFAULT_LANGUAGES)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    df = load_long(args.data_dir, args.languages)
    df["char_len"] = df["question"].astype(str).str.len()
    df["rough_words"] = df["question"].astype(str).map(rough_word_count)
    df["digit_spans"] = df["question"].astype(str).map(digit_count)
    df["answer_str"] = df["answer"].astype(str)

    summary = (
        df.groupby("language")
        .agg(
            rows=("problem_id", "count"),
            mean_chars=("char_len", "mean"),
            median_chars=("char_len", "median"),
            mean_rough_words=("rough_words", "mean"),
            median_rough_words=("rough_words", "median"),
            mean_digit_spans=("digit_spans", "mean"),
            unique_answers=("answer_str", "nunique"),
        )
        .reset_index()
    )
    summary.to_csv(args.out_dir / "mgsm_language_summary.csv", index=False)

    pivot = df.pivot_table(index="problem_id", columns="language", values="answer_str", aggfunc="first")
    answer_mismatch = []
    if "en" in pivot.columns:
        for lang in args.languages:
            if lang == "en" or lang not in pivot.columns:
                continue
            mismatch = (pivot[lang].astype(str) != pivot["en"].astype(str)).sum()
            answer_mismatch.append({"language": lang, "mismatched_answers_vs_en": int(mismatch)})
    pd.DataFrame(answer_mismatch).to_csv(args.out_dir / "answer_mismatch_vs_en.csv", index=False)

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(7, 4))
    sns.boxplot(data=df, x="language", y="char_len", color="#8fb9a8")
    sns.stripplot(data=df, x="language", y="char_len", color="#2b2b2b", alpha=0.25, size=2)
    plt.xlabel("Language")
    plt.ylabel("Question length in characters")
    plt.tight_layout()
    plt.savefig(args.fig_dir / "question_length_by_language.png", dpi=200)
    plt.close()

    plt.figure(figsize=(7, 4))
    sns.boxplot(data=df, x="language", y="rough_words", color="#f2c078")
    sns.stripplot(data=df, x="language", y="rough_words", color="#2b2b2b", alpha=0.25, size=2)
    plt.xlabel("Language")
    plt.ylabel("Whitespace-delimited tokens")
    plt.tight_layout()
    plt.savefig(args.fig_dir / "rough_words_by_language.png", dpi=200)
    plt.close()

    sample = df.sort_values(["problem_id", "language"]).head(20)
    sample.to_csv(args.out_dir / "sample_rows.csv", index=False)

    print(summary.to_string(index=False))
    if answer_mismatch:
        print(pd.DataFrame(answer_mismatch).to_string(index=False))
    print(f"wrote figures to {args.fig_dir}")


if __name__ == "__main__":
    main()

