"""Summarize JSONL output from run_model_pilot.py."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--fig-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    patch_rows = []
    with args.input.open("r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            rows.append(
                {
                    "problem_id": item["problem_id"],
                    "language": item["language"],
                    "answer": item["answer"],
                    "english_prompt_tokens": item["english_prompt_tokens"],
                    "target_prompt_tokens": item["target_prompt_tokens"],
                    "english_first_answer_logprob": item["english_first_answer_logprob"],
                    "target_first_answer_logprob": item["target_first_answer_logprob"],
                    "max_cosine_divergence_layer": min(
                        range(len(item["cosine_by_layer"])), key=lambda i: item["cosine_by_layer"][i]
                    ),
                    "min_cosine": min(item["cosine_by_layer"]),
                }
            )
            base = item["target_first_answer_logprob"]
            for patch in item["patch_results"]:
                patch_rows.append(
                    {
                        "problem_id": item["problem_id"],
                        "language": item["language"],
                        "layer": patch["layer"],
                        "same_problem_gain": patch["same_problem_logprob"] - base,
                        "wrong_problem_gain": patch["wrong_problem_logprob"] - base,
                        "random_same_norm_gain": patch["random_same_norm_logprob"] - base,
                    }
                )

    summary = pd.DataFrame(rows)
    patches = pd.DataFrame(patch_rows)
    summary.to_csv(args.out_dir / "model_pilot_summary.csv", index=False)
    patches.to_csv(args.out_dir / "model_pilot_patch_gains.csv", index=False)

    if summary.empty:
        note = (
            "No successful model rows were found in the JSONL. If this came from Kaggle, "
            "check the Kaggle errors.csv file. A common cause is a Tesla P100 sm_60 GPU "
            "paired with a PyTorch cu128 wheel that supports only sm_70+."
        )
        (args.out_dir / "NO_SUCCESSFUL_MODEL_ROWS.txt").write_text(note, encoding="utf-8")
        print(note)
        return

    if not patches.empty:
        long = patches.melt(
            id_vars=["problem_id", "language", "layer"],
            value_vars=["same_problem_gain", "wrong_problem_gain", "random_same_norm_gain"],
            var_name="condition",
            value_name="logprob_gain",
        )
        agg = long.groupby(["language", "layer", "condition"], as_index=False)["logprob_gain"].mean()
        sns.set_theme(style="whitegrid")
        plt.figure(figsize=(8, 4.5))
        sns.lineplot(data=agg, x="layer", y="logprob_gain", hue="condition", style="language", markers=False)
        plt.axhline(0, color="black", linewidth=0.8)
        plt.xlabel("Patched layer")
        plt.ylabel("Mean first-answer-token log-probability gain")
        plt.tight_layout()
        plt.savefig(args.fig_dir / "patch_gain_by_layer.png", dpi=200)
        plt.close()

    print(summary.groupby("language").agg(rows=("problem_id", "count"), mean_min_cosine=("min_cosine", "mean")))
    if not patches.empty:
        print(patches.groupby("language").agg(mean_same_gain=("same_problem_gain", "mean")))


if __name__ == "__main__":
    main()
