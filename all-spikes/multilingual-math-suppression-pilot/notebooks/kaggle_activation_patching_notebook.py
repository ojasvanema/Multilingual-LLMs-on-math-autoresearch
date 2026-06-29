# %% [markdown]
# # MGSM multilingual activation patching pilot
#
# Paste this file into a Kaggle notebook, or upload it as a script and run it.
# It is intentionally self-contained: it installs nothing unless needed,
# downloads MGSM, runs a small GPU activation-patching sweep, writes plots, and
# zips the output for download.
#
# Recommended Kaggle settings:
# - Accelerator: GPU
# - Internet: On
# - First run: keep `N_PROBLEMS = 12` and `PATCH_LAYERS = "middle"` as a smoke test.
# - Larger run: increase to `N_PROBLEMS = 40` and `PATCH_LAYERS = "all"`.
#
# Output files go to `/kaggle/working/mgsm_patch_outputs/`.
#
# If Kaggle assigns a Tesla P100 and the notebook shows
# `torch: ...+cu128` plus `no kernel image is available for execution on the device`,
# run this in a separate FIRST cell, restart the notebook, then run this notebook again:
#
# !pip install -q --force-reinstall torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu126
#
# The P100 has CUDA capability 6.0. The cu128 PyTorch wheel currently shipped in
# your Kaggle run supported only sm_70 and newer, so it cannot execute kernels on
# that GPU. A T4 GPU does not need this workaround.

# %%
import os
import sys
import subprocess
from pathlib import Path


def ensure_package(import_name: str, pip_name: str | None = None) -> None:
    try:
        __import__(import_name)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name or import_name])


for import_name, pip_name in [
    ("pandas", "pandas"),
    ("requests", "requests"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("tqdm", "tqdm"),
    ("torch", "torch"),
    ("transformers", "transformers"),
    ("accelerate", "accelerate"),
]:
    ensure_package(import_name, pip_name)

# %%
import csv
import json
import math
import random
import shutil
from contextlib import contextmanager
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import requests
import seaborn as sns
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# %%
# -----------------------------
# Config
# -----------------------------

# Ungated and small enough for a first Kaggle run. After smoke tests, try
# "Qwen/Qwen2.5-Math-1.5B-Instruct", "google/gemma-2-2b-it" if you have access,
# or a 7B/8B model only with enough GPU memory.
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

LANGUAGES = ["sw", "bn", "de"]
N_PROBLEMS = 12

# "middle" is a cheap smoke test. Use "all" for the actual pilot.
PATCH_LAYERS = "middle"

DTYPE = "float16"  # T4/P100-safe. Use "bfloat16" on newer GPUs if supported.
SEED = 17

BASE_DIR = Path("/kaggle/working/mgsm_patch_outputs")
DATA_DIR = BASE_DIR / "data" / "mgsm"
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = BASE_DIR / "figures"
JSONL_OUT = RESULTS_DIR / "model_pilot.jsonl"

for path in [DATA_DIR, RESULTS_DIR, FIGURES_DIR]:
    path.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
torch.manual_seed(SEED)

print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
    capability = torch.cuda.get_device_capability(0)
    print("cuda capability:", capability)
    print("torch cuda build:", torch.version.cuda)
    if capability[0] < 7 and torch.version.cuda == "12.8":
        raise RuntimeError(
            "This Kaggle session has a pre-Volta GPU, probably Tesla P100 sm_60, "
            "but PyTorch was installed as a CUDA 12.8 wheel that supports only sm_70+. "
            "Fix: run this as the FIRST Kaggle cell, then restart the runtime and rerun:\n\n"
            "!pip install -q --force-reinstall torch==2.10.0 torchvision==0.25.0 "
            "torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu126\n\n"
            "Alternative: switch Kaggle accelerator until you get a T4 or newer GPU."
        )

# %%
# -----------------------------
# Dataset download and audit
# -----------------------------

BASE_URL = "https://raw.githubusercontent.com/google-research/url-nlp/main/mgsm/mgsm_{lang}.tsv"
ALL_LANGUAGES = ["en", *LANGUAGES]


def download_mgsm(lang: str) -> Path:
    out = DATA_DIR / f"mgsm_{lang}.tsv"
    if out.exists():
        return out
    response = requests.get(BASE_URL.format(lang=lang), timeout=30)
    response.raise_for_status()
    out.write_text(response.text, encoding="utf-8")
    return out


def read_mgsm(path: Path, lang: str) -> pd.DataFrame:
    rows = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        for idx, row in enumerate(reader):
            if len(row) >= 2:
                rows.append({"problem_id": idx, "language": lang, "question": row[0], "answer": row[1]})
    return pd.DataFrame(rows)


frames = []
for lang in ALL_LANGUAGES:
    path = download_mgsm(lang)
    frame = read_mgsm(path, lang)
    frames.append(frame)
    print(lang, len(frame), path)

df = pd.concat(frames, ignore_index=True)
df.to_csv(DATA_DIR / "mgsm_long.csv", index=False)

df["char_len"] = df["question"].astype(str).str.len()
summary = (
    df.groupby("language")
    .agg(rows=("problem_id", "count"), mean_chars=("char_len", "mean"), median_chars=("char_len", "median"))
    .reset_index()
)
summary.to_csv(RESULTS_DIR / "mgsm_language_summary.csv", index=False)
display(summary)

wide_answers = df.pivot_table(index="problem_id", columns="language", values="answer", aggfunc="first")
mismatches = []
for lang in LANGUAGES:
    mismatches.append({"language": lang, "mismatched_answers_vs_en": int((wide_answers[lang] != wide_answers["en"]).sum())})
pd.DataFrame(mismatches).to_csv(RESULTS_DIR / "answer_mismatch_vs_en.csv", index=False)
display(pd.DataFrame(mismatches))

sns.set_theme(style="whitegrid")
plt.figure(figsize=(7, 4))
sns.boxplot(data=df, x="language", y="char_len", color="#8fb9a8")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "question_length_by_language.png", dpi=200)
plt.show()

# %%
# -----------------------------
# Model helpers
# -----------------------------

PROMPT_TEMPLATE = (
    "Solve the math problem. Return only the final numeric answer.\n\n"
    "Problem: {question}\n"
    "Answer:"
)


def dtype_from_name(name: str) -> torch.dtype:
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float16":
        return torch.float16
    return torch.float32


def get_layers(model: torch.nn.Module) -> list[torch.nn.Module]:
    candidates = ["model.layers", "transformer.h", "gpt_neox.layers", "model.decoder.layers"]
    for dotted in candidates:
        obj: Any = model
        ok = True
        for part in dotted.split("."):
            if not hasattr(obj, part):
                ok = False
                break
            obj = getattr(obj, part)
        if ok:
            return list(obj)
    raise ValueError("Could not find transformer layers for this architecture.")


def answer_first_token_ids(tokenizer: Any, answer: str) -> list[int]:
    ids = tokenizer(" " + str(answer).strip(), add_special_tokens=False).input_ids
    if not ids:
        ids = tokenizer(str(answer).strip(), add_special_tokens=False).input_ids
    return ids


def parse_layers(spec: str, n_layers: int) -> list[int]:
    if spec == "all":
        return list(range(n_layers))
    if spec == "middle":
        mid = n_layers // 2
        return sorted(set([max(0, mid - 2), max(0, mid - 1), mid, min(n_layers - 1, mid + 1), min(n_layers - 1, mid + 2)]))
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


def score_prompt(model, tokenizer, prompt: str, answer: str, device: str):
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    answer_id = answer_first_token_ids(tokenizer, answer)[0]
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True, use_cache=False)
    log_probs = F.log_softmax(outputs.logits[0, -1].float(), dim=-1)
    return {
        "answer_id": int(answer_id),
        "answer_token": tokenizer.decode([answer_id]),
        "answer_logprob": float(log_probs[answer_id].item()),
        "prompt_tokens": int(inputs.input_ids.shape[1]),
        "hidden_states": tuple(x.detach().cpu() for x in outputs.hidden_states),
    }


def cosine_by_layer(a_states, b_states):
    values = []
    for a, b in zip(a_states, b_states):
        av = a[0, -1].float()
        bv = b[0, -1].float()
        values.append(float(F.cosine_similarity(av, bv, dim=0).item()))
    return values


@contextmanager
def patch_layer_final_token(layer: torch.nn.Module, donor_vec_cpu: torch.Tensor):
    def hook(_module, _inputs, output):
        if isinstance(output, tuple):
            hidden = output[0].clone()
            rest = output[1:]
            donor = donor_vec_cpu.to(hidden.device, hidden.dtype)
            hidden[:, -1, :] = donor
            return (hidden, *rest)
        hidden = output.clone()
        donor = donor_vec_cpu.to(hidden.device, hidden.dtype)
        hidden[:, -1, :] = donor
        return hidden

    handle = layer.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def patched_logprob(model, tokenizer, prompt: str, answer: str, donor_vec_cpu: torch.Tensor, layer, device: str) -> float:
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    answer_id = answer_first_token_ids(tokenizer, answer)[0]
    with torch.no_grad(), patch_layer_final_token(layer, donor_vec_cpu):
        outputs = model(**inputs, use_cache=False)
    log_probs = F.log_softmax(outputs.logits[0, -1].float(), dim=-1)
    return float(log_probs[answer_id].item())

# %%
# -----------------------------
# Load model
# -----------------------------

if not torch.cuda.is_available():
    raise RuntimeError("Kaggle GPU is not enabled. Turn on Accelerator -> GPU.")

device = "cuda"
dtype = dtype_from_name(DTYPE)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=dtype,
    low_cpu_mem_usage=True,
    trust_remote_code=True,
)
model.to(device)
model.eval()

layers = get_layers(model)
patch_layer_ids = parse_layers(PATCH_LAYERS, len(layers))
print("layers:", len(layers))
print("patch layers:", patch_layer_ids)

# %%
# -----------------------------
# Run pilot
# -----------------------------

df_run = df[df["language"].isin(ALL_LANGUAGES)].copy()
if N_PROBLEMS is not None:
    ids = sorted(df_run["problem_id"].unique())[:N_PROBLEMS]
    df_run = df_run[df_run["problem_id"].isin(ids)]

wide = df_run.pivot_table(index="problem_id", columns="language", values=["question", "answer"], aggfunc="first")
problem_ids = list(wide.index)

JSONL_OUT.unlink(missing_ok=True)
errors = []

with JSONL_OUT.open("w", encoding="utf-8") as f:
    for idx, problem_id in enumerate(tqdm(problem_ids, desc="problems")):
        try:
            answer = str(wide.loc[problem_id, ("answer", "en")]).strip()
            en_question = wide.loc[problem_id, ("question", "en")]
            en_prompt = PROMPT_TEMPLATE.format(question=en_question)
            en_score = score_prompt(model, tokenizer, en_prompt, answer, device)
            en_states = en_score.pop("hidden_states")

            wrong_problem_id = problem_ids[(idx + 1) % len(problem_ids)]
            wrong_question = wide.loc[wrong_problem_id, ("question", "en")]
            wrong_prompt = PROMPT_TEMPLATE.format(question=wrong_question)
            wrong_score = score_prompt(model, tokenizer, wrong_prompt, answer, device)
            wrong_states = wrong_score.pop("hidden_states")

            for lang in LANGUAGES:
                target_question = wide.loc[problem_id, ("question", lang)]
                target_prompt = PROMPT_TEMPLATE.format(question=target_question)
                target_score = score_prompt(model, tokenizer, target_prompt, answer, device)
                target_states = target_score.pop("hidden_states")

                patch_results = []
                for layer_id in patch_layer_ids:
                    donor = en_states[layer_id + 1][0, -1].clone()
                    wrong_donor = wrong_states[layer_id + 1][0, -1].clone()
                    random_vec = torch.randn_like(donor)
                    random_vec = random_vec / random_vec.norm().clamp_min(1e-6) * donor.norm().clamp_min(1e-6)

                    same = patched_logprob(model, tokenizer, target_prompt, answer, donor, layers[layer_id], device)
                    wrong = patched_logprob(model, tokenizer, target_prompt, answer, wrong_donor, layers[layer_id], device)
                    random_gain = patched_logprob(model, tokenizer, target_prompt, answer, random_vec, layers[layer_id], device)
                    patch_results.append(
                        {
                            "layer": layer_id,
                            "same_problem_logprob": same,
                            "wrong_problem_logprob": wrong,
                            "random_same_norm_logprob": random_gain,
                        }
                    )

                row = {
                    "model": MODEL_NAME,
                    "problem_id": int(problem_id),
                    "language": lang,
                    "answer": answer,
                    "english_prompt_tokens": en_score["prompt_tokens"],
                    "target_prompt_tokens": target_score["prompt_tokens"],
                    "english_first_answer_logprob": en_score["answer_logprob"],
                    "target_first_answer_logprob": target_score["answer_logprob"],
                    "first_answer_token": en_score["answer_token"],
                    "cosine_by_layer": cosine_by_layer(en_states, target_states),
                    "patch_results": patch_results,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()

            del en_states, wrong_states
            torch.cuda.empty_cache()
        except Exception as exc:
            errors.append({"problem_id": int(problem_id), "error": repr(exc)})
            print("ERROR", problem_id, repr(exc))

pd.DataFrame(errors).to_csv(RESULTS_DIR / "errors.csv", index=False)
print("wrote", JSONL_OUT)
print("errors:", len(errors))

# %%
# -----------------------------
# Summarize and plot Kaggle output
# -----------------------------

rows = []
patch_rows = []
with JSONL_OUT.open("r", encoding="utf-8") as f:
    for line in f:
        item = json.loads(line)
        base = item["target_first_answer_logprob"]
        rows.append(
            {
                "problem_id": item["problem_id"],
                "language": item["language"],
                "answer": item["answer"],
                "english_prompt_tokens": item["english_prompt_tokens"],
                "target_prompt_tokens": item["target_prompt_tokens"],
                "english_first_answer_logprob": item["english_first_answer_logprob"],
                "target_first_answer_logprob": item["target_first_answer_logprob"],
                "min_cosine": min(item["cosine_by_layer"]),
                "max_divergence_layer": min(range(len(item["cosine_by_layer"])), key=lambda i: item["cosine_by_layer"][i]),
            }
        )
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

summary_df = pd.DataFrame(rows)
patch_df = pd.DataFrame(patch_rows)
summary_df.to_csv(RESULTS_DIR / "model_pilot_summary.csv", index=False)
patch_df.to_csv(RESULTS_DIR / "model_pilot_patch_gains.csv", index=False)

if summary_df.empty:
    failure_note = (
        "No successful model rows were written. Check results/errors.csv. "
        "If every row failed with 'no kernel image is available for execution on the device', "
        "the Kaggle GPU/PyTorch build is incompatible, usually P100 sm_60 with torch cu128."
    )
    (RESULTS_DIR / "NO_SUCCESSFUL_MODEL_ROWS.txt").write_text(failure_note, encoding="utf-8")
    print(failure_note)
else:
    display(summary_df.groupby("language").agg(rows=("problem_id", "count"), mean_min_cosine=("min_cosine", "mean")))

if patch_df.empty:
    print("No patch rows to plot.")
else:
    display(
        patch_df.groupby("language").agg(
            mean_same_gain=("same_problem_gain", "mean"),
            mean_wrong_gain=("wrong_problem_gain", "mean"),
            mean_random_gain=("random_same_norm_gain", "mean"),
        )
    )

    long = patch_df.melt(
        id_vars=["problem_id", "language", "layer"],
        value_vars=["same_problem_gain", "wrong_problem_gain", "random_same_norm_gain"],
        var_name="condition",
        value_name="logprob_gain",
    )
    agg = long.groupby(["language", "layer", "condition"], as_index=False)["logprob_gain"].mean()

    plt.figure(figsize=(9, 5))
    sns.lineplot(data=agg, x="layer", y="logprob_gain", hue="condition", style="language", markers=True)
    plt.axhline(0, color="black", linewidth=0.8)
    plt.xlabel("Patched layer")
    plt.ylabel("Mean first-answer-token log-probability gain")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "patch_gain_by_layer.png", dpi=200)
    plt.show()

if not summary_df.empty:
    plt.figure(figsize=(7, 4))
    sns.boxplot(data=summary_df, x="language", y="target_prompt_tokens", color="#8fb9a8")
    plt.xlabel("Language")
    plt.ylabel("Tokenizer prompt length")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "tokenized_prompt_length_by_language.png", dpi=200)
    plt.show()

# %%
# -----------------------------
# Zip outputs for download
# -----------------------------

zip_base = Path("/kaggle/working/mgsm_patch_outputs")
zip_path = shutil.make_archive(str(zip_base), "zip", root_dir=BASE_DIR)
print("download this file from Kaggle Output:")
print(zip_path)
