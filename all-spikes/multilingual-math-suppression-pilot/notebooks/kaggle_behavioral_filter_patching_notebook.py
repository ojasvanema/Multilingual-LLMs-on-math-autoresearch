# %% [markdown]
# # Behavioral-filtered MGSM activation patching
#
# This notebook implements the next experiment identified in the paper:
#
# 1. Generate answer-only outputs for all 250 MGSM problems in English, Swahili,
#    Bengali, and German.
# 2. Extract numeric answers and identify English-correct / target-language-wrong
#    pairs.
# 3. Rerun answer-prefix activation patching only on those filtered failure pairs.
#
# Output:
# `/kaggle/working/mgsm_behavior_filter_outputs.zip`
#
# Token handling:
# - For gated models, add a Kaggle secret named `HF_TOKEN`.
# - Do not hard-code tokens into this notebook.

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
    ("huggingface_hub", "huggingface_hub"),
]:
    ensure_package(import_name, pip_name)

# %%
import csv
import gc
import json
import random
import re
import shutil
import time
import unicodedata
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import requests
import seaborn as sns
import torch
import torch.nn.functional as F
from huggingface_hub import login
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# %%
# -----------------------------
# Hugging Face login
# -----------------------------


def get_hf_token() -> str | None:
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    try:
        from kaggle_secrets import UserSecretsClient

        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        return None


HF_TOKEN = get_hf_token()
if HF_TOKEN:
    login(token=HF_TOKEN, add_to_git_credential=False)
    print("Logged into Hugging Face with HF_TOKEN.")
else:
    print("No HF_TOKEN found. Public models still work; gated models will fail.")

# %%
# -----------------------------
# Config
# -----------------------------

LANGUAGES = ["sw", "bn", "de"]
ALL_LANGUAGES = ["en", *LANGUAGES]
SEED = 17

# Start with one model. After the Qwen run works, switch to Gemma by changing
# MODEL_NAME and MODEL_LABEL. Gemma requires HF access.
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_LABEL = "qwen25_1p5b_instruct"

# Alternative completed-model comparison:
# MODEL_NAME = "google/gemma-2-2b-it"
# MODEL_LABEL = "gemma2_2b_it"

DTYPE = "float16"

# Generation over all 250 problems is required for filtering.
N_BEHAVIOR_PROBLEMS = 250

# Patching every filtered failure can be expensive if the model fails many target
# prompts. Use None for the full filtered run. Use 40 for a bounded first pass.
MAX_FAILURES_PER_LANGUAGE = None

# "all" matches the previous experiment. Use "middle" for a quick smoke test.
PATCH_LAYERS = "all"

GEN_MAX_NEW_TOKENS = 32

# Extra stdout logs for Kaggle's "Logs" panel. The tqdm bars often render only
# inside the notebook output, while these heartbeat prints show up in logs.
LOG_EVERY_GENERATIONS = 50
LOG_EVERY_PATCH_PAIRS = 5

BASE_DIR = Path("/kaggle/working/mgsm_behavior_filter_outputs") / MODEL_LABEL
DATA_DIR = BASE_DIR / "data" / "mgsm"
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = BASE_DIR / "figures"
for path in [DATA_DIR, RESULTS_DIR, FIGURES_DIR]:
    path.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
torch.manual_seed(SEED)

print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
    print("cuda capability:", torch.cuda.get_device_capability(0))
    print("torch cuda build:", torch.version.cuda)
else:
    raise RuntimeError("Kaggle GPU is not enabled. Turn on Accelerator -> GPU.")

# %%
# -----------------------------
# Dataset
# -----------------------------

BASE_URL = "https://raw.githubusercontent.com/google-research/url-nlp/main/mgsm/mgsm_{lang}.tsv"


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

df_all = pd.concat(frames, ignore_index=True)
df_all.to_csv(DATA_DIR / "mgsm_long.csv", index=False)
display(df_all.groupby("language").agg(rows=("problem_id", "count")))

# %%
# -----------------------------
# Model and prompt helpers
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


def parse_layers(spec: str, n_layers: int) -> list[int]:
    if spec == "all":
        return list(range(n_layers))
    if spec == "middle":
        mid = n_layers // 2
        return sorted(set([max(0, mid - 2), max(0, mid - 1), mid, min(n_layers - 1, mid + 1), min(n_layers - 1, mid + 2)]))
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


def normalize_unicode_digits(text: str) -> str:
    chars = []
    for ch in str(text):
        try:
            chars.append(str(unicodedata.digit(ch)))
        except (TypeError, ValueError):
            chars.append(ch)
    return "".join(chars)


def extract_last_number(text: str) -> str | None:
    normalized = normalize_unicode_digits(text)
    matches = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", normalized)
    if not matches:
        return None
    return matches[-1].replace(",", "")


def extract_first_number(text: str) -> str | None:
    normalized = normalize_unicode_digits(text)
    matches = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", normalized)
    if not matches:
        return None
    return matches[0].replace(",", "")


def decimal_or_none(text: str | None) -> Decimal | None:
    if text is None:
        return None
    try:
        return Decimal(str(text).strip())
    except (InvalidOperation, ValueError):
        return None


def numeric_equal(pred: str | None, gold: str) -> bool:
    pred_dec = decimal_or_none(pred)
    gold_num = extract_last_number(gold)
    gold_dec = decimal_or_none(gold_num)
    return pred_dec is not None and gold_dec is not None and pred_dec == gold_dec


def answer_first_token_ids(tokenizer: Any, answer: str) -> list[int]:
    ids = tokenizer(" " + str(answer).strip(), add_special_tokens=False).input_ids
    if not ids:
        ids = tokenizer(str(answer).strip(), add_special_tokens=False).input_ids
    return ids


tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=HF_TOKEN, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    token=HF_TOKEN,
    trust_remote_code=True,
    torch_dtype=dtype_from_name(DTYPE),
    low_cpu_mem_usage=True,
)
model.to("cuda")
model.eval()
layers = get_layers(model)
patch_layer_ids = parse_layers(PATCH_LAYERS, len(layers))
print("model:", MODEL_NAME)
print("layers:", len(layers))
print("patch layers:", patch_layer_ids)

# %%
# -----------------------------
# Stage 1: behavior generation over all 250 problems
# -----------------------------


def generate_answer(question: str) -> dict[str, Any]:
    prompt = PROMPT_TEMPLATE.format(question=question)
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=GEN_MAX_NEW_TOKENS,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.eos_token_id,
    )
    new_tokens = output_ids[0, inputs.input_ids.shape[1] :]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    # Models often emit "ANSWER\n\nExplanation..."; the first generated number is
    # the answer under our answer-only prompt, while later explanation numbers
    # can create false positives/negatives.
    extracted = extract_first_number(text)
    return {
        "prompt_tokens": int(inputs.input_ids.shape[1]),
        "generated_text": text,
        "extracted_answer": extracted,
    }


behavior_rows = []
behavior_df = df_all[df_all["problem_id"] < N_BEHAVIOR_PROBLEMS].copy()
print("=" * 80)
print(f"STAGE 1: behavior generation over {len(behavior_df)} prompts")
print(f"Languages: {ALL_LANGUAGES}; problems per language: {N_BEHAVIOR_PROBLEMS}")
stage_start = time.time()
behavior_iter = tqdm(
    behavior_df.itertuples(index=False),
    total=len(behavior_df),
    desc="STAGE 1 behavior generation",
    dynamic_ncols=True,
    mininterval=5,
    leave=True,
    file=sys.stdout,
)
for i, row in enumerate(behavior_iter, start=1):
    try:
        gen = generate_answer(row.question)
        correct = numeric_equal(gen["extracted_answer"], row.answer)
        behavior_rows.append(
            {
                "model": MODEL_NAME,
                "problem_id": int(row.problem_id),
                "language": row.language,
                "gold_answer": str(row.answer),
                "prompt_tokens": gen["prompt_tokens"],
                "generated_text": gen["generated_text"],
                "extracted_answer": gen["extracted_answer"],
                "is_correct": bool(correct),
            }
        )
        behavior_iter.set_postfix(language=row.language, correct=int(correct), refresh=False)
    except Exception as exc:
        behavior_rows.append(
            {
                "model": MODEL_NAME,
                "problem_id": int(row.problem_id),
                "language": row.language,
                "gold_answer": str(row.answer),
                "prompt_tokens": None,
                "generated_text": "",
                "extracted_answer": None,
                "is_correct": False,
                "error": repr(exc),
            }
        )
        behavior_iter.set_postfix(language=row.language, error=1, refresh=False)
    if i % LOG_EVERY_GENERATIONS == 0 or i == len(behavior_df):
        elapsed = time.time() - stage_start
        print(
            f"[behavior] {i}/{len(behavior_df)} prompts complete "
            f"({elapsed/60:.1f} min elapsed, {elapsed/max(i,1):.2f} sec/prompt)"
        )

behavior = pd.DataFrame(behavior_rows)
behavior.to_csv(RESULTS_DIR / "behavioral_generation.csv", index=False)
behavior_summary = behavior.groupby("language").agg(rows=("problem_id", "count"), accuracy=("is_correct", "mean"))
print("Behavior generation complete.")
print(behavior_summary.to_string())
display(behavior_summary)

# %%
# -----------------------------
# Stage 2: filter English-correct / target-wrong pairs
# -----------------------------

wide_correct = behavior.pivot_table(index="problem_id", columns="language", values="is_correct", aggfunc="first")
failure_pairs = []
for problem_id in sorted(wide_correct.index):
    if not bool(wide_correct.loc[problem_id, "en"]):
        continue
    for lang in LANGUAGES:
        if lang in wide_correct.columns and not bool(wide_correct.loc[problem_id, lang]):
            failure_pairs.append({"problem_id": int(problem_id), "language": lang})

failure_pairs_df = pd.DataFrame(failure_pairs)
if MAX_FAILURES_PER_LANGUAGE is not None and not failure_pairs_df.empty:
    failure_pairs_df = (
        failure_pairs_df.sort_values(["language", "problem_id"])
        .groupby("language", group_keys=False)
        .head(MAX_FAILURES_PER_LANGUAGE)
        .reset_index(drop=True)
    )
failure_pairs_df.to_csv(RESULTS_DIR / "english_correct_target_failed_pairs.csv", index=False)
print("filtered failure pairs:", len(failure_pairs_df))
if not failure_pairs_df.empty:
    failure_summary = failure_pairs_df.groupby("language").agg(pairs=("problem_id", "count"))
    print("Filtered failure pairs by language:")
    print(failure_summary.to_string())
    display(failure_summary)
else:
    print("No English-correct / target-failed pairs found. Patching stage will be skipped.")

# %%
# -----------------------------
# Stage 3: patch only filtered failure pairs
# -----------------------------


def score_prompt(prompt: str, answer: str):
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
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
            hidden[:, -1, :] = donor_vec_cpu.to(hidden.device, hidden.dtype)
            return (hidden, *rest)
        hidden = output.clone()
        hidden[:, -1, :] = donor_vec_cpu.to(hidden.device, hidden.dtype)
        return hidden

    handle = layer.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def patched_logprob(prompt: str, answer: str, donor_vec_cpu: torch.Tensor, layer) -> float:
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    answer_id = answer_first_token_ids(tokenizer, answer)[0]
    with torch.no_grad(), patch_layer_final_token(layer, donor_vec_cpu):
        outputs = model(**inputs, use_cache=False)
    log_probs = F.log_softmax(outputs.logits[0, -1].float(), dim=-1)
    return float(log_probs[answer_id].item())


df_for_wide = df_all[df_all["problem_id"] < N_BEHAVIOR_PROBLEMS].copy()
wide = df_for_wide.pivot_table(index="problem_id", columns="language", values=["question", "answer"], aggfunc="first")
problem_ids = sorted(wide.index)

jsonl_out = RESULTS_DIR / "filtered_patch_results.jsonl"
jsonl_out.unlink(missing_ok=True)
patch_errors = []

print("=" * 80)
print(f"STAGE 3: filtered patching over {len(failure_pairs_df)} English-correct / target-wrong pairs")
print(f"Patch layers: {patch_layer_ids}")
if len(failure_pairs_df) > 0:
    approx_forwards_without_same_answer = len(failure_pairs_df) * (3 + len(patch_layer_ids) * 3)
    print(
        "Approx forward passes, excluding same-answer controls when present: "
        f"{approx_forwards_without_same_answer}"
    )
patch_stage_start = time.time()
with jsonl_out.open("w", encoding="utf-8") as f:
    patch_iter = tqdm(
        failure_pairs_df.itertuples(index=False),
        total=len(failure_pairs_df),
        desc="STAGE 3 filtered patching",
        dynamic_ncols=True,
        mininterval=5,
        leave=True,
        file=sys.stdout,
    )
    for pair_i, pair in enumerate(patch_iter, start=1):
        problem_id = int(pair.problem_id)
        lang = pair.language
        try:
            answer = str(wide.loc[problem_id, ("answer", "en")]).strip()
            en_prompt = PROMPT_TEMPLATE.format(question=wide.loc[problem_id, ("question", "en")])
            target_prompt = PROMPT_TEMPLATE.format(question=wide.loc[problem_id, ("question", lang)])

            idx = problem_ids.index(problem_id)
            wrong_problem_id = problem_ids[(idx + 1) % len(problem_ids)]
            wrong_prompt = PROMPT_TEMPLATE.format(question=wide.loc[wrong_problem_id, ("question", "en")])

            # Same-answer different-problem donor, if one exists.
            same_answer_candidates = [
                pid for pid in problem_ids if pid != problem_id and str(wide.loc[pid, ("answer", "en")]).strip() == answer
            ]
            same_answer_prompt = None
            if same_answer_candidates:
                same_answer_prompt = PROMPT_TEMPLATE.format(question=wide.loc[same_answer_candidates[0], ("question", "en")])

            en_score = score_prompt(en_prompt, answer)
            target_score = score_prompt(target_prompt, answer)
            wrong_score = score_prompt(wrong_prompt, answer)
            same_answer_score = score_prompt(same_answer_prompt, answer) if same_answer_prompt else None

            en_states = en_score.pop("hidden_states")
            target_states = target_score.pop("hidden_states")
            wrong_states = wrong_score.pop("hidden_states")
            same_answer_states = same_answer_score.pop("hidden_states") if same_answer_score else None

            patch_results = []
            for layer_id in patch_layer_ids:
                donor = en_states[layer_id + 1][0, -1].clone()
                wrong_donor = wrong_states[layer_id + 1][0, -1].clone()
                random_vec = torch.randn_like(donor)
                random_vec = random_vec / random_vec.norm().clamp_min(1e-6) * donor.norm().clamp_min(1e-6)

                same = patched_logprob(target_prompt, answer, donor, layers[layer_id])
                wrong = patched_logprob(target_prompt, answer, wrong_donor, layers[layer_id])
                random_gain = patched_logprob(target_prompt, answer, random_vec, layers[layer_id])
                same_answer = None
                if same_answer_states is not None:
                    same_answer_donor = same_answer_states[layer_id + 1][0, -1].clone()
                    same_answer = patched_logprob(target_prompt, answer, same_answer_donor, layers[layer_id])

                patch_results.append(
                    {
                        "layer": layer_id,
                        "same_problem_logprob": same,
                        "wrong_problem_logprob": wrong,
                        "random_same_norm_logprob": random_gain,
                        "same_answer_different_problem_logprob": same_answer,
                    }
                )

            row = {
                "model": MODEL_NAME,
                "problem_id": problem_id,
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

            del en_states, target_states, wrong_states, same_answer_states
            torch.cuda.empty_cache()
            patch_iter.set_postfix(language=lang, problem_id=problem_id, errors=len(patch_errors), refresh=False)
        except Exception as exc:
            patch_errors.append({"problem_id": problem_id, "language": lang, "error": repr(exc)})
            print("PATCH ERROR", problem_id, lang, repr(exc))
            patch_iter.set_postfix(language=lang, problem_id=problem_id, errors=len(patch_errors), refresh=False)
        if pair_i % LOG_EVERY_PATCH_PAIRS == 0 or pair_i == len(failure_pairs_df):
            elapsed = time.time() - patch_stage_start
            print(
                f"[patching] {pair_i}/{len(failure_pairs_df)} filtered pairs complete "
                f"({elapsed/60:.1f} min elapsed, {elapsed/max(pair_i,1):.2f} sec/pair)"
            )

pd.DataFrame(patch_errors).to_csv(RESULTS_DIR / "filtered_patch_errors.csv", index=False)
print("patch errors:", len(patch_errors))
print("wrote", jsonl_out)

# %%
# -----------------------------
# Stage 4: summarize filtered patching
# -----------------------------

rows = []
patch_rows = []
if jsonl_out.exists():
    with jsonl_out.open("r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            base = item["target_first_answer_logprob"]
            rows.append(
                {
                    "model": item["model"],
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
                        "model": item["model"],
                        "problem_id": item["problem_id"],
                        "language": item["language"],
                        "layer": patch["layer"],
                        "same_problem_gain": patch["same_problem_logprob"] - base,
                        "wrong_problem_gain": patch["wrong_problem_logprob"] - base,
                        "random_same_norm_gain": patch["random_same_norm_logprob"] - base,
                        "same_answer_different_problem_gain": None
                        if patch["same_answer_different_problem_logprob"] is None
                        else patch["same_answer_different_problem_logprob"] - base,
                    }
                )

summary_df = pd.DataFrame(rows)
patch_df = pd.DataFrame(patch_rows)
summary_df.to_csv(RESULTS_DIR / "filtered_patch_summary.csv", index=False)
patch_df.to_csv(RESULTS_DIR / "filtered_patch_gains.csv", index=False)

if patch_df.empty:
    print("No filtered patch rows to summarize.")
else:
    patch_df["same_minus_wrong"] = patch_df["same_problem_gain"] - patch_df["wrong_problem_gain"]
    patch_df["same_minus_random"] = patch_df["same_problem_gain"] - patch_df["random_same_norm_gain"]
    if "same_answer_different_problem_gain" in patch_df.columns:
        patch_df["same_minus_same_answer"] = patch_df["same_problem_gain"] - patch_df["same_answer_different_problem_gain"]

    agg = patch_df.groupby("language", as_index=False).agg(
        pairs=("problem_id", "nunique"),
        mean_same=("same_problem_gain", "mean"),
        mean_wrong=("wrong_problem_gain", "mean"),
        mean_same_minus_wrong=("same_minus_wrong", "mean"),
        mean_same_minus_random=("same_minus_random", "mean"),
        mean_same_minus_same_answer=("same_minus_same_answer", "mean"),
    )
    agg.to_csv(RESULTS_DIR / "filtered_control_adjusted_language_summary.csv", index=False)
    display(agg)

    layer_agg = patch_df.groupby(["language", "layer"], as_index=False)["same_minus_wrong"].mean()
    layer_agg.to_csv(RESULTS_DIR / "filtered_same_minus_wrong_by_layer.csv", index=False)
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(9, 4.8))
    sns.lineplot(data=layer_agg, x="layer", y="same_minus_wrong", hue="language", marker="o")
    plt.axhline(0, color="black", linewidth=0.9)
    plt.xlabel("Patched layer")
    plt.ylabel("Filtered mean log-prob gain: same-problem minus wrong-problem")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "filtered_same_minus_wrong_by_layer.png", dpi=220)
    plt.show()

# %%
# -----------------------------
# Zip outputs
# -----------------------------

cleanup_paths = []
gc.collect()
torch.cuda.empty_cache()

zip_base = Path("/kaggle/working/mgsm_behavior_filter_outputs")
zip_path = shutil.make_archive(str(zip_base), "zip", root_dir=zip_base)
print("Download this file from Kaggle Output:")
print(zip_path)
