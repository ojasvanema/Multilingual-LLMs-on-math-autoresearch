# %% [markdown]
# # Multi-model MGSM activation patching pilot
#
# Paste this file into a Kaggle notebook. It runs the same answer-prefix
# activation-patching experiment for gated Hugging Face models such as Gemma 2
# and Llama 3.1, then zips all outputs for download.
#
# Important token handling:
# - Do not hard-code your Hugging Face token in this notebook.
# - In Kaggle, add a secret named `HF_TOKEN` under Add-ons -> Secrets.
# - This notebook will read that secret and call `huggingface_hub.login`.
#
# SAE availability confirmed:
# - Gemma Scope: Gemma 2 2B/9B base SAEs, plus selected Gemma 2 9B IT residual SAEs.
# - Llama Scope: Llama-3.1-8B-Base SAEs.
#
# For exact future SAE alignment, prefer base models:
# - `google/gemma-2-2b` for Gemma Scope 2B PT residual SAEs.
# - `meta-llama/Llama-3.1-8B` for Llama Scope.
#
# For instruction-following behavioral patching, IT models may be easier:
# - `google/gemma-2-2b-it`
# - `meta-llama/Llama-3.1-8B-Instruct`
#
# Recommended first Kaggle T4 run:
# - Gemma 2 2B IT, 40 problems, all layers, fp16.
# - Llama 3.1 8B base is likely too tight for a single Kaggle T4 with this
#   activation-patching code. If it OOMs, keep the Gemma output zip and move
#   Llama to an A100/L4/L40S/LightningAI run.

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
    ("bitsandbytes", "bitsandbytes"),
]:
    ensure_package(import_name, pip_name)

# %%
import csv
import gc
import json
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
from huggingface_hub import login
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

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
    raise RuntimeError(
        "No Hugging Face token found. In Kaggle, add Add-ons -> Secrets -> HF_TOKEN, "
        "or set os.environ['HF_TOKEN'] before running this notebook."
    )

# %%
# -----------------------------
# Config
# -----------------------------

LANGUAGES = ["sw", "bn", "de"]
SEED = 17
BASE_DIR = Path("/kaggle/working/mgsm_patch_outputs_multi")
DATA_DIR = BASE_DIR / "data" / "mgsm"

# The first two runs are the recommended direct comparison.
# If Llama 3.1 8B all-layer patching is too slow, set its patch_layers to "middle"
# for a smoke test, then rerun with "all".
RUN_CONFIGS = [
    {
        "label": "gemma2_2b_it",
        "model_name": "google/gemma-2-2b-it",
        "n_problems": 40,
        "patch_layers": "all",
        "dtype": "float16",
        "load_in_4bit": False,
    },
]

# Llama 3.1 is kept as an opt-in run. It OOMed on a 16 GB T4 in one trial during
# model loading even with 4-bit enabled. Use this on a larger GPU, or set
# patch_layers="middle" and n_problems=12 as a smoke test.
# RUN_CONFIGS.append({
#     "label": "llama31_8b_base_4bit",
#     "model_name": "meta-llama/Llama-3.1-8B",
#     "n_problems": 12,
#     "patch_layers": "middle",
#     "dtype": "float16",
#     "load_in_4bit": True,
# })
#
# Alternative Llama instruction-following run. Uncomment if you want behavior
# closer to the Qwen/Gemma IT setup, but note that Llama Scope SAEs are for base.
# RUN_CONFIGS.append({
#     "label": "llama31_8b_instruct_4bit",
#     "model_name": "meta-llama/Llama-3.1-8B-Instruct",
#     "n_problems": 40,
#     "patch_layers": "all",
#     "dtype": "float16",
#     "load_in_4bit": True,
# })

for path in [BASE_DIR, DATA_DIR]:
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

df_all = pd.concat(frames, ignore_index=True)
df_all.to_csv(DATA_DIR / "mgsm_long.csv", index=False)
df_all["char_len"] = df_all["question"].astype(str).str.len()
dataset_summary = (
    df_all.groupby("language")
    .agg(rows=("problem_id", "count"), mean_chars=("char_len", "mean"), median_chars=("char_len", "median"))
    .reset_index()
)
display(dataset_summary)

# %%
# -----------------------------
# Experiment helpers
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


def patched_logprob(model, tokenizer, prompt: str, answer: str, donor_vec_cpu: torch.Tensor, layer, device: str) -> float:
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    answer_id = answer_first_token_ids(tokenizer, answer)[0]
    with torch.no_grad(), patch_layer_final_token(layer, donor_vec_cpu):
        outputs = model(**inputs, use_cache=False)
    log_probs = F.log_softmax(outputs.logits[0, -1].float(), dim=-1)
    return float(log_probs[answer_id].item())


def summarize_jsonl(jsonl_out: Path, results_dir: Path, figures_dir: Path) -> None:
    rows = []
    patch_rows = []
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
                    }
                )

    summary_df = pd.DataFrame(rows)
    patch_df = pd.DataFrame(patch_rows)
    summary_df.to_csv(results_dir / "model_pilot_summary.csv", index=False)
    patch_df.to_csv(results_dir / "model_pilot_patch_gains.csv", index=False)

    if summary_df.empty or patch_df.empty:
        print("No successful rows to summarize for", jsonl_out)
        return

    patch_df["same_minus_wrong"] = patch_df["same_problem_gain"] - patch_df["wrong_problem_gain"]
    patch_df["same_minus_random"] = patch_df["same_problem_gain"] - patch_df["random_same_norm_gain"]
    lang_summary = patch_df.groupby("language", as_index=False).agg(
        mean_same=("same_problem_gain", "mean"),
        mean_wrong=("wrong_problem_gain", "mean"),
        mean_random=("random_same_norm_gain", "mean"),
        mean_same_minus_wrong=("same_minus_wrong", "mean"),
    )
    lang_summary.to_csv(results_dir / "control_adjusted_language_summary.csv", index=False)
    display(lang_summary)

    sns.set_theme(style="whitegrid")
    agg = patch_df.groupby(["language", "layer"], as_index=False)["same_minus_wrong"].mean()
    plt.figure(figsize=(9, 4.8))
    sns.lineplot(data=agg, x="layer", y="same_minus_wrong", hue="language", marker="o")
    plt.axhline(0, color="black", linewidth=0.9)
    plt.xlabel("Patched layer")
    plt.ylabel("Mean log-prob gain: same-problem minus wrong-problem")
    plt.tight_layout()
    plt.savefig(figures_dir / "same_minus_wrong_by_layer.png", dpi=220)
    plt.show()

    long = patch_df.melt(
        id_vars=["problem_id", "language", "layer"],
        value_vars=["same_problem_gain", "wrong_problem_gain", "random_same_norm_gain"],
        var_name="condition",
        value_name="logprob_gain",
    )
    agg_long = long.groupby(["language", "layer", "condition"], as_index=False)["logprob_gain"].mean()
    plt.figure(figsize=(9, 5))
    sns.lineplot(data=agg_long, x="layer", y="logprob_gain", hue="condition", style="language", markers=False)
    plt.axhline(0, color="black", linewidth=0.8)
    plt.xlabel("Patched layer")
    plt.ylabel("Mean first-answer-token log-probability gain")
    plt.tight_layout()
    plt.savefig(figures_dir / "patch_gain_by_layer.png", dpi=220)
    plt.show()


def cleanup_model(model=None, tokenizer=None) -> None:
    del model
    del tokenizer
    gc.collect()
    torch.cuda.empty_cache()

# %%
# -----------------------------
# Main run loop
# -----------------------------


def run_one_model(config: dict[str, Any]) -> None:
    label = config["label"]
    model_name = config["model_name"]
    n_problems = config["n_problems"]
    patch_layers_spec = config["patch_layers"]
    dtype = dtype_from_name(config["dtype"])
    load_in_4bit = bool(config.get("load_in_4bit", False))

    run_dir = BASE_DIR / "runs" / label
    results_dir = run_dir / "results"
    figures_dir = run_dir / "figures"
    for path in [results_dir, figures_dir]:
        path.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("RUN", label)
    print("MODEL", model_name)
    print("4bit", load_in_4bit)

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, token=HF_TOKEN, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model_kwargs = {
            "token": HF_TOKEN,
            "trust_remote_code": True,
            "low_cpu_mem_usage": True,
        }
        if load_in_4bit:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            model_kwargs["quantization_config"] = quant_config
            model_kwargs["device_map"] = "auto"
            model_kwargs["max_memory"] = {0: "13GiB", "cpu": "30GiB"}
            model_kwargs["offload_folder"] = str(run_dir / "offload")
        else:
            model_kwargs["torch_dtype"] = dtype

        model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
        if not load_in_4bit:
            model.to("cuda")
    except Exception as exc:
        error_path = results_dir / "MODEL_LOAD_ERROR.txt"
        error_path.write_text(repr(exc), encoding="utf-8")
        print("MODEL LOAD ERROR", label, repr(exc))
        cleanup_model(None, None)
        return
    model.eval()

    layers = get_layers(model)
    patch_layer_ids = parse_layers(patch_layers_spec, len(layers))
    print("layers:", len(layers))
    print("patch layers:", patch_layer_ids)

    df_run = df_all[df_all["language"].isin(ALL_LANGUAGES)].copy()
    ids = sorted(df_run["problem_id"].unique())[:n_problems]
    df_run = df_run[df_run["problem_id"].isin(ids)]
    wide = df_run.pivot_table(index="problem_id", columns="language", values=["question", "answer"], aggfunc="first")
    problem_ids = list(wide.index)

    jsonl_out = results_dir / "model_pilot.jsonl"
    jsonl_out.unlink(missing_ok=True)
    errors = []

    with jsonl_out.open("w", encoding="utf-8") as f:
        for idx, problem_id in enumerate(tqdm(problem_ids, desc=f"{label} problems")):
            try:
                answer = str(wide.loc[problem_id, ("answer", "en")]).strip()
                en_question = wide.loc[problem_id, ("question", "en")]
                en_prompt = PROMPT_TEMPLATE.format(question=en_question)
                en_score = score_prompt(model, tokenizer, en_prompt, answer, "cuda")
                en_states = en_score.pop("hidden_states")

                wrong_problem_id = problem_ids[(idx + 1) % len(problem_ids)]
                wrong_question = wide.loc[wrong_problem_id, ("question", "en")]
                wrong_prompt = PROMPT_TEMPLATE.format(question=wrong_question)
                wrong_score = score_prompt(model, tokenizer, wrong_prompt, answer, "cuda")
                wrong_states = wrong_score.pop("hidden_states")

                for lang in LANGUAGES:
                    target_question = wide.loc[problem_id, ("question", lang)]
                    target_prompt = PROMPT_TEMPLATE.format(question=target_question)
                    target_score = score_prompt(model, tokenizer, target_prompt, answer, "cuda")
                    target_states = target_score.pop("hidden_states")

                    patch_results = []
                    for layer_id in patch_layer_ids:
                        donor = en_states[layer_id + 1][0, -1].clone()
                        wrong_donor = wrong_states[layer_id + 1][0, -1].clone()
                        random_vec = torch.randn_like(donor)
                        random_vec = random_vec / random_vec.norm().clamp_min(1e-6) * donor.norm().clamp_min(1e-6)

                        same = patched_logprob(model, tokenizer, target_prompt, answer, donor, layers[layer_id], "cuda")
                        wrong = patched_logprob(model, tokenizer, target_prompt, answer, wrong_donor, layers[layer_id], "cuda")
                        random_gain = patched_logprob(model, tokenizer, target_prompt, answer, random_vec, layers[layer_id], "cuda")
                        patch_results.append(
                            {
                                "layer": layer_id,
                                "same_problem_logprob": same,
                                "wrong_problem_logprob": wrong,
                                "random_same_norm_logprob": random_gain,
                            }
                        )

                    row = {
                        "model": model_name,
                        "run_label": label,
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
                print("ERROR", label, problem_id, repr(exc))

    pd.DataFrame(errors).to_csv(results_dir / "errors.csv", index=False)
    print("wrote", jsonl_out)
    print("errors:", len(errors))
    summarize_jsonl(jsonl_out, results_dir, figures_dir)
    cleanup_model(model, tokenizer)


for run_config in RUN_CONFIGS:
    run_one_model(run_config)

# %%
# -----------------------------
# Zip outputs
# -----------------------------

zip_path = shutil.make_archive(str(BASE_DIR), "zip", root_dir=BASE_DIR)
print("Download this file from Kaggle Output:")
print(zip_path)
