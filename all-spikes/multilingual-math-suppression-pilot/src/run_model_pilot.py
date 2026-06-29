"""GPU-oriented pilot for multilingual MGSM hidden-state divergence and patching.

This script intentionally uses answer-only prompts. It avoids chain-of-thought
alignment until a simpler answer-prefix intervention shows a signal.
"""

from __future__ import annotations

import argparse
import json
import math
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


PROMPT_TEMPLATE = (
    "Solve the math problem. Return only the final numeric answer.\n\n"
    "Problem: {question}\n"
    "Answer:"
)


def load_mgsm(data_dir: Path, languages: list[str], n: int | None) -> pd.DataFrame:
    path = data_dir / "mgsm_long.csv"
    if path.exists():
        df = pd.read_csv(path)
    else:
        frames = []
        for lang in ["en", *languages]:
            tsv = data_dir / f"mgsm_{lang}.tsv"
            frame = pd.read_csv(tsv, sep="\t", names=["question", "answer"], header=None)
            frame["problem_id"] = range(len(frame))
            frame["language"] = lang
            frames.append(frame[["problem_id", "language", "question", "answer"]])
        df = pd.concat(frames, ignore_index=True)
    df = df[df["language"].isin(["en", *languages])].copy()
    if n is not None:
        ids = sorted(df["problem_id"].unique())[:n]
        df = df[df["problem_id"].isin(ids)]
    return df


def get_layers(model: torch.nn.Module) -> list[torch.nn.Module]:
    candidates: list[Any] = [
        "model.layers",
        "transformer.h",
        "gpt_neox.layers",
        "model.decoder.layers",
    ]
    for path in candidates:
        obj: Any = model
        ok = True
        for part in path.split("."):
            if not hasattr(obj, part):
                ok = False
                break
            obj = getattr(obj, part)
        if ok:
            return list(obj)
    raise ValueError("Could not find transformer layers for this model architecture.")


def answer_first_token_ids(tokenizer: Any, answer: str) -> list[int]:
    text = " " + str(answer).strip()
    ids = tokenizer(text, add_special_tokens=False).input_ids
    if not ids:
        ids = tokenizer(str(answer).strip(), add_special_tokens=False).input_ids
    return ids


def score_first_answer_token(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt: str,
    answer: str,
    device: str,
) -> dict[str, Any]:
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    answer_ids = answer_first_token_ids(tokenizer, answer)
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
    logits = outputs.logits[0, -1]
    log_probs = F.log_softmax(logits.float(), dim=-1)
    first_id = answer_ids[0]
    return {
        "first_answer_token_id": int(first_id),
        "first_answer_token": tokenizer.decode([first_id]),
        "first_answer_logprob": float(log_probs[first_id].item()),
        "prompt_tokens": int(inputs.input_ids.shape[1]),
        "hidden_states": outputs.hidden_states,
    }


def cosine_by_layer(a_states: Iterable[torch.Tensor], b_states: Iterable[torch.Tensor]) -> list[float]:
    values = []
    for a, b in zip(a_states, b_states):
        av = a[0, -1].float()
        bv = b[0, -1].float()
        values.append(float(F.cosine_similarity(av, bv, dim=0).item()))
    return values


@contextmanager
def patch_layer_final_token(layer: torch.nn.Module, donor_vec: torch.Tensor):
    def hook(_module: torch.nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
        if isinstance(output, tuple):
            hidden = output[0].clone()
            rest = output[1:]
            hidden[:, -1, :] = donor_vec.to(hidden.device, hidden.dtype)
            return (hidden, *rest)
        hidden = output.clone()
        hidden[:, -1, :] = donor_vec.to(hidden.device, hidden.dtype)
        return hidden

    handle = layer.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def patched_first_token_logprob(
    model: torch.nn.Module,
    tokenizer: Any,
    target_prompt: str,
    answer: str,
    donor_vec: torch.Tensor,
    layer: torch.nn.Module,
    device: str,
) -> float:
    inputs = tokenizer(target_prompt, return_tensors="pt").to(device)
    answer_id = answer_first_token_ids(tokenizer, answer)[0]
    with torch.no_grad(), patch_layer_final_token(layer, donor_vec):
        outputs = model(**inputs)
    log_probs = F.log_softmax(outputs.logits[0, -1].float(), dim=-1)
    return float(log_probs[answer_id].item())


def parse_layers(spec: str, n_layers: int) -> list[int]:
    if spec == "all":
        return list(range(n_layers))
    values = []
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        values.append(int(chunk))
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mgsm"))
    parser.add_argument("--languages", nargs="+", default=["sw", "bn", "de"])
    parser.add_argument("--n", type=int, default=40)
    parser.add_argument("--patch-layers", default="all")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--out", type=Path, default=Path("results/model_pilot.jsonl"))
    args = parser.parse_args()

    dtype = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[args.dtype]

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map=args.device if args.device == "auto" else None,
    )
    if args.device != "auto":
        model.to(args.device)
    model.eval()
    layers = get_layers(model)
    patch_layer_ids = parse_layers(args.patch_layers, len(layers))

    df = load_mgsm(args.data_dir, args.languages, args.n)
    wide = df.pivot_table(index="problem_id", columns="language", values=["question", "answer"], aggfunc="first")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for problem_id in tqdm(list(wide.index), desc="problems"):
            en_question = wide.loc[problem_id, ("question", "en")]
            answer = str(wide.loc[problem_id, ("answer", "en")]).strip()
            en_prompt = PROMPT_TEMPLATE.format(question=en_question)
            en_score = score_first_answer_token(model, tokenizer, en_prompt, answer, args.device)
            en_states = en_score.pop("hidden_states")

            wrong_problem_id = wide.index[(list(wide.index).index(problem_id) + 1) % len(wide.index)]
            wrong_question = wide.loc[wrong_problem_id, ("question", "en")]
            wrong_prompt = PROMPT_TEMPLATE.format(question=wrong_question)
            wrong_score = score_first_answer_token(model, tokenizer, wrong_prompt, answer, args.device)
            wrong_states = wrong_score.pop("hidden_states")

            for lang in args.languages:
                if ("question", lang) not in wide.columns:
                    continue
                target_question = wide.loc[problem_id, ("question", lang)]
                target_prompt = PROMPT_TEMPLATE.format(question=target_question)
                target_score = score_first_answer_token(model, tokenizer, target_prompt, answer, args.device)
                target_states = target_score.pop("hidden_states")
                cosines = cosine_by_layer(en_states, target_states)

                patch_results = []
                for layer_id in patch_layer_ids:
                    donor = en_states[layer_id + 1][0, -1].detach()
                    wrong_donor = wrong_states[layer_id + 1][0, -1].detach()
                    base_vec = target_states[layer_id + 1][0, -1].detach()
                    random_vec = torch.randn_like(base_vec)
                    random_vec = random_vec / random_vec.norm().clamp_min(1e-6)
                    random_vec = random_vec * donor.norm().clamp_min(1e-6)

                    same = patched_first_token_logprob(
                        model, tokenizer, target_prompt, answer, donor, layers[layer_id], args.device
                    )
                    wrong = patched_first_token_logprob(
                        model, tokenizer, target_prompt, answer, wrong_donor, layers[layer_id], args.device
                    )
                    random = patched_first_token_logprob(
                        model, tokenizer, target_prompt, answer, random_vec, layers[layer_id], args.device
                    )
                    patch_results.append(
                        {
                            "layer": layer_id,
                            "same_problem_logprob": same,
                            "wrong_problem_logprob": wrong,
                            "random_same_norm_logprob": random,
                        }
                    )

                row = {
                    "problem_id": int(problem_id),
                    "language": lang,
                    "answer": answer,
                    "english_prompt_tokens": en_score["prompt_tokens"],
                    "target_prompt_tokens": target_score["prompt_tokens"],
                    "english_first_answer_logprob": en_score["first_answer_logprob"],
                    "target_first_answer_logprob": target_score["first_answer_logprob"],
                    "first_answer_token": en_score["first_answer_token"],
                    "cosine_by_layer": cosines,
                    "patch_results": patch_results,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()

    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

