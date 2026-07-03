# Multilingual Math Suppression Pilot

This spike narrows the original research question into a falsifiable first pass:

> In one open language model, do some target-language MGSM failures that are correct in English show a localized internal state where English activation patching raises the correct-answer probability more than matched controls?

The full RQ proposes SAE-level syntax suppression and geometric collapse. Those are not claimed here until the pilot produces patch-recovery evidence.

## Local Environment

Observed machine:

- CPU: AMD Ryzen 7 5800HS, 8 cores / 16 logical processors
- RAM: 16 GB
- GPU: no NVIDIA GPU visible through `nvidia-smi`
- Python: 3.12.3
- LaTeX: MiKTeX `pdflatex` available

Local work should cover dataset download, dataset inspection, token/length audits, plotting, and paper compilation. Model inference, activation sweeps, and causal patching for 2B-9B models should run on Kaggle or LightningAI GPU.

## Directory Layout

- `src/download_mgsm.py`: downloads MGSM TSVs from the Google Research URL-NLP repository.
- `src/inspect_mgsm.py`: creates a local audit table and figures.
- `src/run_model_pilot.py`: GPU-oriented script for model scoring, hidden-state divergence, and answer-prefix activation patching.
- `notebooks/kaggle_activation_patching_notebook.py`: all-in-one Kaggle notebook/script version. Use this first for GPU runs.
- `notebooks/KAGGLE_INSTRUCTIONS.md`: exact Kaggle workflow and output-transfer instructions.
- `notebooks/kaggle_multimodel_activation_patching_notebook.py`: Kaggle notebook for gated Gemma 2 and Llama 3.1 runs using an HF token from Kaggle secrets.
- `notebooks/KAGGLE_MULTIMODEL_INSTRUCTIONS.md`: exact instructions for the gated multi-model run.
- `notebooks/kaggle_behavioral_filter_patching_notebook.py`: next-step Kaggle notebook that generates all MGSM answers, filters English-correct/target-wrong pairs, then patches only those failures.
- `notebooks/KAGGLE_BEHAVIOR_FILTER_INSTRUCTIONS.md`: instructions for the behavioral-filtered run.
- `experiment_plan.md`: scoped experiments, controls, and success criteria.
- `progress_log.md`: running log of assumptions, results, and surprises.
- `paper/main.tex`: CAISc-format draft.

## Local Commands

From this directory:

```powershell
python src/download_mgsm.py --out data/mgsm --languages en sw bn de
python src/inspect_mgsm.py --data-dir data/mgsm --out-dir results --fig-dir figures --languages en sw bn de
```

Compile the paper from `paper/`:

```powershell
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

## Kaggle GPU Workflow

Use [notebooks/kaggle_activation_patching_notebook.py](notebooks/kaggle_activation_patching_notebook.py) on Kaggle. It is self-contained and writes all outputs to:

```text
/kaggle/working/mgsm_patch_outputs/
```

Start with the default smoke-test config:

```python
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
N_PROBLEMS = 12
PATCH_LAYERS = "middle"
DTYPE = "float16"
```

Then change to the actual first pilot:

```python
N_PROBLEMS = 40
PATCH_LAYERS = "all"
```

The notebook creates `/kaggle/working/mgsm_patch_outputs.zip`. Download that file and unzip it into:

```text
kaggle_runs/<run_name>/
```

Then summarize locally:

```powershell
python src/summarize_model_pilot.py --input kaggle_runs/<run_name>/results/model_pilot.jsonl --out-dir results/<run_name> --fig-dir figures/<run_name>
```

## Gated Gemma 2 / Llama 3.1 Workflow

Use [notebooks/kaggle_multimodel_activation_patching_notebook.py](notebooks/kaggle_multimodel_activation_patching_notebook.py). In Kaggle, add a secret named `HF_TOKEN`; do not hard-code the token into notebook source.

Default gated runs:

```python
google/gemma-2-2b-it
meta-llama/Llama-3.1-8B
```

The Llama run uses 4-bit loading because 8B fp16 is too large for a typical Kaggle T4. Output is zipped to:

```text
/kaggle/working/mgsm_patch_outputs_multi.zip
```

SAE note: Gemma Scope is available for Gemma 2, including 2B/9B base model SAEs and selected 9B IT residual SAEs. Llama Scope is available for Llama-3.1-8B base. For exact SAE follow-up, prefer base models even if instruction-tuned models are easier for answer-only behavior.

## Behavioral-Filtered Workflow

Use [notebooks/kaggle_behavioral_filter_patching_notebook.py](notebooks/kaggle_behavioral_filter_patching_notebook.py). It first generates answer-only outputs for all 250 MGSM examples, identifies `English-correct / target-wrong` pairs, and then reruns patching only on those filtered failures.

Default model:

```python
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_LABEL = "qwen25_1p5b_instruct"
MAX_FAILURES_PER_LANGUAGE = None
PATCH_LAYERS = "all"
```

If patching is too slow, use:

```python
MAX_FAILURES_PER_LANGUAGE = 40
```

Output:

```text
/kaggle/working/mgsm_behavior_filter_outputs.zip
```

## CLI GPU Command

The CLI script is useful outside notebooks or after the Kaggle workflow is stable:

```bash
python src/run_model_pilot.py \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --data-dir data/mgsm \
  --languages sw bn de \
  --n 40 \
  --patch-layers all \
  --device cuda \
  --dtype float16 \
  --out results/qwen25_1p5b_pilot.jsonl
```

## Requirements

Minimal local requirements are already present on this machine, but the reproducible environment is:

```powershell
python -m pip install -r requirements.txt
```

GPU extras for quantized models may require Linux:

```bash
pip install bitsandbytes accelerate
```
