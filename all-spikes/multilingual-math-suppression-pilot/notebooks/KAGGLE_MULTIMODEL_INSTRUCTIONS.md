# Kaggle Multi-Model Run Instructions

Use:

```text
notebooks/kaggle_multimodel_activation_patching_notebook.py
```

## Hugging Face Token

Do not paste the token into the notebook source. In Kaggle:

1. Open `Add-ons -> Secrets`.
2. Add a secret named `HF_TOKEN`.
3. Paste your Hugging Face token there.
4. Enable the secret for the notebook.

The notebook reads `HF_TOKEN` and calls `huggingface_hub.login`.

Because the token was pasted into chat, rotate it later in Hugging Face settings if this project will be shared.

## Models

The notebook now defaults to Gemma 2 only on Kaggle T4:

```python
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
```

This matches the previous experiment setup for Gemma: 40 problems, Swahili/Bengali/German, all layers.

## Llama 3.1

Llama 3.1 8B base OOMed on one Kaggle T4 run while loading, even with 4-bit enabled. This is not a code-result failure; it means the T4 memory budget is too tight for this model plus the activation-patching workflow.

For a tiny smoke test, uncomment the Llama config and use:

```python
"n_problems": 12,
"patch_layers": "middle",
```

For the actual Llama 3.1 run, use a larger GPU such as A100/L4/L40S/LightningAI. Keep:

```python
"n_problems": 40,
"patch_layers": "all",
```

## If a Run Crashes Before Zip Creation

If Gemma finished but Llama crashed before the final zip cell, run this rescue cell immediately in Kaggle:

```python
import shutil
from pathlib import Path

BASE_DIR = Path("/kaggle/working/mgsm_patch_outputs_multi")
zip_path = shutil.make_archive(str(BASE_DIR), "zip", root_dir=BASE_DIR)
print(zip_path)
```

Then download:

```text
/kaggle/working/mgsm_patch_outputs_multi.zip
```

## Output

The notebook writes:

```text
/kaggle/working/mgsm_patch_outputs_multi.zip
```

Each model has its own folder:

```text
runs/gemma2_2b_it/results/model_pilot.jsonl
runs/llama31_8b_base_4bit/results/model_pilot.jsonl
```

Download the zip and put it in the workspace root. I will parse it locally the same way as the Qwen run.
