# Kaggle Run Instructions

Use `kaggle_activation_patching_notebook.py` as notebook cells.

## First Smoke Test

1. Create a Kaggle notebook.
2. Turn on `Settings -> Accelerator -> GPU`.
3. Turn on internet.
4. Paste `notebooks/kaggle_activation_patching_notebook.py` into cells, or upload it and run it as a script.
5. Keep the defaults:
   - `MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"`
   - `N_PROBLEMS = 12`
   - `PATCH_LAYERS = "middle"`
   - `DTYPE = "float16"`

## If Kaggle Gives You a Tesla P100

Your failed run used:

```text
gpu: Tesla P100-PCIE-16GB
cuda capability: (6, 0)
torch: 2.10.0+cu128
```

That combination cannot run CUDA kernels because the installed PyTorch CUDA 12.8 wheel supports only `sm_70+`, while the P100 is `sm_60`. The dataset/model download can still work, but the first model forward pass fails with:

```text
CUDA error: no kernel image is available for execution on the device
```

Fix option A, easiest: switch Kaggle accelerator/session until it gives a T4 or newer GPU.

Fix option B, use P100: add this as the first Kaggle cell, run it, restart the notebook runtime, then run the experiment notebook again:

```python
!pip install -q --force-reinstall torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu126
```

After restart, the top of the notebook should no longer show `torch: ...+cu128`.

This should produce:

- `/kaggle/working/mgsm_patch_outputs/results/model_pilot.jsonl`
- `/kaggle/working/mgsm_patch_outputs/results/model_pilot_summary.csv`
- `/kaggle/working/mgsm_patch_outputs/results/model_pilot_patch_gains.csv`
- `/kaggle/working/mgsm_patch_outputs/figures/patch_gain_by_layer.png`
- `/kaggle/working/mgsm_patch_outputs.zip`

Download the zip from the Kaggle output panel.

## Actual First Pilot

After the smoke test works, change:

```python
N_PROBLEMS = 40
PATCH_LAYERS = "all"
```

If it is too slow, use:

```python
PATCH_LAYERS = "middle"
```

and then run all layers only after the middle-layer result looks nontrivial.

## Model Choices

Start with:

```python
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
```

Then try:

```python
MODEL_NAME = "Qwen/Qwen2.5-Math-1.5B-Instruct"
```

Use Gemma only if the Kaggle notebook has Hugging Face access configured:

```python
MODEL_NAME = "google/gemma-2-2b-it"
```

Do not start with 7B/8B models. They may run out of memory or take too long on Kaggle unless the session has enough GPU memory and the script is modified for quantization.

## Bringing Results Back Here

Download `mgsm_patch_outputs.zip` from Kaggle, unzip it into:

```text
autovoila/all-spikes/multilingual-math-suppression-pilot/kaggle_runs/<run_name>/
```

Then run locally:

```powershell
python src/summarize_model_pilot.py --input kaggle_runs/<run_name>/results/model_pilot.jsonl --out-dir results/<run_name> --fig-dir figures/<run_name>
```
