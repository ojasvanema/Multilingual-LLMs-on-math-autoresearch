# Kaggle Behavioral-Filtered Patching Instructions

Use:

```text
notebooks/kaggle_behavioral_filter_patching_notebook.py
```

## What It Does

1. Generates answer-only outputs for all 250 MGSM problems in English, Swahili, Bengali, and German.
2. Extracts numeric answers.
3. Keeps only `English-correct / target-language-wrong` pairs.
4. Runs activation patching only on those filtered failures.
5. Adds the previous controls:
   - same-problem English donor
   - wrong-problem English donor
   - random same-norm donor
6. Adds a stronger control when available:
   - same-answer different-problem English donor

## Important Extraction Note

Use the latest notebook version. The answer extractor uses the first number in the generated continuation, because these models often output:

```text
<answer>

Explanation...
```

Using the last number in the continuation is wrong for this prompt because explanation text can contain unrelated numbers.

## Output

The notebook writes:

```text
/kaggle/working/mgsm_behavior_filter_outputs.zip
```

Download that zip and put it in the workspace root. I will parse it locally.

## Config

Default:

```python
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_LABEL = "qwen25_1p5b_instruct"
N_BEHAVIOR_PROBLEMS = 250
MAX_FAILURES_PER_LANGUAGE = None
PATCH_LAYERS = "all"
```

For Gemma:

```python
MODEL_NAME = "google/gemma-2-2b-it"
MODEL_LABEL = "gemma2_2b_it"
```

Gemma requires a Kaggle secret named `HF_TOKEN`.

## If It Is Too Slow

The generation stage should be manageable. The patching stage depends on how many filtered failures the model has.

For a bounded first pass:

```python
MAX_FAILURES_PER_LANGUAGE = 40
```

For a smoke test:

```python
MAX_FAILURES_PER_LANGUAGE = 10
PATCH_LAYERS = "middle"
```
