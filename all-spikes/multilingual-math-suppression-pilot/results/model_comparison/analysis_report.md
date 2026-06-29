# Qwen vs Gemma Comparison

## Completed Runs

| Model | Platform | Problems | Languages | Layers | Status |
|---|---|---:|---|---:|---|
| Qwen/Qwen2.5-1.5B-Instruct | Kaggle T4 | 40 | sw, bn, de | 28 | complete |
| google/gemma-2-2b-it | Kaggle T4 | 40 | sw, bn, de | 26 | complete |
| meta-llama/Llama-3.1-8B | Kaggle T4 | intended 40 | sw, bn, de | 32 | failed during load: CUDA OOM |

## Main Control-Adjusted Result

Metric:

```text
same_minus_wrong = same_problem_patch_gain - wrong_problem_patch_gain
```

| Model | Language | Same patch | Wrong patch | Same minus wrong |
|---|---|---:|---:|---:|
| Qwen2.5-1.5B-Instruct | Bengali | -0.00656 | -0.00494 | -0.00162 |
| Qwen2.5-1.5B-Instruct | German | 0.01099 | 0.01104 | -0.00005 |
| Qwen2.5-1.5B-Instruct | Swahili | 0.00731 | 0.01123 | -0.00392 |
| Gemma-2-2B-IT | Bengali | -0.01647 | -0.01434 | -0.00214 |
| Gemma-2-2B-IT | German | -0.01783 | -0.01745 | -0.00038 |
| Gemma-2-2B-IT | Swahili | -0.03428 | -0.03210 | -0.00219 |

## Interpretation

Both completed models are negative for the simple unfiltered answer-prefix patching hypothesis. Same-problem English patches do not beat wrong-problem English patches on average. This remains true even though random same-norm vectors strongly damage answer probability, showing that the intervention site is causally sensitive.

The result does not rule out internal recoverability in the original intended setting because these runs were not filtered to English-correct/target-failed examples. The next experiment should perform behavioral filtering first, then rerun patching only on failures.

## Llama Status

Llama-3.1-8B did not run on Kaggle T4. It failed during model loading with CUDA out-of-memory after Gemma had completed. This should be moved to a larger GPU rather than treated as an experimental result.

