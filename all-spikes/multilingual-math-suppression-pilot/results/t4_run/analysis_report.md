# Kaggle T4 Run Analysis

## Run

- Platform: Kaggle GPU notebook
- Model: `Qwen/Qwen2.5-1.5B-Instruct`
- Problems: 40 MGSM problem IDs
- Languages: Swahili (`sw`), Bengali (`bn`), German (`de`)
- Layers patched: all 28 transformer layers, indexed 0-27
- Output rows: 120 language-problem rows
- Patch rows: 3,360 rows
- Errors: none

## Dataset and Tokenization

| Language | Mean target tokens | Mean target-English token delta | Mean min cosine |
|---|---:|---:|---:|
| Bengali | 251.70 | 178.18 | 0.7126 |
| German | 92.35 | 18.83 | 0.8528 |
| Swahili | 117.20 | 43.68 | 0.8599 |

Bengali is much longer under the Qwen tokenizer and has substantially lower English-target cosine similarity. Any Bengali result is therefore heavily confounded by tokenization and script differences.

## Patching Result

Primary control-adjusted metric:

```text
same_minus_wrong = same_problem_patch_gain - wrong_problem_patch_gain
```

| Language | Same patch gain | Wrong patch gain | Same minus wrong |
|---|---:|---:|---:|
| Bengali | -0.00656 | -0.00494 | -0.00162 |
| German | 0.01099 | 0.01104 | -0.00005 |
| Swahili | 0.00731 | 0.01123 | -0.00392 |

Problem-level bootstrap 95% intervals for same-minus-wrong:

| Language | Mean | 95% CI | Fraction of problems > 0 |
|---|---:|---:|---:|
| Bengali | -0.00162 | [-0.00706, 0.00313] | 0.525 |
| German | -0.00005 | [-0.00401, 0.00370] | 0.575 |
| Swahili | -0.00392 | [-0.01348, 0.00407] | 0.450 |

Layer 12 is the best overall layer by same-minus-wrong, but the effect is very small: mean 0.00135 log-probability units. This is not enough to support a bottleneck claim.

## Interpretation

This run is useful, but it is not positive evidence for the original suppression hypothesis. Same-problem English activation patching did not outperform wrong-problem English patching on average. German and Swahili had positive raw same-patch gains, but wrong-problem controls were equally strong or stronger. Bengali was negative on raw and control-adjusted metrics.

The correct claim after this run is:

> In Qwen2.5-1.5B-Instruct on a 40-problem MGSM pilot, final-token English activation patching does not show reliable same-problem specificity over wrong-problem controls, although layer 12 has a small exploratory positive signal.

This result does not falsify all internal-recovery hypotheses, because this run was not filtered to English-correct/target-failed examples and did not use generated exact-match behavior. It does falsify the strongest version of the claim under this simple answer-prefix patching protocol.

## Next Step

Run a behavioral filtering pass:

1. Generate answer-only outputs for all 250 MGSM examples.
2. Keep examples where English is correct and target language is wrong.
3. Rerun patching only on that filtered failure set.
4. Compare same-problem, wrong-problem, and same-answer controls.

