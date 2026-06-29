# Experiment Plan

## Research Claim Ladder

The original proposal is intentionally ambitious. This spike uses a claim ladder to avoid overstating early evidence.

1. **Dataset-level feasibility:** MGSM provides parallel English, Swahili, Bengali, and German problems with shared numeric targets. Hindi is not in MGSM, so Hindi requires a later dataset or translation protocol.
2. **Behavioral split:** For a chosen model, identify examples where English is correct and a target language is wrong under the same answer-only prompt.
3. **Representational divergence:** For those examples, test whether hidden-state distances show a reproducible layerwise concentration rather than uniform language separation.
4. **Causal recoverability:** At the answer-prefix position, patch English hidden states into target-language runs. The key metric is whether the correct-answer first-token probability improves more than wrong-problem and random same-norm controls.
5. **Suppression hypothesis:** Only if causal recoverability works, test whether SAE/direction features associated with English math runs are attenuated in the target-language failure.

This spike can support steps 1-4. It cannot honestly claim SAE-level syntax suppression without additional GPU runs and feature validation.

## Top Three Exploration Ideas

### 1. Layerwise Residual Divergence

Run parallel MGSM prompts through one model and collect hidden states at the final prompt token. Compare English to target-language states by layer using cosine distance and centered cosine distance. Analyze examples grouped as English-correct/target-correct and English-correct/target-failed.

Success criterion: target failures show a different layerwise divergence profile than target successes, not explained by prompt length alone.

Main controls:

- report token lengths by language;
- use the same answer-only prompt template;
- score numeric answer probabilities, not just generated text;
- compare high-resource German against lower-resource Swahili/Bengali.

### 2. Answer-Prefix Activation Patching

For each English-correct/target-failed pair, patch the English hidden state at one layer and the final prompt position into the target-language forward pass. Score the first token of the correct numeric answer.

Success criterion: correct-answer log-probability rises more under same-problem English patching than under wrong-problem English patching and random same-norm patching.

Main controls:

- wrong-problem English donor;
- random vector with matched norm;
- layer sweep, not only a hand-picked layer;
- no CoT in the first pass to avoid semantic step alignment confounds.

### 3. Geometry and SAE Follow-Up

Only after patching works, analyze number-only prompts and SAE feature activations. This avoids turning PCA pictures or SAE feature labels into the primary evidence.

Success criterion: quantitative geometry metrics or feature activations predict patch-recoverability on held-out examples.

Main controls:

- number-only prompts separated from word problems;
- label shuffling for geometry plots;
- operational feature labels such as "fires on addition prompts across languages" instead of anthropomorphic labels.

## Local vs GPU

Local CPU:

- download and inspect MGSM;
- plot length and target distributions;
- compile paper;
- run tiny-model smoke tests if a model is already cached.

GPU:

- Gemma/Qwen/Llama inference with hidden states;
- layerwise patch sweeps;
- SAE encoding;
- feature amplification interventions;
- cross-model replication.

## Minimum Honest Claim

If the GPU pilot succeeds:

> In a small controlled sample of parallel MGSM prompts for one open model, some non-English failures that are correct in English show localized internal states where English activation patching increases correct-answer probability more than matched controls, suggesting that at least some failures are not simple absence of task-relevant information.

If the GPU pilot fails:

> Under an answer-only, final-token patching protocol, we did not find evidence that English representations causally recover target-language MGSM failures in the tested model; stronger claims about syntax suppression should be deferred or reformulated.

