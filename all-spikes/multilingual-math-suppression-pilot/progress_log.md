# Progress Log

## 2026-06-26

- Read `voila.md`, `research-philosophy.md`, and `RQ.md`.
- Inferred default time budget of two hours because no explicit time budget was provided.
- Checked local resources: 16 GB RAM, Ryzen 7 5800HS CPU, no visible NVIDIA GPU, Python 3.12.3, MiKTeX `pdflatex`.
- Scoped the project down from the full SAE/geometric suppression thesis to a falsifiable pilot around MGSM dataset audit, layerwise divergence, and answer-prefix activation patching.
- Critical dataset note: MGSM contains English plus Spanish, French, German, Russian, Chinese, Japanese, Thai, Swahili, Bengali, and Telugu. It does not contain Hindi, so Hindi-specific claims need a later dataset or translation protocol.
- Received skeptical sub-agent feedback. Main recommendation: do not claim syntax suppression in a two-hour pilot; first test whether patch recovery beats controls on a small audited set.

## Current Status

- Created `all-spikes/multilingual-math-suppression-pilot/` with code, data, results, figures, and paper artifacts.
- Downloaded MGSM locally for English, Swahili, Bengali, and German: 250 rows per language, 1,000 normalized rows total.
- Ran the local audit. Results: zero final-answer mismatches versus English for Swahili, Bengali, and German; mean character lengths are 240.7 for English, 265.5 for Swahili, 241.3 for Bengali, and 270.9 for German.
- Generated `figures/question_length_by_language.png` and `figures/rough_words_by_language.png`.
- Added GPU-ready hidden-state divergence and answer-prefix patching code in `src/run_model_pilot.py`, plus `src/summarize_model_pilot.py`.
- Added Kaggle-first notebook code in `notebooks/kaggle_activation_patching_notebook.py`. It downloads MGSM, runs the GPU pilot, writes JSONL/CSV/PNG outputs under `/kaggle/working/mgsm_patch_outputs/`, and zips them for download.
- Compiled `paper/main.pdf` successfully with resolved citations and references.
- User ran the Kaggle GPU notebook and returned `mgsm_patch_outputs.zip`.
- Parsed the T4 run locally under `kaggle_runs/t4_run/` and summarized it under `results/t4_run/` and `figures/t4_run/`.
- Kaggle run details: Qwen/Qwen2.5-1.5B-Instruct, 40 MGSM problems, Swahili/Bengali/German, all 28 layers, 120 language-problem rows, 3,360 patch rows, no errors.
- Main finding: same-problem English patching did not beat wrong-problem English patching on average. Same-minus-wrong gains were Bengali -0.00162, German -0.00005, Swahili -0.00392. This is a negative result for the simple answer-prefix patching protocol.
- Updated `paper/main.tex` to report the negative GPU result and avoid syntax-suppression overclaims.
- Confirmed SAE availability for follow-up: Gemma Scope supports Gemma 2 SAEs; Llama Scope supports Llama-3.1-8B base SAEs.
- Added `notebooks/kaggle_multimodel_activation_patching_notebook.py` for gated Gemma 2 and Llama 3.1 activation-patching runs. It reads `HF_TOKEN` from Kaggle secrets/environment, logs into Hugging Face, runs separate model folders, and creates `/kaggle/working/mgsm_patch_outputs_multi.zip`.
- User ran the multi-model notebook and returned `mgsm_patch_outputs_multi.zip`.
- Parsed the completed Gemma run under `kaggle_runs/multimodel_t4/`; Gemma-2-2B-IT completed 40 problems across all 26 layers with no errors. Llama-3.1-8B did not produce outputs because it OOMed during model loading on T4.
- Gemma result is also negative for unfiltered answer-prefix patching: same-minus-wrong gains were Bengali -0.00214, German -0.00038, Swahili -0.00219.
- Added Qwen/Gemma comparison outputs under `results/model_comparison/` and `figures/model_comparison/`, and updated the paper to report both completed GPU models.
- Added `notebooks/kaggle_behavioral_filter_patching_notebook.py` to implement the next critical experiment: generate answer-only outputs for all 250 MGSM problems, filter `English-correct / target-wrong` pairs, then rerun patching only on those failures.
- Behavioral-filter notebook includes numeric answer extraction with Unicode digit normalization, exact numeric comparison with `Decimal`, wrong-problem/random controls, and a same-answer different-problem donor when available.
- User ran the first behavioral-filter Qwen notebook. It completed with 39 filtered pairs and zero patching errors, but inspection showed the extractor used the last generated number; Qwen often emits the answer first and then explanation text, making the filter unreliable. Patched the notebook to extract the first generated number instead and added visible Kaggle heartbeat logs.
- User reran the corrected behavioral-filter Qwen notebook and returned `mgsm_behavior_filter_outputs.zip`. Corrected run covered 1000 prompts, found 39 English-correct/target-wrong pairs, patched all 28 layers, and had zero patch errors.
- Corrected behavioral-filter result: Qwen answer-only accuracies were English 7.6%, Bengali 4.8%, German 7.2%, Swahili 2.0%. Filtered same-minus-wrong gains were Bengali -0.00003, German -0.00184, Swahili -0.00351. Same-answer different-problem controls also beat same-problem patches in all three languages.
- Added corrected behavioral-filter outputs under `results/behavior_filter_qwen_corrected/` and `figures/behavior_filter_qwen_corrected/`, and updated `paper/main.tex`.
- User ran the same behavioral-filter notebook for Gemma and returned `mgsm_behavior_filter_outputs_gemma.zip`.
- Parsed the Gemma behavioral-filter run under `kaggle_runs/behavior_filter_gemma/` and summarized it under `results/behavior_filter_gemma/` and `figures/behavior_filter_gemma/`.
- Gemma behavior baseline was very weak: English accuracy 4.8%, Bengali 1.2%, German 2.0%, Swahili 2.0%, with empty-generation rates of 75.2%, 92.4%, 77.6%, and 64.0% respectively.
- Gemma produced 29 English-correct/target-wrong filtered pairs: Bengali 11, German 8, Swahili 10. Patching completed with zero errors.
- Gemma filtered patching produced the first positive signal: same-minus-wrong gains were Bengali +0.01121, German +0.00374, Swahili +0.00668; same-minus-same-answer gains were Bengali +0.05452, German +0.03749, Swahili +0.04133. This is promising but not decisive because the filtered set is small and the behavior baseline is poor.
