# Corrected Behavioral-Filtered Qwen Run

Model: Qwen/Qwen2.5-1.5B-Instruct

Extractor: first generated number for prediction; Decimal numeric equality for correctness.

Behavior generation covered all 250 MGSM problems in English, Swahili, Bengali, and German. It found 39 English-correct / target-language-wrong pairs. Patching completed with 0 errors.

## Accuracy

| language   |   rows |   accuracy |
|:-----------|-------:|-----------:|
| bn         |    250 |      0.048 |
| de         |    250 |      0.072 |
| en         |    250 |      0.076 |
| sw         |    250 |      0.02  |

## Filtered pairs

| language   |   filtered_pairs |
|:-----------|-----------------:|
| bn         |               13 |
| de         |               10 |
| sw         |               16 |

## Main patching result

| language   |   pairs |   mean_same |   mean_wrong |   mean_same_answer |   mean_random |   mean_same_minus_wrong |   mean_same_minus_same_answer |   mean_same_minus_random |
|:-----------|--------:|------------:|-------------:|-------------------:|--------------:|------------------------:|------------------------------:|-------------------------:|
| bn         |      13 | -0.00319008 |  -0.00315811 |        -0.00100829 |      -5.76607 |            -3.19668e-05 |                  -0.00207366  |                  5.76288 |
| de         |      10 |  0.0115316  |   0.013369   |         0.0170752  |      -6.00627 |            -0.00183738  |                  -0.00490062  |                  6.0178  |
| sw         |      16 |  0.00775015 |   0.0112608  |         0.00835489 |      -5.9496  |            -0.00351066  |                  -0.000873332 |                  5.95735 |

## Interpretation

The corrected filtered run remains negative or near-zero. Same-problem English patching does not beat wrong-problem English patching in any meaningful way: Bengali -0.00003, German -0.00184, Swahili -0.00351. Same-answer different-problem controls are also stronger than same-problem patches in all languages. This does not support the suppression/recoverability hypothesis for Qwen under this protocol.
