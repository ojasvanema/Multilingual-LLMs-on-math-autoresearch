# Behavioral-Filtered Qwen Run

Model: Qwen/Qwen2.5-1.5B-Instruct

Behavior generation covered all 250 MGSM problems in English, Swahili, Bengali, and German. It found 39 English-correct / target-language-wrong pairs. Patching completed with 0 errors.

## Accuracy

| language   |   rows |   accuracy |
|:-----------|-------:|-----------:|
| bn         |    250 |      0.028 |
| de         |    250 |      0.04  |
| en         |    250 |      0.06  |
| sw         |    250 |      0.004 |

## Filtered pairs

| language   |   filtered_pairs |
|:-----------|-----------------:|
| bn         |               13 |
| de         |               11 |
| sw         |               15 |

## Main patching result

| language   |   pairs |   mean_same |   mean_wrong |   mean_same_answer |   mean_random |   mean_same_minus_wrong |   mean_same_minus_same_answer |   mean_same_minus_random |
|:-----------|--------:|------------:|-------------:|-------------------:|--------------:|------------------------:|------------------------------:|-------------------------:|
| bn         |      13 | -0.00326363 |  -0.00351995 |        -0.00149436 |      -5.47587 |             0.000256325 |                   -0.00166726 |                  5.47261 |
| de         |      11 |  0.0103298  |   0.0111924  |         0.0120271  |      -6.10129 |            -0.000862588 |                   -0.00123874 |                  6.11162 |
| sw         |      15 |  0.00384182 |   0.0183898  |         0.0180341  |      -6.18238 |            -0.014548    |                   -0.0147593  |                  6.18622 |

## Interpretation

The filtered run gives a mixed but mostly negative result. Bengali has a tiny positive same-problem advantage over the wrong-problem donor (+0.00026), German is slightly negative (-0.00086), and Swahili is substantially negative (-0.01455). The stronger same-answer different-problem control beats the same-problem patch in all three languages. This does not support the original suppression hypothesis yet.
