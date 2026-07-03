# Behavioral-Filtered Gemma Run

Model: google/gemma-2-2b-it

Behavior generation covered all 250 MGSM problems in English, Swahili, Bengali, and German. It found 29 English-correct / target-language-wrong pairs. Patching completed with 0 errors.

## Accuracy and empty generations

| language   |   rows |   accuracy |   empty_text_rate |
|:-----------|-------:|-----------:|------------------:|
| bn         |    250 |      0.012 |             0.924 |
| de         |    250 |      0.02  |             0.776 |
| en         |    250 |      0.048 |             0.752 |
| sw         |    250 |      0.02  |             0.64  |

## Filtered pairs

| language   |   filtered_pairs |
|:-----------|-----------------:|
| bn         |               11 |
| de         |                8 |
| sw         |               10 |

## Main patching result

| language   |   pairs |   mean_same |   mean_wrong |   mean_same_answer |   mean_random |   mean_same_minus_wrong |   mean_same_minus_same_answer |   mean_same_minus_random |
|:-----------|--------:|------------:|-------------:|-------------------:|--------------:|------------------------:|------------------------------:|-------------------------:|
| bn         |      11 |  0.0244492  |   0.0132396  |         -0.0300694 |      -5.50087 |              0.0112096  |                     0.0545186 |                  5.52532 |
| de         |       8 | -0.00157465 |  -0.00531964 |         -0.0390672 |      -5.04478 |              0.00374499 |                     0.0374926 |                  5.0432  |
| sw         |      10 | -0.00921154 |  -0.0158905  |         -0.0505382 |      -5.47722 |              0.00667895 |                     0.0413266 |                  5.46801 |

## Interpretation

Gemma shows a positive same-problem advantage over wrong-problem controls in all three languages: Bengali +0.01121, German +0.00374, Swahili +0.00668. It also beats the same-answer different-problem donor by larger margins. However, the behavioral baseline is very weak: English accuracy is 4.8% and many generations are empty. This makes the result promising but not yet decisive; it should be rerun with a prompt that produces more reliable English behavior.
