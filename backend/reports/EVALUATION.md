# Evaluation report - model 1.0.0

Trained at 2026-08-28T06:43:22Z (UTC).

Thresholds were tuned on out-of-fold predictions of the training images only; both test sets are unseen.

## heldout_images (1140 samples)

* Macro F1: **0.861**, macro ROC-AUC: **0.968**, exact-match (all 7 flags): 0.746
* Quality score MAE: **11.42**, RMSE 15.81, Pearson r 0.875
* Quality label accuracy (ACCEPTABLE / DEGRADED / DEFECTIVE): **0.759**

| issue | n+ | precision | recall | F1 | ROC-AUC | AP | Brier | ECE | recall low/med/high | severity MAE |
|---|---|---|---|---|---|---|---|---|---|---|
| blur | 185 | 0.957 | 0.838 | 0.893 | 0.990 | 0.963 | 0.027 | 0.016 | 0.74/0.87/0.88 | 0.183 |
| underexposure | 161 | 0.891 | 0.913 | 0.902 | 0.992 | 0.969 | 0.023 | 0.026 | 0.68/0.97/0.98 | 0.084 |
| overexposure | 137 | 0.983 | 0.869 | 0.922 | 0.997 | 0.983 | 0.012 | 0.012 | 0.69/0.97/0.98 | 0.120 |
| noise | 193 | 0.989 | 0.969 | 0.979 | 1.000 | 1.000 | 0.004 | 0.006 | 0.92/0.99/1.00 | 0.051 |
| low_contrast | 159 | 0.822 | 0.786 | 0.804 | 0.955 | 0.883 | 0.040 | 0.024 | 0.43/0.86/0.97 | 0.099 |
| corruption | 202 | 0.989 | 0.871 | 0.926 | 0.992 | 0.980 | 0.016 | 0.013 | 0.84/0.86/0.91 | 0.122 |
| visual_defect | 193 | 0.648 | 0.554 | 0.598 | 0.850 | 0.702 | 0.086 | 0.031 | 0.35/0.60/0.70 | 0.164 |

Label confusion matrix (rows = truth, cols = prediction; order ACCEPTABLE, DEGRADED, DEFECTIVE):

| | ACCEPTABLE | DEGRADED | DEFECTIVE |
|---|---|---|---|
| ACCEPTABLE | 332 | 88 | 10 |
| DEGRADED | 24 | 200 | 82 |
| DEFECTIVE | 2 | 69 | 333 |

Recall per degradation sub-kind:

* **blur**: defocus 0.81 (n=32), gaussian 0.87 (n=98), motion 0.80 (n=55)
* **underexposure**: default 0.91 (n=161)
* **overexposure**: default 0.87 (n=137)
* **noise**: gaussian 0.97 (n=65), gaussian_color 0.93 (n=43), poisson 1.00 (n=42), salt_pepper 0.98 (n=43)
* **low_contrast**: default 0.79 (n=159)
* **corruption**: blocks 1.00 (n=58), jpeg 1.00 (n=58), partial_decode 0.88 (n=26), posterize 0.78 (n=37), row_shift 0.35 (n=23)
* **visual_defect**: dead_pixels 0.62 (n=34), occlusion 0.73 (n=48), scratches 0.48 (n=42), spots 0.63 (n=38), stain 0.23 (n=31)

Largest score errors (failure cases):

* `sipi_7_1_09.jpg` true 10.5 / pred 78.6 - true issues {'corruption': 0.99} - predicted {}
* `sipi_5_3_01.jpg` true 100.0 / pred 35.7 - true issues {} - predicted {'visual_defect': 0.49}
* `sipi_5_3_01.jpg` true 100.0 / pred 36.5 - true issues {} - predicted {'visual_defect': 0.69}
* `sipi_5_3_01.jpg` true 100.0 / pred 37.4 - true issues {} - predicted {'visual_defect': 0.54}
* `sipi_5_3_01.jpg` true 100.0 / pred 38.0 - true issues {} - predicted {'visual_defect': 0.48}
* `sipi_5_3_01.jpg` true 100.0 / pred 38.6 - true issues {} - predicted {'visual_defect': 0.69}
* `sipi_5_3_01.jpg` true 100.0 / pred 39.2 - true issues {} - predicted {'visual_defect': 0.48}
* `sipi_5_3_01.jpg` true 100.0 / pred 39.9 - true issues {} - predicted {'visual_defect': 0.69}

## skimage_out_of_domain (840 samples)

* Macro F1: **0.761**, macro ROC-AUC: **0.942**, exact-match (all 7 flags): 0.518
* Quality score MAE: **19.06**, RMSE 26.08, Pearson r 0.681
* Quality label accuracy (ACCEPTABLE / DEGRADED / DEFECTIVE): **0.598**

| issue | n+ | precision | recall | F1 | ROC-AUC | AP | Brier | ECE | recall low/med/high | severity MAE |
|---|---|---|---|---|---|---|---|---|---|---|
| blur | 138 | 0.575 | 0.862 | 0.690 | 0.947 | 0.747 | 0.094 | 0.091 | 0.81/0.86/0.90 | 0.170 |
| underexposure | 135 | 0.553 | 0.852 | 0.671 | 0.944 | 0.799 | 0.095 | 0.092 | 0.68/0.90/0.97 | 0.149 |
| overexposure | 110 | 1.000 | 0.791 | 0.883 | 0.988 | 0.954 | 0.023 | 0.021 | 0.31/0.88/1.00 | 0.123 |
| noise | 119 | 0.992 | 1.000 | 0.996 | 1.000 | 1.000 | 0.002 | 0.008 | 1.00/1.00/1.00 | 0.062 |
| low_contrast | 139 | 0.673 | 0.770 | 0.718 | 0.930 | 0.759 | 0.075 | 0.039 | 0.44/0.85/0.91 | 0.121 |
| corruption | 142 | 0.939 | 0.873 | 0.905 | 0.983 | 0.950 | 0.027 | 0.010 | 0.80/0.87/0.97 | 0.122 |
| visual_defect | 119 | 0.408 | 0.538 | 0.464 | 0.801 | 0.542 | 0.104 | 0.074 | 0.47/0.43/0.67 | 0.205 |

Label confusion matrix (rows = truth, cols = prediction; order ACCEPTABLE, DEGRADED, DEFECTIVE):

| | ACCEPTABLE | DEGRADED | DEFECTIVE |
|---|---|---|---|
| ACCEPTABLE | 135 | 108 | 67 |
| DEGRADED | 12 | 107 | 103 |
| DEFECTIVE | 1 | 47 | 260 |

Recall per degradation sub-kind:

* **blur**: defocus 0.81 (n=26), gaussian 0.90 (n=68), motion 0.84 (n=44)
* **underexposure**: default 0.85 (n=135)
* **overexposure**: default 0.79 (n=110)
* **noise**: gaussian 1.00 (n=54), gaussian_color 1.00 (n=22), poisson 1.00 (n=26), salt_pepper 1.00 (n=17)
* **low_contrast**: default 0.77 (n=139)
* **corruption**: blocks 1.00 (n=35), jpeg 1.00 (n=39), partial_decode 0.96 (n=24), posterize 0.94 (n=18), row_shift 0.38 (n=26)
* **visual_defect**: dead_pixels 0.75 (n=16), occlusion 0.80 (n=20), scratches 0.36 (n=36), spots 0.61 (n=33), stain 0.21 (n=14)

Largest score errors (failure cases):

* `cell.jpg` true 100.0 / pred 16.6 - true issues {} - predicted {'blur': 0.98, 'underexposure': 0.79, 'low_contrast': 0.83}
* `cell.jpg` true 100.0 / pred 19.2 - true issues {} - predicted {'blur': 0.95, 'underexposure': 0.87, 'low_contrast': 0.87}
* `cell.jpg` true 100.0 / pred 20.6 - true issues {} - predicted {'blur': 0.97, 'underexposure': 0.84, 'low_contrast': 0.6}
* `cell.jpg` true 100.0 / pred 21.7 - true issues {} - predicted {'blur': 0.98}
* `cell.jpg` true 100.0 / pred 22.2 - true issues {} - predicted {'blur': 0.98, 'underexposure': 0.88}
* `cell.jpg` true 100.0 / pred 25.2 - true issues {} - predicted {'blur': 0.99}
* `cell.jpg` true 100.0 / pred 26.3 - true issues {} - predicted {'blur': 0.98, 'underexposure': 0.64}
* `cell.jpg` true 100.0 / pred 26.5 - true issues {} - predicted {'blur': 0.96, 'underexposure': 0.88}

## Top features per issue (permutation importance, ROC-AUC drop on held-out Kodak)

* **blur**: reblur_ratio (0.034), fft_hf_ratio (0.009), outlier_pixel_frac (0.007), noise_to_signal (0.005), residual_tile_ratio (0.003), largest_outlier_blob_frac (0.003)
* **underexposure**: brightness_p99 (0.007), brightness_mean (0.006), brightness_p95 (0.006), dark_frac (0.004), lab_b_mean (0.003), bright_frac (0.003)
* **overexposure**: bright_tile_frac (0.004), brightness_p99 (0.003), clip_high_frac (0.002), extreme_blob_area_frac (0.001), brightness_median (0.001), chroma_noise_std (0.001)
* **noise**: noise_sigma_immerkaer (0.007), noise_to_signal (0.002), blockiness (0.002), fft_hf_ratio (0.000), reblur_ratio (0.000), chroma_noise_std (0.000)
* **low_contrast**: lab_b_mean (0.017), saturation_mean (0.007), brightness_mean (0.006), fft_hf_ratio (0.006), lab_a_mean (0.005), extreme_blob_area_frac (0.005)
* **corruption**: blockiness (0.051), row_jump_max (0.050), chroma_noise_std (0.030), flat_rect_count (0.027), unique_levels_frac (0.004), hist_entropy (0.004)
* **visual_defect**: zero_frac (0.076), flat_rect_area_frac (0.068), thin_line_longest_frac (0.038), impulse_frac (0.012), extreme_blob_area_frac (0.010), dark_frac (0.010)
