# Experiment Log
**Project:** Robust Document Image Enhancement and Restoration System  
**Course:** Digital Image Processing

This log summarizes the five completed experiments from the saved CSV results, comparison images, and Python scripts. The original CSV files contain the detailed numerical records. PSNR is reported in dB, SSIM is unitless, and processing time is in milliseconds (ms). Higher PSNR and SSIM indicate closer agreement with a clean reference. Exact execution dates and hardware were not recorded in the supplied results.

## Dataset and reproducibility

- Source dataset: 30 source images recorded in `Dataset/fixed_split.csv`.
- Development: 20 sources (15 clean references and 5 real degraded images).
- Final testing: 10 held-out sources (5 clean references and 5 real degraded images).
- Development degradation generation: `degradation.py`, random seed 42.
- Gaussian noise: mean 0, standard deviation 15; salt-and-pepper noise: approximately 1% black and 1% white pixels; uneven illumination: horizontal multiplier 0.35–1.00; Gaussian blur: 7 × 7 kernel, sigma 2.
- The synthetic degradation conditions in the final test use seed 43. Model parameters and processing order were chosen using development results only.

## Experiment 1 — Intensity and histogram processing
**Script:** `experiments.py`  
**Input:** 15 clean development documents with uneven illumination or controlled low contrast (0.4I + 80).  
**Goal:** Compare global intensity enhancement methods.

**Parameters:** gamma = 0.4, 0.6, and 0.8; contrast stretching to 0–255; histogram equalization with 256 intensity levels.

| Method | Uneven PSNR | Uneven SSIM | Uneven time (ms) | Low-contrast PSNR | Low-contrast SSIM | Low-contrast time (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Before | 9.03 | 0.8671 | — | 11.62 | 0.8873 | — |
| Gamma 0.4 | 15.10 | 0.9297 | 220.04 | 15.78 | 0.8629 | 214.72 |
| Gamma 0.6 | 12.50 | 0.9281 | 221.45 | 14.70 | 0.8839 | 218.00 |
| Gamma 0.8 | 10.47 | 0.9037 | 226.51 | 13.08 | 0.8902 | 213.18 |
| Contrast stretching | 8.74 | 0.8571 | 4.62 | 37.56 | 0.9966 | 4.08 |
| Histogram equalization | 6.26 | 0.7202 | 6.24 | 12.24 | 0.7793 | 4.91 |

**Observation and decision:** Gamma 0.4 was best for uneven illumination. Contrast stretching was best for low contrast. Histogram equalization reduced SSIM in both conditions. Global transformations did not completely remove spatial illumination variations.

**Saved evidence:** `Results/Experiments/Experiment_1/Experiment_1_Results.csv`, `Experiment_1_Summary.csv`, and the two comparison figures in the same folder.

## Experiment 2 — Spatial filtering
**Script:** `enhancement.py`  
**Input:** One representative development document with Gaussian noise and salt-and-pepper noise.  
**Goal:** Compare mean, median, and Gaussian smoothing at kernel sizes 3 × 3, 5 × 5, and 7 × 7.

| Filter | Kernel | Gaussian-noise PSNR | Gaussian-noise SSIM | Time (ms) | Salt-pepper PSNR | Salt-pepper SSIM | Time (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| Mean | 3 × 3 | 23.97 | 0.8520 | 3.17 | 23.56 | 0.6993 | 2.47 |
| Mean | 5 × 5 | 21.04 | 0.8429 | 3.68 | 21.12 | 0.7392 | 3.27 |
| Mean | 7 × 7 | 19.93 | 0.8038 | 3.14 | 20.05 | 0.7506 | 2.24 |
| Median | 3 × 3 | 25.93 | 0.8308 | 1.07 | 26.55 | 0.9770 | 1.20 |
| Median | 5 × 5 | 20.76 | 0.8532 | 4.13 | 20.54 | 0.9157 | 4.05 |
| Median | 7 × 7 | 19.63 | 0.8465 | 92.37 | 19.27 | 0.8834 | 81.64 |
| Gaussian | 3 × 3 | 25.65 | 0.8474 | 2.35 | 24.70 | 0.7036 | 0.67 |
| Gaussian | 5 × 5 | 23.76 | 0.8765 | 0.90 | 23.60 | 0.7369 | 1.27 |
| Gaussian | 7 × 7 | 22.18 | 0.8712 | 1.16 | 22.27 | 0.7688 | 3.39 |

**Observation and decision:** Median 3 × 3 was best by both quality metrics for salt-and-pepper noise. For Gaussian noise, median 3 × 3 had the highest PSNR, while Gaussian 5 × 5 had the highest SSIM and was selected for the subsequent pipeline. Larger kernels generally sacrificed text detail; the 7 × 7 median filter took substantially longer in this run.

**Saved evidence:** `Results/Experiments/Experiment_2/Experiment_2_Results.csv` and the per-noise comparison figures.

## Experiment 3 — Frequency versus spatial filtering
**Script:** `frequency_domain.py`  
**Input:** One representative Gaussian-noisy development document and its clean reference.  
**Goal:** Examine the centered FFT magnitude spectrum, the effect of the cutoff, and the quality of spatial and frequency smoothing.

**Parameters:** Ideal low-pass cutoffs D0 = 40, 100 and 200; Gaussian low-pass D0 = 100; ideal and Gaussian high-pass D0 = 100. Spatial comparison: 5 × 5 mean, median and Gaussian filters.

| Smoothing method | PSNR | SSIM | Valid measured time (ms) |
|---|---:|---:|---:|
| Mean 5 × 5 | 21.04 | 0.8429 | 4.5622 |
| Median 5 × 5 | 20.76 | 0.8532 | 3.9105 |
| Gaussian 5 × 5 | 23.76 | 0.8765 | 3.2589 |
| Ideal low-pass, D0 = 100 | 19.52 | 0.7417 | N/A |
| Gaussian low-pass, D0 = 100 | 19.95 | 0.8071 | N/A |

**Observation:** The spatial Gaussian filter had the highest PSNR and SSIM in this comparison. Low cutoff values remove more high-frequency information, which can blur fine text. The sharp cutoff of an ideal filter can introduce ringing; a Gaussian mask transitions smoothly. High-pass outputs isolate detail and are not directly comparable with the smoothing outputs.

**Timing limitation:** The original CSV reports 0.0043 and 0.0024 ms for the two frequency filters, but the filtered arrays were computed before the timed section. These values are not valid filter runtimes; no spatial-versus-frequency speed claim is made. A rerun with the full FFT/filter/inverse-FFT operation inside the timer would be needed to obtain comparable timings.

**Saved evidence:** `Results/Experiments/Experiment_3/Experiment_3_Results.csv` and `Frequency_Comparison.png`.

## Experiment 4 — Processing order
**Script:** `experiment_4.py`  
**Input:** 15 clean development documents, each with two combined degradation conditions: Gaussian noise with uneven illumination and salt-and-pepper noise with low contrast.  
**Goal:** Compare three operation orders on 30 degraded cases and select a single processing order.

**Fixed candidate settings:** Gamma 0.4, contrast range 0–255, Gaussian 5 × 5 or median 3 × 3 depending on noise type.

| Order | Overall mean PSNR | Overall mean SSIM | Mean time (ms) |
|---|---:|---:|---:|
| Before | 10.10 | 0.6011 | — |
| Denoise → Gamma → Contrast | 18.48 | 0.8945 | 240.02 |
| Gamma → Contrast → Denoise | 19.30 | 0.9017 | 255.13 |
| Contrast → Denoise → Gamma | 16.76 | 0.8722 | 232.06 |

**Observation and decision:** Gamma → Contrast → Denoise achieved the best overall mean PSNR and SSIM. Denoising first was slightly better for the salt-and-pepper/low-contrast scenario, but the overall development results favored Gamma → Contrast → Denoise. The selected order and settings were frozen before Experiment 5.

**Saved evidence:** `Results/Experiments/Experiment_4/Experiment_4_Results.csv`, `Experiment_4_Summary.csv`, `Experiment_4_Overall.csv`, and the two processing-order comparison figures.

## Experiment 5 — Final held-out evaluation
**Script:** `experiment_5.py`  
**Input:** 10 held-out source documents: 5 clean references × 2 mixed degradation conditions (10 synthetic test cases), plus 5 real degraded images without clean references.  
**Goal:** Evaluate the frozen pipeline without using final test results to tune it.

**Frozen order:** Gamma correction → contrast stretching → noise-specific denoising. Gamma = 0.4; contrast 0–255; Gaussian kernel 5 × 5 for Gaussian noise, median kernel 3 × 3 for salt-and-pepper noise. Real noise is routed to Gaussian denoising as an assumption; blur, low light and shadows skip denoising. Synthetic test seed: 43.

| Scenario | Cases | PSNR before | PSNR after | SSIM before | SSIM after | Mean time (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Gaussian + uneven illumination | 5 | 8.82 | 14.11 | 0.5756 | 0.8408 | 506.63 |
| Salt-pepper + low contrast | 5 | 11.12 | 24.35 | 0.6391 | 0.9580 | 888.09 |
| Real degraded (no reference) | 5 | N/A | N/A | N/A | N/A | 98.60 |

**Observation:** All 10 synthetic cases improved in both PSNR and SSIM. Recovery was stronger for salt-and-pepper noise with low contrast. Uneven illumination remained visible in the Gaussian-noise scenario, and fine text could become faint.

### Visual review of real degraded documents
The following observations refer to the five supplied before/after comparison images. They are qualitative judgments, not reference-based numerical scores. File names below identify the supplied comparison images; no source-ID mapping is inferred from generic names.

| Comparison | Readability | Background / illumination | Noise, edges, and residual artifacts |
|---|---|---|---|
| Shadowed text (Comparison.webp) | Improved in darker areas; some text faded | Brighter; shadow still present | Fine-text contrast reduced; strong shading remains |
| Blurred door page (Comparison(1).webp) | Limited improvement | Brighter | Blur remains; edges not restored |
| Noisy laboratory page (Comparison(2).webp) | Worse for fine text | Brighter | Grain remains and text contrast reduced |
| Shadowed form (Comparison(3).webp) | Limited improvement; fine text faint | Brighter; bottom shadow remains | Main table lines preserved; small details remain unclear |
| Shaded textbook (Comparison(4).webp) | Mixed; some text faint | Brighter; residual edge shadow | Main diagrams and text layout retained; contrast reduced |

**Limitation:** Real-image readability was not consistently improved. Severe shadows, blur, and grain need additional restoration methods. No PSNR or SSIM values are invented for real images without clean references.

**Saved evidence:** `Results/Experiments/Experiment_5/Final_Testing/` contains `Experiment_5_Results.csv`, `Experiment_5_Summary.csv`, `frozen_pipeline.json`, the synthetic comparisons, and the representative real before/after and intermediate-stage images.

## Additional implementation verification — from scratch
**Script:** `from_scratch.py`  
**Input:** A representative development image. Compare NumPy histogram equalization and a NumPy 3 × 3 mean filter with their OpenCV equivalents. The mean filter uses reflection boundary handling.

| Implementation | Mean absolute difference | Maximum pixel difference | NumPy time (ms) | OpenCV time (ms) |
|---|---:|---:|---:|---:|
| Histogram equalization | 0.000000 | 0 | 15.768 | 2.569 |
| Mean filter | 0.000000 | 0 | 57.767 | 3.272 |

**Result:** Both implementations matched OpenCV on the tested image. OpenCV was faster in both comparisons. Evidence: `Comparison_Report.txt` and `From_Scratch_Comparison.png`.

## Reproduction and manual CLI test
Run scripts from the project root using the project dependencies. Generate the development synthetic data with `python degradation.py` before running the analysis and experiments. Run Experiment 4 before Experiment 5, because Experiment 5 uses the selected development result.

The implemented CLI accepts a new document, noise type and optional parameter overrides for a manual run. For example:

```bash
python experiment_5.py --image new_document.jpg --noise none --output Results/New_Image
```

Use an actual new input image and retain the intermediate and final outputs. The independent CLI execution on a new image has not been verified in the supplied results. The held-out batch evaluation was completed.
