
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from experiment_4 import (
    orders, GAMMA, GAUSSIAN_KERNEL, MEDIAN_KERNEL,
    mixed_degradation, read_gray, save_gray,
)

BASE = Path(__file__).resolve().parent
DATASET = BASE / "Dataset"
OUTPUT = BASE / "Results/Experiments/Experiment_5/Final_Testing"
DEV_SUMMARY = BASE / "Results/Experiments/Experiment_4/Experiment_4_Overall.csv"
CONFIG = OUTPUT / "frozen_pipeline.json"

# Fixed routing rule established before examining any final-testing results.
# "Noise" may have an unknown noise distribution: use the Gaussian-noise route
# as a documented assumption. For light/shadow/blur images, skip denoising;
# gamma/contrast may improve illumination, but this pipeline does not deblur.
REAL_ROUTES = {"noise": "Gaussian_Noise", "blur": "none",
               "low_light": "none", "shadows": "none"}

SYNTHETIC_CASES = {
    "Gaussian_Uneven_Illumination": ("Gaussian_Noise", "uneven"),
    "Salt_Pepper_Low_Contrast": ("Salt_Pepper", "low_contrast"),
}


def frozen_config():
    """Select using development scores only, and save a fixed configuration."""
    if CONFIG.exists():
        return json.loads(CONFIG.read_text(encoding="utf-8"))
    if not DEV_SUMMARY.exists():
        raise FileNotFoundError("Run experiment_4.py first: missing Experiment_4_Overall.csv")
    with DEV_SUMMARY.open(newline="", encoding="utf-8-sig") as file:
        candidates = [r for r in csv.DictReader(file) if r["Order"] in orders]
    if {r["Order"] for r in candidates} != set(orders):
        raise ValueError("Experiment 4 must contain results for all three processing orders.")
    best = max(candidates, key=lambda r: (float(r["Mean_SSIM"]), float(r["Mean_PSNR"])))
    config = {
        "order_name": best["Order"],
        "order": list(orders[best["Order"]]),
        "gamma": GAMMA,
        "gaussian_kernel": GAUSSIAN_KERNEL,
        "median_kernel": MEDIAN_KERNEL,
        "development_mean_ssim": float(best["Mean_SSIM"]),
        "development_mean_psnr": float(best["Mean_PSNR"]),
        "real_routes": REAL_ROUTES,
        "test_random_seed": 43,
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    CONFIG.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return config


def enhance(image, noise_type, config):
    """Return final result and intermediate stages. No disk I/O in the timer."""
    result = image.copy()
    stages = []
    for step in config["order"]:
        if step == "denoise":
            if noise_type == "Salt_Pepper":
                result = cv2.medianBlur(result, int(config["median_kernel"]))
            elif noise_type == "Gaussian_Noise":
                k = int(config["gaussian_kernel"])
                result = cv2.GaussianBlur(result, (k, k), 0)
            elif noise_type != "none":
                raise ValueError(f"Unknown noise type: {noise_type}")
        elif step == "gamma":
            result = np.clip(
                255 * (result.astype(float) / 255.0) ** float(config["gamma"]),
                0, 255,
            ).astype(np.uint8)
        elif step == "contrast":
            result = cv2.normalize(result, None, 0, 255, cv2.NORM_MINMAX)
        else:
            raise ValueError(f"Unknown step in frozen pipeline: {step}")
        stages.append((step, result.copy()))
    return result, stages


def timed_enhance(image, noise_type, config):
    start = time.perf_counter()
    result, stages = enhance(image, noise_type, config)
    runtime_ms = (time.perf_counter() - start) * 1000
    return result, stages, runtime_ms


def save_outputs(folder, before, after, stages):
    save_gray(folder / "Before.png", before)
    for index, (name, image) in enumerate(stages, 1):
        save_gray(folder / f"Stage_{index}_{name}.png", image)
    save_gray(folder / "Final.png", after)


def compare_figure(path, panels):
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 5))
    for ax, (title, image) in zip(np.atleast_1d(axes), panels):
        ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def csv_write(path, headers, records):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(headers)
        writer.writerows(records)


def degrade_test(clean, noise_type, kind, rng):
    # Same controlled degradation settings as the development data;
    # a separate fixed seed generates new noisy test pairs.
    if noise_type == "Gaussian_Noise":
        noisy = np.clip(
            clean.astype(float) + rng.normal(0, 15, clean.shape), 0, 255
        ).astype(np.uint8)
    else:
        noisy = clean.copy()
        random_values = rng.random(clean.shape)
        noisy[random_values < 0.01] = 0
        noisy[random_values > 0.99] = 255
    return mixed_degradation(noisy, kind)


def evaluate(config):
    split_file = DATASET / "fixed_split.csv"
    if not split_file.exists():
        raise FileNotFoundError("Missing Dataset/fixed_split.csv")
    with split_file.open(newline="", encoding="utf-8-sig") as file:
        test = [r for r in csv.DictReader(file) if r["split"] == "Final_Testing"]
    if len(test) != 10 or len({r["source_id"] for r in test}) != 10:
        raise ValueError("Expected 10 unique held-out source IDs in fixed_split.csv")
    if len({r["relative_path"] for r in test}) != 10:
        raise ValueError("The test split contains duplicate file paths.")
    rng = np.random.default_rng(int(config["test_random_seed"]))
    records = []
    visual = []
    first_synthetic = set()

    for row in test:
        sid = row["source_id"]
        path = DATASET / row["relative_path"]
        image = read_gray(path)
        category = row["category"]
        if category == "Clean":
            clean = image
            for scenario, (noise_type, kind) in SYNTHETIC_CASES.items():
                degraded = degrade_test(clean, noise_type, kind, rng)
                result, stages, runtime_ms = timed_enhance(degraded, noise_type, config)
                folder = OUTPUT / "Synthetic" / scenario / sid
                save_outputs(folder, degraded, result, stages)
                save_gray(folder / "Clean_Reference.png", clean)
                p_before = peak_signal_noise_ratio(clean, degraded, data_range=255)
                p_after = peak_signal_noise_ratio(clean, result, data_range=255)
                s_before = structural_similarity(clean, degraded, data_range=255)
                s_after = structural_similarity(clean, result, data_range=255)
                records.append([sid, category, scenario, p_before, p_after,
                                s_before, s_after, runtime_ms])
                if scenario not in first_synthetic:
                    compare_figure(OUTPUT / f"{scenario}_Comparison.png",
                                   [("Clean reference", clean), ("Before", degraded),
                                    ("After", result)])
                    first_synthetic.add(scenario)
        else:
            problem = category.split("/")[-1].lower()
            noise_type = config["real_routes"].get(problem, "none")
            result, stages, runtime_ms = timed_enhance(image, noise_type, config)
            folder = OUTPUT / "Real" / sid
            save_outputs(folder, image, result, stages)
            compare_figure(folder / "Comparison.png", [("Before", image), ("After", result)])
            records.append([sid, category, "Real", "", "", "", "", runtime_ms])
            visual.append([sid, category, str(folder.relative_to(OUTPUT) / "Comparison.png"),
                           "", "", "", "", ""])

        print("Completed:", sid)

    csv_write(
        OUTPUT / "Experiment_5_Results.csv",
        ["Source_ID", "Category", "Scenario", "PSNR_Before", "PSNR_After",
         "SSIM_Before", "SSIM_After", "Runtime_ms"],
        records,
    )
    summary = []
    for scenario in SYNTHETIC_CASES:
        matched = [r for r in records if r[2] == scenario]
        if matched:
            means = np.mean([[float(x) for x in r[3:]] for r in matched], axis=0)
            summary.append([scenario, len(matched), *means])
    real_rows = [r for r in records if r[2] == "Real"]
    if real_rows:
        summary.append(["Real (no clean reference)", len(real_rows), "", "", "", "",
                        np.mean([r[-1] for r in real_rows])])
    csv_write(
        OUTPUT / "Experiment_5_Summary.csv",
        ["Scenario", "Case_Count", "Mean_PSNR_Before", "Mean_PSNR_After",
         "Mean_SSIM_Before", "Mean_SSIM_After", "Mean_Runtime_ms"],
        summary,
    )
    csv_write(
        OUTPUT / "Real_Visual_Review.csv",
        ["Source_ID", "Category", "Comparison_File", "Readability",
         "Background_Uniformity", "Noise_Removal", "Edge_Preservation",
         "Artifacts_or_Failure_Notes"],
        visual,
    )
    (OUTPUT / "Visual_Review_Guide.txt").write_text(
        "Review each real before/after pair manually. For readability, background "
        "uniformity, noise removal and edge preservation, record improved, unchanged, "
        "worse or not applicable; describe any lost text, remaining shadows, blur or "
        "new artifacts. Do not calculate PSNR or SSIM without a clean reference. "
        "The visual scores are blank intentionally and must be entered by the reviewers. "
        "No parameters or pipeline order may be tuned using the held-out results.",
        encoding="utf-8",
    )
    print("Frozen processing order:", config["order_name"])
    print("Testing completed. Results:", OUTPUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Process an unseen image instead of the test set.")
    parser.add_argument("--noise", choices=["gaussian", "salt_pepper", "none"], default="none")
    parser.add_argument("--output", type=Path, help="Output folder for a single unseen image.")
    parser.add_argument("--gamma", type=float, help="Optional gamma override for a manual run only.")
    parser.add_argument("--gaussian-kernel", type=int, help="Optional odd kernel for manual runs.")
    parser.add_argument("--median-kernel", type=int, help="Optional odd kernel for manual runs.")
    args = parser.parse_args()

    config = frozen_config()
    overrides = [args.gamma, args.gaussian_kernel, args.median_kernel]
    if args.image is None:
        if any(x is not None for x in overrides):
            parser.error("Parameter overrides are prohibited during frozen final testing.")
        evaluate(config)
        return

    # Manual CLI runs can expose parameters without changing the frozen config.
    config = dict(config)
    if args.gamma is not None:
        if args.gamma <= 0:
            parser.error("--gamma must be positive.")
        config["gamma"] = args.gamma
    for name, value in [("gaussian_kernel", args.gaussian_kernel), ("median_kernel", args.median_kernel)]:
        if value is not None:
            if value < 3 or value % 2 == 0:
                parser.error("Kernel size must be an odd integer of at least 3.")
            config[name] = value
    noise_type = {"gaussian": "Gaussian_Noise", "salt_pepper": "Salt_Pepper", "none": "none"}[args.noise]
    image = read_gray(args.image)
    result, stages, runtime_ms = timed_enhance(image, noise_type, config)
    folder = args.output or (BASE / "Results/New_Image" / args.image.stem)
    save_outputs(folder, image, result, stages)
    (folder / "Parameters.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Saved final and intermediate images in {folder}. Runtime: {runtime_ms:.3f} ms")


if __name__ == "__main__":
    main()
