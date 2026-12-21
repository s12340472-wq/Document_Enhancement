

import csv
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

base = Path(__file__).resolve().parent
source = base / "Dataset/Development/Synthetic"
output = base / "Results/Experiments/Experiment_4"

# Parameters selected from Experiments 1 and 2.
GAMMA = 0.4
GAUSSIAN_KERNEL = 5
MEDIAN_KERNEL = 3

orders = {
    "Denoise_Gamma_Contrast": ("denoise", "gamma", "contrast"),
    "Gamma_Contrast_Denoise": ("gamma", "contrast", "denoise"),
    "Contrast_Denoise_Gamma": ("contrast", "denoise", "gamma"),
}

# Both scenarios use already-generated noisy images from the development set.
# The extra degradation is applied identically for all three candidate orders.
scenarios = {
    "Gaussian_Uneven_Illumination": ("Gaussian_Noise", "uneven"),
    "Salt_Pepper_Low_Contrast": ("Salt_Pepper", "low_contrast"),
}


def read_gray(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return image


def save_gray(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise IOError(f"Cannot save image: {path}")


def mixed_degradation(noisy, kind):
    if kind == "uneven":
        factor = np.linspace(0.35, 1.0, noisy.shape[1])
        return (noisy.astype(float) * factor).astype(np.uint8)
    return np.clip(noisy.astype(float) * 0.4 + 80, 0, 255).astype(np.uint8)


def run_pipeline(image, noise_type, order):
    result = image.copy()
    for step in order:
        if step == "denoise":
            if noise_type == "Salt_Pepper":
                result = cv2.medianBlur(result, MEDIAN_KERNEL)
            else:
                result = cv2.GaussianBlur(
                    result, (GAUSSIAN_KERNEL, GAUSSIAN_KERNEL), 0
                )
        elif step == "gamma":
            result = np.clip(
                255 * (result.astype(float) / 255.0) ** GAMMA, 0, 255
            ).astype(np.uint8)
        elif step == "contrast":
            result = cv2.normalize(
                result, None, 0, 255, cv2.NORM_MINMAX
            )
        else:
            raise ValueError(f"Unknown processing step: {step}")
    return result


def write_csv(path, headers, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(headers)
        writer.writerows(rows)


def main():
    output.mkdir(parents=True, exist_ok=True)
    files = sorted((source / "Clean_Gray").glob("*.png"))
    if not files:
        raise FileNotFoundError("Run degradation.py first: no clean PNG images found.")

    records = []
    for index, path in enumerate(files):
        clean = read_gray(path)

        for scenario, (noise_type, kind) in scenarios.items():
            noisy = read_gray(source / noise_type / path.name)
            if noisy.shape != clean.shape:
                raise ValueError(f"Image shapes do not match: {path.name}")

            degraded = mixed_degradation(noisy, kind)
            result_folder = output / scenario / path.stem
            save_gray(result_folder / "Before.png", degraded)

            panels = [("Clean reference", clean), ("Before", degraded)]
            methods = {"Before": ()}
            methods.update(orders)

            for name, order in methods.items():
                if name == "Before":
                    result = degraded.copy()
                    runtime_ms = 0.0  # no enhancement is performed
                else:
                    start = time.perf_counter()
                    result = run_pipeline(degraded, noise_type, order)
                    runtime_ms = (time.perf_counter() - start) * 1000
                    save_gray(result_folder / (name + ".png"), result)
                    panels.append((name.replace("_", " → "), result))

                psnr = peak_signal_noise_ratio(clean, result, data_range=255)
                ssim = structural_similarity(clean, result, data_range=255)
                records.append([path.name, scenario, name, psnr, ssim, runtime_ms])

            # Visual example for the first development document in each scenario.
            if index == 0:
                fig, axes = plt.subplots(1, 5, figsize=(17, 6))
                for ax, (title, image) in zip(axes, panels):
                    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
                    ax.set_title(title, fontsize=9)
                    ax.axis("off")
                fig.tight_layout()
                fig.savefig(output / (scenario + "_Comparison.png"), dpi=180)
                plt.close(fig)

        print("Completed:", path.name)

    write_csv(
        output / "Experiment_4_Results.csv",
        ["Image", "Scenario", "Order", "PSNR", "SSIM", "Runtime_ms"],
        records,
    )

    summary = []
    method_names = ["Before", *orders]
    for scenario in scenarios:
        for name in method_names:
            selected = [r[3:] for r in records if r[1] == scenario and r[2] == name]
            averages = np.mean(selected, axis=0)
            summary.append([scenario, name, len(selected), *averages])

    write_csv(
        output / "Experiment_4_Summary.csv",
        ["Scenario", "Order", "Image_Count", "Mean_PSNR", "Mean_SSIM", "Mean_Runtime_ms"],
        summary,
    )

    # Rank the tested orders by mean structural similarity, then mean PSNR.
    # Keep the untreated baseline visible so the improvement can be checked.
    ranking = []
    for name in method_names:
        selected = [r[3:] for r in records if r[2] == name]
        averages = np.mean(selected, axis=0)
        ranking.append([name, len(selected), *averages])
    ranking.sort(key=lambda row: (row[3], row[2]), reverse=True)
    write_csv(
        output / "Experiment_4_Overall.csv",
        ["Order", "Case_Count", "Mean_PSNR", "Mean_SSIM", "Mean_Runtime_ms"],
        ranking,
    )
    best = next(row for row in ranking if row[0] != "Before")
    baseline = next(row for row in ranking if row[0] == "Before")

    print(f"Best tested processing order: {best[0]}")
    print(f"Mean SSIM: {best[3]:.4f}; baseline SSIM: {baseline[3]:.4f}")
    print(f"Mean PSNR: {best[2]:.4f} dB; baseline PSNR: {baseline[2]:.4f} dB")
    print("Results saved in:", output)


if __name__ == "__main__":
    main()
