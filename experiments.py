import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from skimage.metrics import peak_signal_noise_ratio
from skimage.metrics import structural_similarity
import time
import csv

base = Path(__file__).resolve().parent
source = base / "Dataset/Development/Synthetic"
output = base / "Results/Experiments/Experiment_1"

output.mkdir(parents=True, exist_ok=True)

files = sorted((source / "Clean_Gray").glob("*.png"))

if not files:
    raise FileNotFoundError("No reference images found.")

records = []

# Gamma correction
def gamma_correction(img, gamma):
    return np.clip(
        255 * (img / 255.0) ** gamma,
        0, 255
    ).astype(np.uint8)


# Enhancement methods
methods = {
    "Before": lambda img: img.copy(),
    "Gamma_0.4": lambda img: gamma_correction(img, 0.4),
    "Gamma_0.6": lambda img: gamma_correction(img, 0.6),
    "Gamma_0.8": lambda img: gamma_correction(img, 0.8),

    "Contrast_Stretching": lambda img: cv2.normalize(
        img, None, 0, 255, cv2.NORM_MINMAX
    ),

    "Histogram_Equalization": lambda img: cv2.equalizeHist(img)
}

for index, path in enumerate(files):

    clean = cv2.imread(
        str(path), cv2.IMREAD_GRAYSCALE
    )

    uneven = cv2.imread(
        str(source / "Uneven_Illumination" / path.name),
        cv2.IMREAD_GRAYSCALE
    )

    if clean is None or uneven is None:
        raise FileNotFoundError(path.name)

    # Generate controlled low contrast
    low_contrast = (
        clean.astype(float) * 0.4 + 80
    ).astype(np.uint8)

    inputs = {
        "Uneven_Illumination": uneven,
        "Low_Contrast": low_contrast
    }

    for problem, degraded in inputs.items():

        folder = output / problem / path.stem
        folder.mkdir(parents=True, exist_ok=True)

        results = [("Clean Reference", clean)]

        for name, method in methods.items():

            start = time.perf_counter()
            result = method(degraded)
            runtime = time.perf_counter() - start

            psnr = peak_signal_noise_ratio(
                clean, result, data_range=255
            )

            ssim = structural_similarity(
                clean, result, data_range=255
            )

            records.append([
                path.name,
                problem,
                name,
                psnr,
                ssim,
                runtime
            ])

            cv2.imwrite(
                str(folder / (name + ".png")),
                result
            )

            results.append((name, result))

        # Visual comparison for first document
        if index == 0:

            fig, axes = plt.subplots(
                2, 4, figsize=(16, 11)
            )

            for ax in axes.ravel():
                ax.axis("off")

            for ax, (title, img) in zip(
                axes.ravel(), results
            ):
                ax.imshow(
                    img, cmap="gray",
                    vmin=0, vmax=255
                )
                ax.set_title(title)

            plt.tight_layout()

            plt.savefig(
                output / (problem + "_Comparison.png"),
                dpi=200
            )

            plt.close(fig)

    print("Completed:", path.name)


# Save individual experiment results
with open(
    output / "Experiment_1_Results.csv",
    "w", newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Image", "Problem", "Method",
        "PSNR", "SSIM", "Runtime_seconds"
    ])

    writer.writerows(records)


# Average results for all development images
summary = []

for problem in ["Uneven_Illumination", "Low_Contrast"]:

    print("\nProblem:", problem)

    for method in methods:

        selected = [
            row for row in records
            if row[1] == problem and row[2] == method
        ]

        averages = np.mean(
            [row[3:] for row in selected],
            axis=0
        )

        summary.append([
            problem, method, *averages
        ])

        print(
            f"{method}: "
            f"PSNR={averages[0]:.3f}, "
            f"SSIM={averages[1]:.4f}, "
            f"Time={averages[2]:.6f}s"
        )

with open(
    output / "Experiment_1_Summary.csv",
    "w", newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Problem", "Method",
        "Mean_PSNR", "Mean_SSIM",
        "Mean_Runtime_seconds"
    ])

    writer.writerows(summary)

print("\nExperiment 1 completed successfully.")
