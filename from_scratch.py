import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import time

base = Path(__file__).resolve().parent
source = base / "Dataset/Development/Synthetic"
output = base / "Results/From_Scratch"

output.mkdir(parents=True, exist_ok=True)

filename = sorted(
    (source / "Clean_Gray").glob("*.png")
)[0].name


# 1. Histogram Equalization from scratch
def histogram_equalization(img):

    histogram = np.bincount(
        img.ravel(), minlength=256
    )

    cdf = histogram.cumsum()
    cdf_min = cdf[histogram > 0][0]

    if img.size == cdf_min:
        return img.copy()

    lut = np.clip(
        np.rint(
            (cdf - cdf_min) * 255.0 /
            (img.size - cdf_min)
        ), 0, 255
    ).astype(np.uint8)

    return lut[img]


# 2. Mean Filter from scratch
def mean_filter(img, kernel_size=3):

    pad = kernel_size // 2

    # Boundary handling: reflection padding
    padded = np.pad(
        img, pad, mode="reflect"
    ).astype(np.float64)

    result = np.zeros(
        img.shape, dtype=np.float64
    )

    height, width = img.shape

    for i in range(kernel_size):
        for j in range(kernel_size):

            result += padded[
                i:i+height,
                j:j+width
            ]

    result /= kernel_size ** 2

    return np.rint(result).astype(np.uint8)


# Read input images
uneven = cv2.imread(
    str(source / "Uneven_Illumination" / filename),
    cv2.IMREAD_GRAYSCALE
)

noisy = cv2.imread(
    str(source / "Gaussian_Noise" / filename),
    cv2.IMREAD_GRAYSCALE
)

if uneven is None or noisy is None:
    raise FileNotFoundError("Input images not found.")


# Histogram Equalization comparison
start = time.perf_counter()
hist_numpy = histogram_equalization(uneven)
hist_numpy_time = time.perf_counter() - start

start = time.perf_counter()
hist_opencv = cv2.equalizeHist(uneven)
hist_opencv_time = time.perf_counter() - start


# Mean Filter comparison
start = time.perf_counter()
mean_numpy = mean_filter(noisy, 3)
mean_numpy_time = time.perf_counter() - start

start = time.perf_counter()
mean_opencv = cv2.blur(
    noisy, (3, 3),
    borderType=cv2.BORDER_REFLECT_101
)
mean_opencv_time = time.perf_counter() - start


# Compare numerical results
def compare(name, a, b, t1, t2):

    difference = np.abs(
        a.astype(float) - b.astype(float)
    )

    report = (
        f"\n{name}\n"
        f"Mean Absolute Difference: "
        f"{difference.mean():.6f}\n"
        f"Maximum Difference: "
        f"{difference.max():.0f}\n"
        f"NumPy Runtime: {t1:.6f} seconds\n"
        f"OpenCV Runtime: {t2:.6f} seconds\n"
    )

    print(report)
    return report


report1 = compare(
    "Histogram Equalization",
    hist_numpy, hist_opencv,
    hist_numpy_time, hist_opencv_time
)

report2 = compare(
    "Mean Filter",
    mean_numpy, mean_opencv,
    mean_numpy_time, mean_opencv_time
)


# Display and save results
results = [
    ("Uneven Illumination", uneven),
    ("Histogram - NumPy", hist_numpy),
    ("Histogram - OpenCV", hist_opencv),
    ("Gaussian Noise", noisy),
    ("Mean Filter - NumPy", mean_numpy),
    ("Mean Filter - OpenCV", mean_opencv)
]

fig, axes = plt.subplots(2, 3, figsize=(15, 12))

for ax, (title, img) in zip(axes.ravel(), results):

    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title)
    ax.axis("off")

    cv2.imwrite(
        str(output / (title.replace(" ", "_") + ".png")),
        img
    )

plt.tight_layout()

plt.savefig(
    output / "From_Scratch_Comparison.png",
    dpi=200
)

(output / "Comparison_Report.txt").write_text(
    report1 + report2, encoding="utf-8"
)

plt.show()
