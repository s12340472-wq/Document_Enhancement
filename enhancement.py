import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

base = Path(__file__).resolve().parent
source = base / "Dataset/Development/Synthetic"
output = base / "Results/Enhancement"

output.mkdir(parents=True, exist_ok=True)

# Select one representative image
filename = sorted(
    (source / "Clean_Gray").glob("*.png")
)[0].name


def read_image(folder):
    img = cv2.imread(
        str(source / folder / filename),
        cv2.IMREAD_GRAYSCALE
    )

    if img is None:
        raise FileNotFoundError(folder + "/" + filename)

    return img


# Read degraded images
uneven = read_image("Uneven_Illumination")
gaussian_noise = read_image("Gaussian_Noise")
salt_pepper = read_image("Salt_Pepper")

# 1. Gamma Correction
gamma = 0.5
gamma_result = (
    255 * (uneven / 255.0) ** gamma
).astype(np.uint8)

# 2. Contrast Stretching
contrast_result = cv2.normalize(
    uneven, None, 0, 255, cv2.NORM_MINMAX
)

# 3. Histogram Equalization
hist_result = cv2.equalizeHist(uneven)

# 4. Mean Filter
mean_gaussian = cv2.blur(gaussian_noise, (3, 3))
mean_salt = cv2.blur(salt_pepper, (3, 3))

# 5. Median Filter
median_gaussian = cv2.medianBlur(gaussian_noise, 3)
median_salt = cv2.medianBlur(salt_pepper, 3)

# 6. Gaussian Filter
gauss_gaussian = cv2.GaussianBlur(
    gaussian_noise, (3, 3), 1
)

gauss_salt = cv2.GaussianBlur(
    salt_pepper, (3, 3), 1
)

# Collect results
results = [
    ("Uneven Illumination", uneven),
    ("Gamma Correction", gamma_result),
    ("Contrast Stretching", contrast_result),
    ("Histogram Equalization", hist_result),

    ("Gaussian Noise", gaussian_noise),
    ("Mean - Gaussian Noise", mean_gaussian),
    ("Median - Gaussian Noise", median_gaussian),
    ("Gaussian - Gaussian Noise", gauss_gaussian),

    ("Salt and Pepper", salt_pepper),
    ("Mean - Salt Pepper", mean_salt),
    ("Median - Salt Pepper", median_salt),
    ("Gaussian - Salt Pepper", gauss_salt)
]

# Display and save results
fig, axes = plt.subplots(3, 4, figsize=(16, 15))

for ax, (title, img) in zip(axes.ravel(), results):

    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title, fontsize=10)
    ax.axis("off")

    cv2.imwrite(
        str(output / (title.replace(" ", "_") + ".png")),
        img
    )

plt.tight_layout()

plt.savefig(
    output / "Enhancement_Comparison.png",
    dpi=200
    )

print("Image enhancement completed.")

plt.show()
