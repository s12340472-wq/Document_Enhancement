import cv2
import numpy as np
from pathlib import Path

# Dataset folders
base = Path(__file__).resolve().parent
input_folder = base / "Dataset/Development/Clean"
output_folder = base / "Dataset/Development/Synthetic"

# Fixed random seed
rng = np.random.default_rng(42)

# Create output folders
folders = [
    "Clean_Gray",
    "Gaussian_Noise",
    "Salt_Pepper",
    "Uneven_Illumination",
    "Blur"
]

for folder in folders:
    (output_folder / folder).mkdir(
        parents=True, exist_ok=True
    )

count = 0

for path in sorted(input_folder.glob("*")):

    # Read image in grayscale
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if img is None:
        continue

    filename = path.stem + ".png"

    # 1. Gaussian Noise
    noise = rng.normal(0, 15, img.shape)
    gaussian = np.clip(
        img.astype(float) + noise, 0, 255
    ).astype(np.uint8)

    # 2. Salt and Pepper Noise
    salt_pepper = img.copy()
    random_values = rng.random(img.shape)

    salt_pepper[random_values < 0.01] = 0
    salt_pepper[random_values > 0.99] = 255

    # 3. Uneven Illumination
    illumination = np.linspace(0.35, 1.0, img.shape[1])
    uneven = (
        img.astype(float) * illumination
    ).astype(np.uint8)

    # 4. Gaussian Blur
    blurred = cv2.GaussianBlur(img, (7, 7), 2)

    # Save images
    results = {
        "Clean_Gray": img,
        "Gaussian_Noise": gaussian,
        "Salt_Pepper": salt_pepper,
        "Uneven_Illumination": uneven,
        "Blur": blurred
    }

    for folder, result in results.items():
        save_path = output_folder / folder / filename

        if not cv2.imwrite(str(save_path), result):
            raise IOError(f"Cannot save: {save_path}")

    count += 1
    print("Processed:", filename)

print("Total images processed:", count)
