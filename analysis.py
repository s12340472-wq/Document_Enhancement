import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

base = Path(__file__).resolve().parent
source = base / "Dataset/Development/Synthetic"
output = base / "Results/Analysis"

output.mkdir(parents=True, exist_ok=True)

# Select one representative document
files = sorted((source / "Clean_Gray").glob("*.png"))

if not files:
    raise FileNotFoundError("No clean grayscale images found.")

filename = files[0].name

folders = [
    "Clean_Gray",
    "Gaussian_Noise",
    "Salt_Pepper",
    "Uneven_Illumination",
    "Blur"
]

fig, axes = plt.subplots(5, 2, figsize=(12, 18))

report = []

for i, folder in enumerate(folders):

    img = cv2.imread(
        str(source / folder / filename),
        cv2.IMREAD_GRAYSCALE
    )

    if img is None:
        raise FileNotFoundError(folder + "/" + filename)

    # 1. Intensity range
    minimum = int(img.min())
    maximum = int(img.max())

    # 2. Histogram
    histogram = np.bincount(
        img.ravel(), minlength=256
    )

    # 3. Select a representative pixel near a text edge
    dark = img <= 127

    rows, cols = np.where(
        dark[1:-1, 1:-1] &
        ~dark[1:-1, 2:]
    )

    if len(rows) > 0:
        y = int(rows[len(rows) // 2]) + 1
        x = int(cols[len(cols) // 2]) + 1
    else:
        y = img.shape[0] // 2
        x = img.shape[1] // 2

    # Pixel neighborhood (3x3)
    neighborhood = img[y-1:y+2, x-1:x+2]

    # 4-neighbors
    n4 = [
        int(img[y-1, x]),
        int(img[y+1, x]),
        int(img[y, x-1]),
        int(img[y, x+1])
    ]

    # 8-neighbors
    n8 = n4 + [
        int(img[y-1, x-1]),
        int(img[y-1, x+1]),
        int(img[y+1, x-1]),
        int(img[y+1, x+1])
    ]

    # Adjacency using V = {0, ..., 127}
    a4 = [v for v in n4
          if img[y, x] <= 127 and v <= 127]

    a8 = [v for v in n8
          if img[y, x] <= 127 and v <= 127]

    # Print analysis
    result = (
        f"\nImage: {folder}\n"
        f"Minimum intensity: {minimum}\n"
        f"Maximum intensity: {maximum}\n"
        f"Intensity range: {maximum - minimum}\n"
        f"Pixel coordinates: ({x}, {y})\n"
        f"Center pixel: {img[y, x]}\n"
        f"Neighborhood:\n{neighborhood}\n"
        f"4-neighbors: {n4}\n"
        f"8-neighbors: {n8}\n"
        f"4-adjacent values: {a4}\n"
        f"8-adjacent values: {a8}\n"
    )

    print(result)
    report.append(result)

    # Display image
    axes[i, 0].imshow(
        img, cmap="gray", vmin=0, vmax=255
    )
    axes[i, 0].set_title(folder)
    axes[i, 0].axis("off")

    # Display histogram
    axes[i, 1].plot(histogram)
    axes[i, 1].set_xlim(0, 255)
    axes[i, 1].set_title(folder + " Histogram")
    axes[i, 1].set_xlabel("Intensity")
    axes[i, 1].set_ylabel("Pixel Count")

plt.tight_layout()
plt.savefig(output / "Histogram_Comparison.png", dpi=200)

(output / "Analysis_Report.txt").write_text(
    "\n".join(report), encoding="utf-8"
)

plt.show()
