
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

base = Path(__file__).resolve().parent
source = base / "Dataset/Development/Synthetic/Gaussian_Noise"
output = base / "Results/Frequency_Domain"

output.mkdir(parents=True, exist_ok=True)

# Read a representative development image
filename = sorted(source.glob("*.png"))[0]

img = cv2.imread(
    str(filename), cv2.IMREAD_GRAYSCALE
)

if img is None:
    raise FileNotFoundError("Image not found.")

# 1. Fast Fourier Transform
F = np.fft.fft2(img)

# 2. Shift zero frequency to the center
F_shift = np.fft.fftshift(F)

# 3. Centered Magnitude Spectrum
spectrum = np.log1p(np.abs(F_shift))

# Calculate distance from frequency center
rows, cols = img.shape
y, x = np.ogrid[:rows, :cols]

D = np.sqrt(
    (y - rows // 2) ** 2 +
    (x - cols // 2) ** 2
)


# Inverse FFT
def inverse_fft(mask):

    filtered = F_shift * mask

    inverse = np.fft.ifftshift(filtered)

    result = np.fft.ifft2(inverse)

    return np.real(result)


# 4. Ideal Low-pass Filter
def ideal_low_pass(cutoff):

    mask = (D <= cutoff).astype(float)

    result = inverse_fft(mask)

    return np.clip(result, 0, 255).astype(np.uint8)


# 5. Gaussian Low-pass Filter
def gaussian_low_pass(cutoff):

    mask = np.exp(
        -(D ** 2) / (2 * cutoff ** 2)
    )

    result = inverse_fft(mask)

    return np.clip(result, 0, 255).astype(np.uint8)


# 6. Ideal High-pass Filter
def ideal_high_pass(cutoff):

    mask = (D > cutoff).astype(float)

    return inverse_fft(mask)


# 7. Gaussian High-pass Filter
def gaussian_high_pass(cutoff):

    mask = 1 - np.exp(
        -(D ** 2) / (2 * cutoff ** 2)
    )

    return inverse_fft(mask)


# Test different cutoff frequencies
low_40 = ideal_low_pass(40)
low_100 = ideal_low_pass(100)
low_200 = ideal_low_pass(200)

gaussian_low = gaussian_low_pass(100)

high_ideal = ideal_high_pass(100)
high_gaussian = gaussian_high_pass(100)

# Save signed high-pass results
np.save(output / "Ideal_High_Pass.npy", high_ideal)
np.save(output / "Gaussian_High_Pass.npy", high_gaussian)

# Convert high-pass results for display
high_ideal_view = np.clip(
    high_ideal + 128, 0, 255
).astype(np.uint8)

high_gaussian_view = np.clip(
    high_gaussian + 128, 0, 255
).astype(np.uint8)

# Prepare results
results = [
    ("Original Noisy Image", img),
    ("Magnitude Spectrum", spectrum),
    ("Ideal Low Pass D0 40", low_40),
    ("Ideal Low Pass D0 100", low_100),
    ("Ideal Low Pass D0 200", low_200),
    ("Gaussian Low Pass D0 100", gaussian_low),
    ("Ideal High Pass D0 100", high_ideal_view),
    ("Gaussian High Pass D0 100", high_gaussian_view)
]

# Display and save
fig, axes = plt.subplots(2, 4, figsize=(18, 12))

for ax, (title, result) in zip(axes.ravel(), results):

    save_path = output / (title.replace(" ", "_") + ".png")

    if title == "Magnitude Spectrum":

        ax.imshow(result, cmap="gray")

        plt.imsave(
            save_path, result, cmap="gray"
        )

    else:

        ax.imshow(
            result, cmap="gray",
            vmin=0, vmax=255
        )

        cv2.imwrite(str(save_path), result)

    ax.set_title(title, fontsize=10)
    ax.axis("off")

plt.tight_layout()

plt.savefig(
    output / "Frequency_Comparison.png",
    dpi=200
)

print("Frequency domain processing completed.")

plt.show()
