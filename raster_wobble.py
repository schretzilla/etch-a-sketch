import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


def raster_wobble_path(image_path, out_size=(100, 100), max_amp=5, freq=2):
    """
    Generate a continuous raster-scan path with wobble amplitude
    modulated by image brightness.
    """
    # Load and preprocess image
    img = Image.open(image_path).convert("L")
    img = img.resize(out_size)
    img = np.array(img)

    h, w = img.shape
    path = []

    for y in range(h):
        if y % 2 == 0:
            x_range = range(w)
        else:
            x_range = reversed(range(w))

        for step, x in enumerate(x_range):
            brightness = img[y, x]  # 0 = black, 255 = white
            amp = max_amp * (1 - brightness / 255)
            offset = amp * np.sin(2 * np.pi * freq * step / w)
            path.append((x, y + offset))

    return path, img


# Path to your real image
imagePath = "./images/butterfly.png"
screenHeight, screenWidth = 200, 200
path, img = raster_wobble_path(imagePath, out_size=(screenHeight, screenWidth), max_amp=2, freq=45)

# Extract coordinates
x_coords, y_coords = zip(*path)

# Plot side by side
fig, axes = plt.subplots(1, 2, figsize=(12, 6))

# Left: Input grayscale image
axes[0].imshow(img, cmap="gray", extent=[0, screenHeight, screenWidth, 0])
axes[0].set_title("Input Image (Resized)")
axes[0].axis("off")

# Right: Output path (no overlay)
axes[1].plot(x_coords, y_coords, color="red", linewidth=0.5)
axes[1].invert_yaxis()  # To match image orientation
axes[1].set_title("Generated Wobble Path")
axes[1].axis("equal")
axes[1].axis("off")

plt.show()
