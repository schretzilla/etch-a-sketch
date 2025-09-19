import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


def raster_wobble_path(image_path, out_size=(100, 100), max_amp=5, freq=2):
    """
    Generate a continuous raster-scan path with wobble amplitude
    modulated by image brightness (vertical wobble).
    """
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

def sample_points(img, num_points=2000):
    """
    Sample points from the image, with darker pixels more likely to be chosen.
    """
    h, w = img.shape
    ys, xs = np.indices((h, w))
    brightness = 255 - img  # darker = higher weight
    weights = brightness.flatten().astype(float)
    weights /= weights.sum()

    indices = np.random.choice(len(weights), size=num_points, replace=False, p=weights)
    points = np.column_stack((xs.flatten()[indices], ys.flatten()[indices]))
    return points


def nearest_neighbor_tsp(points):
    """
    Simple nearest-neighbor heuristic for TSP.
    """
    n = len(points)
    unvisited = set(range(1, n))
    tour = [0]

    while unvisited:
        last = tour[-1]
        next_city = min(unvisited, key=lambda i: np.linalg.norm(points[i] - points[last]))
        unvisited.remove(next_city)
        tour.append(next_city)

    return tour


def two_opt_random(route, points, n_swaps=1000):
    """
    Randomized 2-opt improvement: test n_swaps random pairs of edges.
    """
    def dist(a, b):
        return np.linalg.norm(points[a] - points[b])

    for _ in range(n_swaps):
        i, j = sorted(np.random.choice(len(route), 2, replace=False))
        if j - i < 2:
            continue
        d1 = dist(route[i - 1], route[i]) + dist(route[j - 1], route[j])
        d2 = dist(route[i - 1], route[j - 1]) + dist(route[i], route[j])
        if d2 < d1:
            route[i:j] = reversed(route[i:j])
    return route


def tsp_art(img, num_points=2000, use_two_opt=False, n_swaps=1000):
    """
    Generate TSP art path for the given image.
    """
    points = sample_points(img, num_points=num_points)
    tour = nearest_neighbor_tsp(points)
    if use_two_opt:
        tour = two_opt_random(tour, points, n_swaps=n_swaps)
    path = points[tour]
    return path

def hilbert_curve(order):
    """
    Generate Hilbert curve coordinates for a given order.
    """
    def hilbert(n, x0, y0, xi, xj, yi, yj):
        if n <= 0:
            x = x0 + (xi + yi) // 2
            y = y0 + (xj + yj) // 2
            return [(x, y)]
        else:
            return (
                hilbert(n - 1, x0, y0, yi // 2, yj // 2, xi // 2, xj // 2) +
                hilbert(n - 1, x0 + xi // 2, y0 + xj // 2, xi // 2, xj // 2, yi // 2, yj // 2) +
                hilbert(n - 1, x0 + xi // 2 + yi // 2, y0 + xj // 2 + yj // 2,
                        xi // 2, xj // 2, yi // 2, yj // 2) +
                hilbert(n - 1, x0 + xi // 2 + yi, y0 + xj // 2 + yj,
                        -yi // 2, -yj // 2, -xi // 2, -xj // 2)
            )

    size = 2 ** order
    return hilbert(order, 0, 0, size, 0, 0, size)


def hilbert_modulated_path(image_path, order=6, max_amp=5):
    """
    Generate a Hilbert curve path modulated by image brightness.
    """
    img_size = 2 ** order
    img = Image.open(image_path).convert("L")
    img = img.resize((img_size, img_size))
    img = np.array(img)

    hilbert_pts = hilbert_curve(order)
    path = []

    for (x, y) in hilbert_pts:
        brightness = img[y % img_size, x % img_size]
        amp = max_amp * (1 - brightness / 255)
        path.append((x, y + amp))

    return path, img

# --- Main execution ---

imagePath = "./images/butterfly.png"
screenHeight, screenWidth = 100, 100

# Raster wobble (vertical)
raster_path_v, img = raster_wobble_path(imagePath, out_size=(screenHeight, screenWidth), max_amp=2, freq=45)
x_v, y_v = zip(*raster_path_v)

# Hilbert modulation
hilbert_path, hilbert_img = hilbert_modulated_path(imagePath, order=7, max_amp=4)
hx, hy = zip(*hilbert_path)

# TSP art
tsp_path = tsp_art(img, num_points=1500, use_two_opt=True, n_swaps=2000)

# --- Plot side by side ---
fig, axes = plt.subplots(1, 4, figsize=(24, 6))

axes[0].imshow(img, cmap="gray", extent=[0, screenHeight, screenWidth, 0])
axes[0].set_title("Input Image (Resized)")
axes[0].axis("off")

axes[1].plot(x_v, y_v, color="red", linewidth=0.5)
axes[1].invert_yaxis()
axes[1].set_title("Raster Wobble (Vertical)")
axes[1].axis("equal")
axes[1].axis("off")

axes[2].plot(hx, hy, color="green", linewidth=0.5)
axes[2].invert_yaxis()
axes[2].set_title("Hilbert Modulated Path")
axes[2].axis("equal")
axes[2].axis("off")

axes[3].plot(tsp_path[:, 0], tsp_path[:, 1], color="blue", linewidth=0.5)
axes[3].invert_yaxis()
axes[3].set_title("TSP Art Path")
axes[3].axis("equal")
axes[3].axis("off")

plt.show()
