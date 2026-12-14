
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import convolve2d

# 1. Create a digitized 5 x 5 image
image = np.zeros((5, 5), dtype=int)
image[2, :] = 1
image[:, 2] = 1

print("Original Image:")
print(image)
print("Image shape:", image.shape)

# 2. Create convolution filters
horizontal = np.array([
    [1, 1, 1],
    [0, 0, 0],
    [-1, -1, -1]
])

vertical = horizontal.T

diagonal = np.array([
    [0, 1, 1],
    [-1, 0, 1],
    [-1, -1, 0]
])

filters = {
    "Horizontal": horizontal,
    "Vertical": vertical,
    "Diagonal": diagonal
}

# 3. Apply filters and ReLU
results = {}

for name, kernel in filters.items():
    feature_map = convolve2d(
        image, kernel,
        mode="same",
        boundary="fill",
        fillvalue=0
    )

    relu_map = np.maximum(0, feature_map)
    results[name] = (feature_map, relu_map)

    print(f"\n{name} Filter:")
    print(kernel)

    print("Raw Feature Map:")
    print(feature_map)

    print("Highest activation:", feature_map.max())
    print("Lowest activation:", feature_map.min())

    print("ReLU Feature Map:")
    print(relu_map)

# 4. Visualize the results
fig, axes = plt.subplots(2, 4, figsize=(14, 7))

axes[0, 0].imshow(image, cmap="gray_r")
axes[0, 0].set_title("Original Image")
axes[1, 0].axis("off")

for i, (name, maps) in enumerate(results.items(), start=1):
    raw, relu = maps

    axes[0, i].imshow(raw, cmap="coolwarm",
                      vmin=-3, vmax=3)
    axes[0, i].set_title(f"{name}: Raw")

    axes[1, i].imshow(relu, cmap="viridis",
                      vmin=0, vmax=3)
    axes[1, i].set_title(f"{name}: ReLU")

for ax in axes.flat:
    ax.set_xticks([])
    ax.set_yticks([])

fig.suptitle("Chapter 14: Convolution and Feature Detection")
plt.tight_layout()

# 5. Save sample output
output = Path(__file__).resolve().parent
plt.savefig(output / "Convolution_Feature_Maps.png",
            dpi=300, bbox_inches="tight")

plt.show()
