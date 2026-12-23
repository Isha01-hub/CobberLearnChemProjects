
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.applications.vgg16 import (
    VGG16,
    preprocess_input,
    decode_predictions
)
from tensorflow.keras.preprocessing import image

# File paths
folder = Path(__file__).resolve().parent
image_path = folder / "img.png"

if not image_path.exists():
    raise FileNotFoundError(f"Image not found: {image_path}")

# Load pretrained VGG16 model
print("Loading VGG16 model...")
model = VGG16(weights="imagenet")

# Load and resize the image
img = image.load_img(image_path, target_size=(224, 224))

# Convert image into a numerical array
img_array = image.img_to_array(img)

# Add batch dimension
img_batch = np.expand_dims(img_array, axis=0)

# Preprocess image for VGG16
processed_image = preprocess_input(img_batch.copy())

# Make predictions
predictions = model.predict(processed_image)

# Decode top five predictions
top_predictions = decode_predictions(predictions, top=5)[0]

print("\nCHAPTER 19 - IMAGE CLASSIFIER")
print("-" * 45)
print(f"Image: {image_path.name}")
print("\nTop 5 Predictions:")

results = []

for rank, (_, label, confidence) in enumerate(
        top_predictions, start=1):

    confidence_percent = float(confidence) * 100
    label = label.replace("_", " ")

    print(f"{rank}. {label}: {confidence_percent:.2f}%")

    results.append(
        (rank, label, confidence_percent)
    )

# Extension: 70% confidence threshold
threshold = 70.0
best_label = results[0][1]
best_confidence = results[0][2]

print("\nConfidence Threshold Analysis")
print(f"Threshold: {threshold:.0f}%")
print(f"Best prediction: {best_label}")
print(f"Confidence: {best_confidence:.2f}%")

if best_confidence >= threshold:
    decision = "Prediction accepted"
else:
    decision = "Prediction below threshold"

print(f"Decision: {decision}")

# Save predictions as CSV
with open(
    folder / "ImageClassifier_Results.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)
    writer.writerow(["Rank", "Class", "Confidence (%)"])
    writer.writerows(results)

# Save text output
with open(
    folder / "ImageClassifier_Output.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("Chapter 19 - Image Classifier\n\n")

    for rank, label, confidence in results:
        file.write(
            f"{rank}. {label}: {confidence:.2f}%\n"
        )

    file.write(f"\nThreshold: {threshold}%\n")
    file.write(f"Decision: {decision}\n")

# Display original image and predictions
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].imshow(img)
axes[0].set_title("Input Image")
axes[0].axis("off")

labels = [row[1] for row in results]
scores = [row[2] for row in results]

axes[1].barh(labels, scores, color="steelblue")
axes[1].invert_yaxis()

axes[1].axvline(
    threshold,
    color="red",
    linestyle="--",
    label="70% threshold"
)

axes[1].set_xlim(0, 100)
axes[1].set_xlabel("Confidence (%)")
axes[1].set_title("VGG16 Top 5 Predictions")
axes[1].legend()

plt.tight_layout()

plt.savefig(
    folder / "ImageClassifier_Predictions.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nAll output files saved successfully.")

plt.show()
