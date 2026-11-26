import os
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

# PATHS
BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)
DATASET_DIR = os.path.join(
    BASE_DIR,
    "dataset",
    "processed"
)
MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "closet_efficientnet.keras"
)
CLASS_NAMES_PATH = os.path.join(
    BASE_DIR,
    "models",
    "class_names.json"
)
RESULTS_DIR = os.path.join(
    BASE_DIR,
    "ml",
    "training_results"
)
os.makedirs(
    RESULTS_DIR,
    exist_ok=True
)

# LOAD CLASS NAMES
with open(
    CLASS_NAMES_PATH,
    "r",
    encoding="utf-8"
) as f:
    data = json.load(f)
if isinstance(data, list):

    CLASS_NAMES = data
elif isinstance(data, dict):
    CLASS_NAMES = data.get(
        "classes",
        data.get("class_names")
    )
else:
    raise ValueError(
        "Invalid class_names.json format."
    )
print("=" * 60)
print("AI CLOSET MODEL EVALUATION")
print("=" * 60)
print(
    f"Number of classes: {len(CLASS_NAMES)}"
)
print(
    "Classes:"
)
for i, name in enumerate(CLASS_NAMES):
    print(
        f"{i:2d}  {name}"
    )
    
# CHECK DATASET
if not os.path.exists(DATASET_DIR):
    raise FileNotFoundError(
     f"Processed dataset not found:\n{DATASET_DIR}"
    )
print("\nDataset:")
print(DATASET_DIR)

# LOAD VALIDATION DATA
print("\nLoading validation dataset...")
validation_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    labels="inferred",
    label_mode="int",
    class_names=CLASS_NAMES,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=(224, 224),
    batch_size=32,
    shuffle=False
)
print(
    f"\nValidation batches: {len(validation_ds)}"
)

# LOAD MODEL
print("\nLoading trained model...")
model = tf.keras.models.load_model(
    MODEL_PATH
)
print(
    "Model loaded successfully."
)

# PREDICTIONS
print("\nRunning predictions...")
print("Please wait...")
y_true = []
y_pred = []
for images, labels in validation_ds:
    predictions = model.predict(
        images,
        verbose=0
    )
    predicted_classes = np.argmax(
        predictions,
        axis=1
    )
    y_true.extend(
        labels.numpy()
    )
    y_pred.extend(
        predicted_classes
    )
y_true = np.array(
    y_true
)
y_pred = np.array(
    y_pred
)

# OVERALL ACCURACY
accuracy = accuracy_score(
    y_true,
    y_pred
)
print("\n")
print("=" * 60)
print("OVERALL VALIDATION ACCURACY")
print("=" * 60)
print(
    f"{accuracy * 100:.2f}%"
)

# CLASSIFICATION REPORT
print("\n")
print("=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)
report = classification_report(
    y_true,
    y_pred,
    labels=np.arange(len(CLASS_NAMES)),
    target_names=CLASS_NAMES,
    digits=4,
    zero_division=0
)
print(report)
# Save report
report_path = os.path.join(
    RESULTS_DIR,
    "classification_report.txt"
)
with open(
    report_path,
    "w",
    encoding="utf-8"
) as f:
    f.write(
        "AI CLOSET CLASSIFICATION REPORT\n"
    )
    f.write(
        "=" * 60 + "\n\n"
    )
    f.write(
        f"Validation Accuracy: "
        f"{accuracy * 100:.2f}%\n\n"
    )
    f.write(report)

# CONFUSION MATRIX
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=np.arange(len(CLASS_NAMES))
)

# PRINT CONFUSION MATRIX
print("\n")
print("=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)
print(cm)

# FIND MOST CONFUSED CLASSES
print("\n")
print("=" * 60)
print("MOST CONFUSED CLASS PAIRS")
print("=" * 60)
confusions = []
for i in range(
    len(CLASS_NAMES)
):
    for j in range(
        len(CLASS_NAMES)
    ):
        if i != j and cm[i][j] > 0:
            confusions.append(
                (
                    cm[i][j],
                    CLASS_NAMES[i],
                    CLASS_NAMES[j]
                )
            )
confusions.sort(
    reverse=True
)
for count, actual, predicted in confusions[:15]:
    print(
        f"{actual:20s} → "
        f"{predicted:20s} : "
        f"{count}"
    )
    
# CONFUSION MATRIX IMAGE
fig_size = max(
    12,
    len(CLASS_NAMES) * 0.6
)
plt.figure(
    figsize=(fig_size, fig_size)
)
plt.imshow(
    cm,
    interpolation="nearest"
)
plt.title(
    "AI Closet - Confusion Matrix"
)
plt.colorbar()
tick_marks = np.arange(
    len(CLASS_NAMES)
)
plt.xticks(
    tick_marks,
    CLASS_NAMES,
    rotation=90
)
plt.yticks(
    tick_marks,
    CLASS_NAMES
)
plt.xlabel(
    "Predicted Class"
)
plt.ylabel(
    "Actual Class"
)
plt.tight_layout()
cm_path = os.path.join(
    RESULTS_DIR,
    "confusion_matrix.png"
)
plt.savefig(
    cm_path,
    dpi=200,
    bbox_inches="tight"
)
plt.close()

# FINISHED
print("\n")
print("=" * 60)
print("EVALUATION COMPLETE")
print("=" * 60)
print(f"Classification report:")
print(report_path)
print(f"\nConfusion matrix:")
print(cm_path)
print("\nNow we can identify exactly which classes "
    "need improvement.")