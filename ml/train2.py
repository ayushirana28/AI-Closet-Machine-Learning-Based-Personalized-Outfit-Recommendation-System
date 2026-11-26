"""AI Closet - 22 Class Clothing Classifier
EfficientNet-B0 Transfer Learning
IMPORTANT:This version uses a STRATIFIED train/validation split so that
all 22 clothing classes are represented in both datasets."""

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt

# PATHS
HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(HERE, "..")
DATASET_DIR = os.path.join(
    PROJECT_ROOT,
    "dataset",
    "processed"
)
MODEL_DIR = os.path.join(
    PROJECT_ROOT,
    "models"
)
OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "ml",
    "training_results"
)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# SETTINGS
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15
FINE_TUNE_EPOCHS = 8
VALIDATION_SPLIT = 0.20
SEED = 42

# GPU CHECK
print("=" * 70)
print("AI CLOSET - MODEL TRAINING")
print("=" * 70)
gpus = tf.config.list_physical_devices("GPU")
if gpus:
    print("\nGPU detected:")
    for gpu in gpus:
        print(gpu)
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(
                gpu,
                True
            )
    except Exception as e:
        print("GPU configuration warning:", e)
else:
    print("\nNo GPU detected.")
    print("Training will use CPU.")
    
# FIND CLASSES
print("\n" + "=" * 70)
print("LOADING DATASET")
print("=" * 70)
if not os.path.exists(DATASET_DIR):
    raise FileNotFoundError(
        f"Dataset directory not found:\n{DATASET_DIR}"
    )
# Only folders are treated as classes
class_names = sorted(
    [
        name
        for name in os.listdir(DATASET_DIR)
        if os.path.isdir(
            os.path.join(DATASET_DIR, name)
        )
    ]
)
NUM_CLASSES = len(class_names)
print("\nNumber of classes:", NUM_CLASSES)
print("\nClasses:")
for i, name in enumerate(class_names):
    print(f"{i:2d}: {name}")
if NUM_CLASSES != 22:
    print(
        f"\nWARNING: Expected 22 classes but found "
        f"{NUM_CLASSES}."
    )
    
# COLLECT IMAGE PATHS
print("\nCollecting image files...")
VALID_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".webp"
)
image_paths = []
image_labels = []
for class_index, class_name in enumerate(class_names):
    class_folder = os.path.join(
        DATASET_DIR,
        class_name
    )
    files = []
    for filename in os.listdir(class_folder):
        if filename.lower().endswith(
            VALID_EXTENSIONS
        ):
            files.append(
                os.path.join(
                    class_folder,
                    filename
                )
            )
    print(
        f"{class_name:<22} {len(files):>6} images"
    )
    image_paths.extend(files)
    image_labels.extend(
        [class_index] * len(files)
    )
image_paths = np.array(image_paths)
image_labels = np.array(image_labels)
print("\nTotal images:", len(image_paths))

# STRATIFIED TRAIN / VALIDATION SPLIT
print("\n" + "=" * 70)
print("CREATING STRATIFIED TRAIN / VALIDATION SPLIT")
print("=" * 70)
train_paths, val_paths, train_labels, val_labels = train_test_split(
    image_paths,
    image_labels,
    test_size=VALIDATION_SPLIT,
    random_state=SEED,
    stratify=image_labels
)
print("\nTraining images:", len(train_paths))
print("Validation images:", len(val_paths))

# VERIFY SPLIT
print("\n" + "=" * 70)
print("TRAINING CLASS DISTRIBUTION")
print("=" * 70)
train_counts = np.bincount(
    train_labels,
    minlength=NUM_CLASSES
)
val_counts = np.bincount(
    val_labels,
    minlength=NUM_CLASSES
)
for i, class_name in enumerate(class_names):
    print(
        f"{class_name:<22} "
        f"Train: {train_counts[i]:>5}   "
        f"Validation: {val_counts[i]:>5}"
    )

# SAFETY CHECK
missing_train = [
    class_names[i]
    for i, count in enumerate(train_counts)
    if count == 0
]
missing_val = [
    class_names[i]
    for i, count in enumerate(val_counts)
    if count == 0
]
if missing_train:
    raise ValueError(
        "These classes are missing from training:\n"
        + "\n".join(missing_train)
    )
if missing_val:
    raise ValueError(
        "These classes are missing from validation:\n"
        + "\n".join(missing_val)
    )
print(
    "\nSUCCESS: Every class is present in both "
    "training and validation."
)

# SAVE CLASS NAMES
class_names_path = os.path.join(
    MODEL_DIR,
    "class_names.json"
)
with open(
    class_names_path,
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        class_names,
        f,
        indent=4
    )
print("\nClass names saved:")
print(class_names_path)

# IMAGE LOADING FUNCTION
def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.image.decode_image(
        image,
        channels=3,
        expand_animations=False
    )
    image = tf.image.resize(
        image,
        IMAGE_SIZE
    )
    image = tf.cast(
        image,
        tf.float32
    )
    image.set_shape(
        [
            IMAGE_SIZE[0],
            IMAGE_SIZE[1],
            3
        ]
    )
    return image, label

# CREATE TF.DATA DATASETS
print("\nCreating TensorFlow datasets...")
AUTOTUNE = tf.data.AUTOTUNE
train_dataset = tf.data.Dataset.from_tensor_slices(
    (
        train_paths,
        train_labels
    )
)
train_dataset = train_dataset.shuffle(
    buffer_size=len(train_paths),
    seed=SEED,
    reshuffle_each_iteration=True
)
train_dataset = train_dataset.map(
    load_image,
    num_parallel_calls=AUTOTUNE
)
train_dataset = train_dataset.batch(
    BATCH_SIZE
)
train_dataset = train_dataset.prefetch(
    AUTOTUNE
)
validation_dataset = tf.data.Dataset.from_tensor_slices(
    (
        val_paths,
        val_labels
    )
)
validation_dataset = validation_dataset.map(
    load_image,
    num_parallel_calls=AUTOTUNE
)
validation_dataset = validation_dataset.batch(
    BATCH_SIZE
)
validation_dataset = validation_dataset.prefetch(
    AUTOTUNE
)

# CLASS WEIGHTS
print("\n" + "=" * 70)
print("CALCULATING CLASS WEIGHTS")
print("=" * 70)
class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(
        NUM_CLASSES
    ),
    y=train_labels
)
class_weights = {
    i: float(weight)
    for i, weight in enumerate(
        class_weights_array
    )
}
print("\nClass weights:")
for i, weight in class_weights.items():
    print(
        f"{class_names[i]:<22} "
        f"{weight:.3f}"
    )
    
# DATA AUGMENTATION
data_augmentation = keras.Sequential(
    [
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.10),
        layers.RandomContrast(0.10)
    ],
    name="data_augmentation"
)

# BUILD EFFICIENTNET-B0
print("\n" + "=" * 70)
print("BUILDING EFFICIENTNET-B0 MODEL")
print("=" * 70)
base_model = keras.applications.EfficientNetB0(
    include_top=False,
    weights="imagenet",
    input_shape=(
        IMAGE_SIZE[0],
        IMAGE_SIZE[1],
        3
    )
)
# Freeze pretrained layers initially
base_model.trainable = False
inputs = keras.Input(
    shape=(
        IMAGE_SIZE[0],
        IMAGE_SIZE[1],
        3
    )
)
x = data_augmentation(
    inputs
)
x = base_model(
    x,
    training=False
)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(
    0.30
)(x)
outputs = layers.Dense(
    NUM_CLASSES,
    activation="softmax"
)(x)
model = keras.Model(
    inputs,
    outputs
)

# COMPILE PHASE 1
model.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=[
        "accuracy"
    ]
)
model.summary()

# CALLBACKS
best_model_path = os.path.join(
    MODEL_DIR,
    "closet_efficientnet_v2.keras"
)
callbacks = [
    keras.callbacks.ModelCheckpoint(
        best_model_path,
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    ),
    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True,
        verbose=1
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=2,
        min_lr=1e-7,
        verbose=1
    )
]

# PHASE 1 - TRANSFER LEARNING
print("\n" + "=" * 70)
print("PHASE 1 - TRANSFER LEARNING")
print("=" * 70)
history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

# PHASE 2 - FINE TUNING
print("\n" + "=" * 70)
print("PHASE 2 - FINE TUNING")
print("=" * 70)
base_model.trainable = True
# Freeze early EfficientNet layers
for layer in base_model.layers[:-30]:
    layer.trainable = False
model.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=1e-5
    ),
    loss="sparse_categorical_crossentropy",
    metrics=[
        "accuracy"
    ]
)
fine_tune_history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=FINE_TUNE_EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

# LOAD BEST MODEL
print("\nLoading best model...")
best_model = keras.models.load_model(
    best_model_path
)

# FINAL VALIDATION EVALUATION
print("\n" + "=" * 70)
print("FINAL VALIDATION EVALUATION")
print("=" * 70)
results = best_model.evaluate(
    validation_dataset,
    verbose=1
)
print(
    f"\nFinal validation loss: "
    f"{results[0]:.4f}"
)
print(
    f"Final validation accuracy: "
    f"{results[1] * 100:.2f}%"
)

# SAVE TRAINING HISTORY
history_data = {
    "phase1": {
        key: [
            float(x)
            for x in values
        ]
        for key, values
        in history.history.items()
    },
    "phase2": {
        key: [
            float(x)
            for x in values
        ]
        for key, values
        in fine_tune_history.history.items()
    }
}
history_path = os.path.join(
    OUTPUT_DIR,
    "training_history.json"
)
with open(
    history_path,
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        history_data,
        f,
        indent=4
    )

# PLOT TRAINING
accuracy = (history.history["accuracy"]+fine_tune_history.history["accuracy"])
val_accuracy = (history.history["val_accuracy"]+fine_tune_history.history["val_accuracy"])
loss = (history.history["loss"]+fine_tune_history.history["loss"])
val_loss = (history.history["val_loss"]+fine_tune_history.history["val_loss"])

# ACCURACY GRAPH
plt.figure()
plt.plot(
    accuracy,
    label="Training Accuracy"
)
plt.plot(
    val_accuracy,
    label="Validation Accuracy"
)
plt.title(
    "AI Closet - Training Accuracy"
)
plt.xlabel(
    "Epoch"
)
plt.ylabel(
    "Accuracy"
)
plt.legend()
plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "accuracy.png"
    )
)
plt.close()

# LOSS GRAPH
plt.figure()
plt.plot(loss, label="Training Loss")
plt.plot(val_loss, label="Validation Loss")
plt.title("AI Closet - Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "loss.png"
    )
)
plt.close()

# SAVE FINAL MODEL
best_model.save(
    best_model_path
)

# FINAL INFORMATION
print("\n" + "=" * 70)
print("TRAINING COMPLETE")
print("=" * 70)
print("\nModel:")
print(best_model_path)
print("\nClass names:")
print(class_names_path)
print("\nTraining results:")
print(OUTPUT_DIR)
print("\nFinal validation accuracy:")
print(
    f"{results[1] * 100:.2f}%"
)
print(
    "\nAI Closet classifier is ready."
)