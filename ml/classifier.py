import json
from pathlib import Path
import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "closet_efficientnet_v2.keras"
CLASSES_PATH = BASE_DIR / "models" / "class_names.json"
IMG_SIZE = (224, 224)
_model = None
CLASSES = []
def _load_model():
    """Load V2 and its trained class mapping once."""
    global _model, CLASSES
    if _model is not None:
        return _model
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"V2 model not found: {MODEL_PATH}")
    if not CLASSES_PATH.exists():
        raise FileNotFoundError(f"Class mapping not found: {CLASSES_PATH}")
    with open(CLASSES_PATH, "r", encoding="utf-8") as f:
        class_data = json.load(f)

    # Supports either a JSON list or a dictionary containing class names.
    if isinstance(class_data, list):
        CLASSES.clear()
        CLASSES.extend(class_data)
    elif isinstance(class_data, dict):
        CLASSES = (
            class_data.get("classes")
            or class_data.get("class_names")
            or []
        )
    else:
        raise ValueError("Unsupported class mapping format.")
    if not CLASSES:
        raise ValueError("No class names found in class_names.json.")
    import tensorflow as tf
    model = tf.keras.models.load_model(MODEL_PATH)
    output_count = int(model.output_shape[-1])
    if output_count != len(CLASSES):
        raise ValueError(
            f"V2 outputs {output_count} classes, "
            f"but class mapping contains {len(CLASSES)}."
        )
    _model = model
    print("[AI Closet] V2 model loaded successfully.")
    return _model
def model_status():
    try:
        _load_model()
        return "EfficientNet-B0 V2 (trained)"
    except Exception as exc:
        return f"Model unavailable: {exc}"
def predict_category(path):
    """Return the top category, confidence, and source."""
    model = _load_model()
    with Image.open(path) as image:
        image = image.convert("RGB").resize(IMG_SIZE)
        array = np.asarray(image, dtype=np.float32)
    probabilities = model.predict(
        np.expand_dims(array, axis=0),
        verbose=0
    )[0]
    index = int(np.argmax(probabilities))
    return {
        "category": CLASSES[index],
        "confidence": round(float(probabilities[index]) * 100, 1),
        "source": "EfficientNet-B0 V2"
    }