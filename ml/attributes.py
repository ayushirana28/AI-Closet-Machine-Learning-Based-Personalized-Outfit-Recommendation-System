import cv2
import numpy as np

# COLOUR PALETTE
# Name -> (R, G, B)
PALETTE = {
    "Black": (25, 25, 25),
    "White": (240, 240, 240),
    "Grey": (128, 128, 128),
    "Red": (200, 30, 40),
    "Orange": (240, 130, 30),
    "Yellow": (240, 210, 40),
    "Green": (40, 150, 60),
    "Blue": (40, 80, 200),
    "Navy": (20, 30, 90),
    "Purple": (130, 60, 160),
    "Pink": (240, 130, 170),
    "Brown": (110, 70, 40),
    "Beige": (215, 195, 160),
}

# DOMINANT COLOUR
def dominant_color(path):
    """Estimate the dominant clothing colour.
    Process:
        1. Load image
        2. Resize image
        3. Estimate border/background colour
        4. Remove pixels close to the background
        5. Apply K-means clustering
        6. Select the largest cluster
        7. Map the resulting RGB value to the nearest palette colour
    Returns:
        str: detected colour name
    """
    img = cv2.imread(path)
    if img is None:
        return "Unknown"
    img = cv2.resize(img, (100, 100))
    rgb = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2RGB
    )

    # Estimate background from image borders
    border_pixels = np.concatenate(
        [
            rgb[0],
            rgb[-1],
            rgb[:, 0],
            rgb[:, -1]
        ],
        axis=0
    )
    background = np.median(
        border_pixels,
        axis=0
    )

    # Remove pixels close to the estimated background
    pixels = rgb.reshape(-1, 3).astype(
        np.float32
    )
    distances = np.linalg.norm(
        pixels - background,
        axis=1
    )
    foreground = pixels[distances > 40]

    # If background removal removes too much,
    # use the complete image.
    if len(foreground) < 200:
        foreground = pixels

    # K-means clustering
    if len(foreground) < 3:
        representative = np.mean(
            foreground,
            axis=0
        )
    else:
        criteria = (
            cv2.TERM_CRITERIA_EPS
            + cv2.TERM_CRITERIA_MAX_ITER,
            10,
            1.0
        )
        try:
            _, labels, centres = cv2.kmeans(
                foreground,
                3,
                None,
                criteria,
                3,
                cv2.KMEANS_PP_CENTERS
            )
            counts = np.bincount(
                labels.flatten()
            )
            representative = centres[
                np.argmax(counts)
            ]
        except cv2.error:
            representative = np.mean(
                foreground,
                axis=0
            )

    # Map RGB value to nearest palette colour
    representative = np.asarray(
        representative,
        dtype=np.float32
    )
    closest_colour = min(
        PALETTE,
        key=lambda name: np.linalg.norm(
            np.asarray(
                PALETTE[name],
                dtype=np.float32
            ) - representative
        )
    )
    return closest_colour

# PATTERN DETECTION
def detect_pattern(path):
    """Estimate whether clothing is plain or patterned.
    Uses edge density from the central portion of the image.
    Returns:
        "Plain"
        "Patterned"
    """
    img = cv2.imread(
        path,
        cv2.IMREAD_GRAYSCALE
    )
    if img is None:
        return "Plain"
    img = cv2.resize(
        img,
        (128, 128)
    )

    # Ignore outer region because it may contain
    # background/borders.
    img = img[30:98, 30:98]

    # Smooth image to reduce noise.
    blurred = cv2.GaussianBlur(
        img,
        (5, 5),
        0
    )

    # Detect edges.
    edges = cv2.Canny(
        blurred,
        60,
        140
    )
    edge_density = (
        edges.mean() / 255.0
    )
    return (
        "Patterned"
        if edge_density > 0.06
        else "Plain"
    )