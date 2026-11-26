"""
AI Closet - Dataset Preparation

Converts the Myntra dataset into 22 AI Closet classes.

Source:
dataset/myntradataset/

Output:
dataset/processed/

    ├── T-Shirt/
    ├── Shirt/
    ├── Top/
    ├── Kurti/
    ├── Dress/
    ├── Jeans/
    ├── Trousers/
    ├── Shorts/
    ├── Skirt/
    ├── Jacket-Blazer/
    ├── Hoodie-Sweatshirt/
    ├── Sneakers/
    ├── Formal-Shoes/
    ├── Heels/
    ├── Sandals/
    ├── Flats/
    ├── Saree/
    ├── Watch/
    ├── Earrings/
    ├── Handbag/
    ├── Belt/
    ├── Sunglasses/
    └── metadata.csv
"""

import os
import shutil
import pandas as pd

# PATHS
HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(HERE, "..")
SOURCE = os.path.join(
    PROJECT_ROOT,
    "dataset",
    "myntradataset"
)
CSV_PATH = os.path.join(SOURCE, "styles.csv")
IMAGE_DIR = os.path.join(SOURCE, "images")
OUTPUT = os.path.join(
    PROJECT_ROOT,
    "dataset",
    "processed"
)
METADATA_PATH = os.path.join(
    OUTPUT,
    "metadata.csv"
)

# ARTICLE TYPE → AI CLOSET CLASS
CLASS_MAP = {

    # ---------------- TOPS ----------------
    "Tshirts": "T-Shirt",
    "Shirts": "Shirt",
    "Tops": "Top",

    # ---------------- ETHNIC ----------------
    "Kurtas": "Kurti",
    "Kurtis": "Kurti",
    "Sarees": "Saree",

    # ---------------- DRESSES ----------------
    "Dresses": "Dress",

    # ---------------- BOTTOMS ----------------
    "Jeans": "Jeans",
    "Trousers": "Trousers",
    "Shorts": "Shorts",
    "Skirts": "Skirt",

    # ---------------- OUTERWEAR ----------------
    "Jackets": "Jacket-Blazer",
    "Blazers": "Jacket-Blazer",
    "Waistcoats": "Jacket-Blazer",
    "Sweatshirts": "Hoodie-Sweatshirt",
    "Hoodies": "Hoodie-Sweatshirt",

    # ---------------- FOOTWEAR ----------------
    "Casual Shoes": "Sneakers",
    "Sports Shoes": "Sneakers",
    "Formal Shoes": "Formal-Shoes",
    "Heels": "Heels",
    "Sandals": "Sandals",
    "Sports Sandals": "Sandals",
    "Flats": "Flats",

    # ---------------- ACCESSORIES ----------------
    "Watches": "Watch",
    "Earrings": "Earrings",
    "Handbags": "Handbag",
    "Belts": "Belt",
    "Sunglasses": "Sunglasses",
}

# CREATE OUTPUT FOLDERS
def create_output_folders():
    os.makedirs(OUTPUT, exist_ok=True)
    classes = sorted(set(CLASS_MAP.values()))
    for category in classes:
        os.makedirs(
            os.path.join(
                OUTPUT,
                category
            ),
            exist_ok=True
        )
    print("Output folders ready.")
    print("Location:", os.path.abspath(OUTPUT))

# FIND IMAGE
def find_image(image_id):
    image_id = str(image_id).strip()
    extensions = [
        ".jpg",
        ".jpeg",
        ".png",
        ".webp"
    ]
    for ext in extensions:
        path = os.path.join(
            IMAGE_DIR,
            image_id + ext
        )
        if os.path.exists(path):
            return path
    return None

# MAIN
def main():
    print("=" * 60)
    print("AI CLOSET - DATASET PREPARATION")
    print("=" * 60)

    # CHECK SOURCE
    if not os.path.exists(CSV_PATH):
        print("\nERROR:")
        print("styles.csv was not found.")
        print("\nExpected:")
        print(CSV_PATH)
        return
    if not os.path.exists(IMAGE_DIR):
        print("\nERROR:")
        print("Images folder was not found.")
        print("\nExpected:")
        print(IMAGE_DIR)
        return

    # LOAD CSV
    print("\nLoading styles.csv...")
    df = pd.read_csv(
        CSV_PATH,
        engine="python",
        on_bad_lines="skip"
    )
    print("Rows in dataset:", len(df))

    # REQUIRED COLUMNS
    required_columns = [
        "id",
        "gender",
        "masterCategory",
        "subCategory",
        "articleType",
        "baseColour",
        "season",
        "year",
        "usage",
        "productDisplayName"
    ]
    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]
    if missing_columns:
        print("\nERROR:")
        print("Missing columns:")
        for col in missing_columns:
            print("-", col)
        return

    # CREATE FOLDERS
    create_output_folders()

    # STATISTICS
    copied = 0
    missing = 0
    skipped = 0
    class_counts = {}
    metadata_rows = []

    # PROCESS DATASET
    print("\nProcessing images...\n")
    for _, row in df.iterrows():
        image_id = str(row["id"]).strip()
        article_type = str(
            row["articleType"]
        ).strip()

        # IGNORE UNWANTED ARTICLE TYPES
        if article_type not in CLASS_MAP:
            skipped += 1
            continue

        # GET AI CLOSET CLASS
        target_class = CLASS_MAP[article_type]

        # FIND IMAGE
        source_image = find_image(image_id)
        if source_image is None:
            missing += 1
            continue

        # TARGET FOLDER
        target_folder = os.path.join(
            OUTPUT,
            target_class
        )
        os.makedirs(
            target_folder,
            exist_ok=True
        )

        # COPY IMAGE
        filename = os.path.basename(
            source_image
        )
        target_image = os.path.join(
            target_folder,
            filename
        )
        if not os.path.exists(target_image):
            shutil.copy2(
                source_image,
                target_image
            )
            copied += 1

        # CLASS COUNT
        class_counts[target_class] = (
            class_counts.get(
                target_class,
                0
            ) + 1
        )

        # SAVE METADATA
        metadata_rows.append({
            "image_id": image_id,
            "image_path": os.path.join(
                target_class,
                filename
            ),
            "class": target_class,
            "article_type": article_type,
            "gender": row["gender"],
            "master_category": row["masterCategory"],
            "sub_category": row["subCategory"],
            "base_colour": row["baseColour"],
            "season": row["season"],
            "year": row["year"],
            "usage": row["usage"],
            "product_name": row[
                "productDisplayName"
            ]
        })

    # SAVE METADATA CSV
    metadata_df = pd.DataFrame(
        metadata_rows
    )
    metadata_df.to_csv(
        METADATA_PATH,
        index=False
    )

    # RESULTS
    print("\n" + "=" * 60)
    print("DATASET PREPARATION COMPLETE")
    print("=" * 60)
    print("\nImages copied:", copied)
    print("Images missing:", missing)
    print("Rows skipped:", skipped)
    print("\nCLASS DISTRIBUTION")
    print("-" * 40)
    for category in sorted(class_counts):
        print(
            f"{category:<22}"
            f"{class_counts[category]}"
        )
    print("\nMetadata saved:")
    print(
        os.path.abspath(
            METADATA_PATH
        )
    )
    print("\nProcessed dataset:")
    print(
        os.path.abspath(
            OUTPUT
        )
    )
    print("\nYou can now inspect the dataset before training.")

# RUN
if __name__ == "__main__":
    main()