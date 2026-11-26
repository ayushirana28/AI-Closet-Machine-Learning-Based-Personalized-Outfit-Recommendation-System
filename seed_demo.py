"""Creates two demo users with DIFFERENT wardrobes to show per-user separation.
Run once after make_samples.py:  python seed_demo.py
Logins:  asha@demo.com / demo123    riya@demo.com / demo123"""
import os, shutil
import database as db
from ml.classifier import predict_category
from ml.attributes import dominant_color, detect_pattern

db.init_db()
HERE = os.path.dirname(__file__)
SAMPLES = os.path.join(HERE, "static", "sample_images")
UPLOADS = os.path.join(HERE, "static", "uploads")

PLAN = {("Asha", "asha@demo.com"): ["red_tshirt.jpg", "blue_jeans.jpg", "brown_jacket.jpg", "white_sneakers.jpg"],
        ("Riya", "riya@demo.com"): ["blue_striped_tshirt.jpg", "black_pants.jpg", "navy_coat.jpg", "black_shoes.jpg"]}

for (name, email), files in PLAN.items():
    uid = db.add_user(name, email, "demo123")
    if uid is None:
        print(f"{email} already exists - skipping"); continue
    os.makedirs(os.path.join(UPLOADS, str(uid)), exist_ok=True)
    for f in files:
        stored = f"seed0000_{f}"
        dest = os.path.join(UPLOADS, str(uid), stored)
        shutil.copy(os.path.join(SAMPLES, f), dest)
        p = predict_category(dest)
        db.add_clothing(uid, f"{uid}/{stored}", p["category"], dominant_color(dest),
                        detect_pattern(dest), p["category"], p["confidence"], p["source"])
    print(f"Created {name} (user_id={uid}) with {len(files)} items")
