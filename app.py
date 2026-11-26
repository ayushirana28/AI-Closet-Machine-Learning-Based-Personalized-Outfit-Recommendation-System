import os
import uuid
from functools import wraps
from flask import (Flask, render_template, request, redirect, url_for, session, flash, jsonify)
from werkzeug.utils import secure_filename
import database as db
from ml.classifier import (predict_category, model_status, CLASSES)
from ml.attributes import (dominant_color, detect_pattern, PALETTE)
from ml.outfit_recommender import recommend_outfits

# APP CONFIGURATION
app = Flask(__name__)
app.secret_key = "change-this-secret-key-for-college-demo"

# Maximum upload size = 8 MB
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

# Upload location
UPLOAD_ROOT = os.path.join(app.static_folder, "uploads")

# Allowed image formats
ALLOWED = {"jpg", "jpeg", "png", "webp"}

# NEW AI CLOSET CATEGORIES
CATEGORIES = CLASSES
COLORS = sorted(PALETTE)
PATTERNS = ["Plain", "Patterned"]

# DATABASE
db.init_db()

# HELPERS
def login_required(view):
    @wraps(view)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            flash(
                "Please log in to continue.",
                "error"
            )
            return redirect(
                url_for("login")
            )
        return view(*args, **kwargs)
    return wrapper
def allowed(filename):
    return (
        "." in filename
        and
        filename.rsplit(".", 1)[1].lower()
        in ALLOWED
    )
def display_name(image_path):
    """  Converts:
    3/ab12cd34_blue_jeans.jpg
    into: blue_jeans.jpg
    """
    return os.path.basename(image_path).split(
        "_",
        1
    )[-1]
app.jinja_env.filters[
    "display_name"
] = display_name

# HOME
@app.route("/")
def home():
    return render_template(
        "index.html"
    )

# REGISTER
@app.route(
    "/register",
    methods=["GET", "POST"]
)
def register():
    if request.method == "POST":
        name = request.form[
            "name"
        ].strip()
        email = request.form[
            "email"
        ].strip()
        pw = request.form[
            "password"
        ]
        if (
            not name
            or not email
            or len(pw) < 6
        ):
            flash(
                "Fill all fields. Password needs at least 6 characters.",
                "error"
            )
        else:
            uid = db.add_user(
                name,
                email,
                pw
            )
            if uid is None:
                flash(
                    "That email is already registered. Try logging in.",
                    "error"
                )
            else:
                session["user_id"] = uid
                session["name"] = name

                flash(
                    f"Welcome to AI Closet, {name}!",
                    "success"
                )
                return redirect(
                    url_for("dashboard")
                )

    return render_template(
        "auth.html",
        mode="register"
    )

# LOGIN
@app.route(
    "/login",
    methods=["GET", "POST"]
)
def login():
    if request.method == "POST":
        user = db.verify_user(
            request.form["email"],
            request.form["password"]
        )
        if user:
            session["user_id"] = user[
                "user_id"
            ]
            session["name"] = user[
                "name"
            ]
            return redirect(
                url_for("dashboard")
            )
        flash(
            "Email or password is incorrect.",
            "error"
        )
    return render_template(
        "auth.html",
        mode="login"
    )

# LOGOUT
@app.route("/logout")
def logout():
    session.clear()
    flash(
        "You have been logged out.",
        "success"
    )
    return redirect(
        url_for("home")
    )

# DASHBOARD
@app.route("/dashboard")
@login_required
def dashboard():
    uid = session[
        "user_id"
    ]
    counts = db.count_by_category(
        uid
    )
    recent = db.get_wardrobe(
        uid
    )[:4]
    return render_template(
        "dashboard.html",
        counts=counts,
        total=sum(counts.values()),
        recent=recent
    )

# OUTFIT RECOMMENDATIONS
@app.route("/recommend", methods=["GET", "POST"])
@login_required
def recommend():
    counts = db.count_by_category(session["user_id"])
    occasion = request.values.get("occasion", "Casual")
    weather = request.values.get("weather", "Any")
    style = request.values.get("style", "Any")

    # Fetch only this logged-in user's wardrobe items.
    wardrobe_items = db.get_wardrobe(session["user_id"])
    outfits = recommend_outfits(
        wardrobe_items,
        occasion=occasion,
        weather=weather,
        style=style,
        limit=12
    )

    return render_template(
        "recommend.html",
        counts=counts,
        outfits=outfits,
        occasion=occasion,
        weather=weather,
        style=style
    )

# PROFILE
@app.route("/profile")
@login_required
def profile():
    user = db.get_user(
        session["user_id"]
    )
    counts = db.count_by_category(
        user["user_id"]
    )
    return render_template(
        "profile.html",
        user=user,
        total=sum(counts.values()),
        counts=counts
    )

# UPLOAD PAGE
@app.route("/upload")
@login_required
def upload():
    return render_template(
        "upload.html",
        # 22 AI classes
        categories=CATEGORIES,
        # Color extraction
        colors=COLORS,
        # Pattern extraction
        patterns=PATTERNS
    )

# AI IMAGE ANALYSIS
@app.route(
    "/api/analyze",
    methods=["POST"]
)
@login_required
def analyze():
    """  Upload image → AI classification → color detection →
    pattern detection.  Returns prediction as JSON.  """
    f = request.files.get(
        "image"
    )

    # Validate file
    if (
        not f
        or not f.filename
        or not allowed(f.filename)
    ):
        return jsonify(
            error=(
                "Please choose a JPG, PNG or WEBP image."
            )
        ), 400

    # Create user upload folder
    uid = str(
        session["user_id"]
    )
    folder = os.path.join(
        UPLOAD_ROOT,
        uid
    )
    os.makedirs(
        folder,
        exist_ok=True
    )

    # Generate safe unique filename
    original_filename = secure_filename(
        f.filename
    )
    fname = (
        f"{uuid.uuid4().hex[:8]}_"
        f"{original_filename}"
    )
    full = os.path.join(
        folder,
        fname
    )

    # Save image
    f.save(full)

    # AI ANALYSIS
    try:

        # NEW EfficientNetB0 model
        pred = predict_category(
            full
        )
        # Color extraction
        color = dominant_color(
            full
        )
        # Pattern detection
        pattern = detect_pattern(
            full
        )
    except Exception as e:

        # Delete image if processing fails
        try:
            os.remove(full)
        except OSError:
            pass
        return jsonify(
            error=f"Could not analyze this image: {e}"
        ), 400

    # Extract prediction information
    category = pred.get(
        "category",
        "Unknown"
    )
    confidence = float(
        pred.get(
            "confidence",
            0
        )
    )
    source = pred.get(
        "source",
        "EfficientNetB0"
    )

    # Confidence level
    if confidence >= 80:
        confidence_level = "High"
    elif confidence >= 60:
        confidence_level = "Medium"
    else:
        confidence_level = "Low"

    # Return result
    return jsonify(
        image_path=f"{uid}/{fname}",
        original_name=display_name(
            fname
        ),

        # AI prediction
        category=category,
        predicted_category=category,
        confidence=round(
            confidence,
            2
        ),
        confidence_level=confidence_level,
        source=source,

        # Additional AI attributes
        color=color,
        pattern=pattern,

        # Send all categories to frontend
        # if manual correction is required
        categories=CATEGORIES
    )

# SAVE CLOTHING ITEM
@app.route(
    "/api/save",
    methods=["POST"]
)
@login_required
def save():
    """
    Save the analyzed clothing item
    into the user's wardrobe.
    """
    d = request.get_json(
        force=True
    )
    uid = session[
        "user_id"
    ]
    path = d.get(
        "image_path",
        ""
    )

    # Security check
    if not path.startswith(
        f"{uid}/"
    ):
        return jsonify(
            error="Invalid image."
        ), 400

    # Category
    category = d.get(
        "category"
    )
    if category not in CATEGORIES:
        return jsonify(
            error="Invalid category."
        ), 400

    # Save to database
    db.add_clothing(uid, path, category, d.get("color"), d.get("pattern"),
        d.get("predicted_category"),
        d.get("confidence"),
        d.get("source"))
    return jsonify(
        ok=True,
        redirect=url_for(
            "wardrobe"
        )
    )

# WARDROBE
@app.route("/wardrobe")
@login_required
def wardrobe():
    cat = request.args.get(
        "category",
        "All"
    )
    items = db.get_wardrobe(
        session["user_id"],
        cat
    )
    return render_template(
        "wardrobe.html",
        items=items,
        active=cat,
        categories=CATEGORIES,
        colors=COLORS,
        patterns=PATTERNS
    )

# EDIT WARDROBE ITEM
@app.route(
    "/wardrobe/<int:cloth_id>/edit",
    methods=["POST"]
)
@login_required
def edit_item(
    cloth_id
):
    category = request.form.get(
        "category"
    )
    if category in CATEGORIES:
        db.update_clothing(
            session["user_id"],
            cloth_id,
            category,
            request.form.get(
                "color"
            ),
            request.form.get(
                "pattern"
            )
        )
        flash(
            "Item updated.",
            "success"
        )
    return redirect(
        url_for("wardrobe")
    )

# DELETE WARDROBE ITEM
@app.route(
    "/wardrobe/<int:cloth_id>/delete",
    methods=["POST"]
)
@login_required
def delete_item(
    cloth_id
):
    path = db.delete_clothing(
        session["user_id"],
        cloth_id
    )
    if path:
        try:
            os.remove(
                os.path.join(
                    UPLOAD_ROOT,
                    path
                )
            )
        except OSError:
            pass
        flash(
            "Item removed from your wardrobe.",
            "success"
        )
    return redirect(
        url_for("wardrobe")
    )

# GLOBAL TEMPLATE DATA
@app.context_processor
def inject_globals():
    return dict(
        model_status=model_status(),

        # Useful for templates
        ai_categories=CATEGORIES
    )

# RUN APP
if __name__ == "__main__":
    app.run(
        debug=True
    )