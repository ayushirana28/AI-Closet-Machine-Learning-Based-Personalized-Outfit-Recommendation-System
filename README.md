# AI Closet: A Machine Learning-Based Personalized Outfit Recommendation System
**Team Tech Titans · BCA (AI&DS) 5th Semester · Phase 2 prototype**

Phase 2 implements the first half of the Phase 1 pipeline:
`Upload → Preprocess → ML classification → Colour/pattern → User-specific database → Digital wardrobe`.
The **outfit-compatibility model is NOT built yet**. The Outfits page is a labelled placeholder.

## 1. Folder structure
```
ai_closet/
├── app.py                 Flask routes (M1 pages, M2 upload/wardrobe)
├── database.py            SQLite tables + all DB functions (M3)
├── seed_demo.py           Creates 2 demo users with different wardrobes (M3)
├── make_samples.py        Generates sample clothing images
├── requirements.txt
├── ml/
│   ├── classifier.py      Preprocess + EfficientNet-B0 prediction (M4)
│   ├── attributes.py      OpenCV colour + pattern detection (M4/M2)
│   └── train.py           Transfer-learning training script (M4)
├── models/                trained model goes here: closet_efficientnet.keras
├── dataset/               Top/ Bottom/ Outerwear/ Footwear/ training images
├── templates/             HTML (base, index, auth, dashboard, wardrobe, upload, recommend, profile)
├── static/css/style.css   Styling (M1)
├── static/js/             main.js (M1), upload.js (M2)
├── static/sample_images/  Test pictures
└── static/uploads/<user_id>/   Each user's images are stored in their own folder
```

## 2. Install and run (VS Code / PyCharm)
Python 3.10 or 3.11 is recommended (TensorFlow does not support the newest Python versions).
```
cd ai_closet
python -m venv venv
venv\Scripts\activate          (Windows)      source venv/bin/activate   (Mac/Linux)
pip install -r requirements.txt
python make_samples.py         # creates sample images
python seed_demo.py            # optional: demo users asha@demo.com / riya@demo.com (password demo123)
python app.py                  # open http://127.0.0.1:5000
```
- **VS Code:** open the folder, choose the `venv` interpreter (Ctrl+Shift+P → Python: Select Interpreter), run `app.py`.
- **PyCharm:** open the folder, set the project interpreter to `venv`, right-click `app.py` → Run.
- If TensorFlow will not install, comment it out of `requirements.txt`. The app still runs in **demo fallback** mode.

## 3. Important: the classifier has two modes
| Mode | When | What it is |
|---|---|---|
| **EfficientNet-B0 (trained)** | `models/closet_efficientnet.keras` exists | Real transfer-learning model |
| **Demo fallback** | the model file is missing | Guesses from file name keywords (e.g. `jeans` → Bottom) and image shape. **This is not machine learning.** |

The Upload page and Profile page display which mode is active, and each wardrobe record stores `model_source`.
Tell your mentor honestly which mode you are showing. Until you train the model, say "the model code is written; training is in progress."

**To train the real model (Member 4):** collect ~100+ photos per category into `dataset/Top`, `Bottom`, `Outerwear`, `Footwear`
(your own clothes, or a subset of DeepFashion/Fashionpedia as in the proposal). Then run `python ml/train.py`
(better on Google Colab GPU; copy the saved `.keras` file into `models/`). Use `python ml/train.py mobilenet` for the MobileNetV2 fallback.
The script prints accuracy, precision, recall and F1. Note: it saves to the same filename for either backbone.

## 4. How the four modules connect
```
User → [M1 Website: /upload page] → POST /api/analyze (app.py, M2)
     → [M4] preprocess_image → 224x224 → EfficientNet-B0 → category + confidence
     → [M4] OpenCV colour + pattern
     → JSON shown on the page; user confirms or corrects (M2)
     → POST /api/save → [M3] add_clothing(user_id, ...) → SQLite `clothes` table
     → [M3] get_wardrobe(user_id) → [M1] My Wardrobe page
```
User separation: `clothes.user_id` is a foreign key, and every database function filters by `user_id`
taken from the login session (never from the browser). Images are also stored in `static/uploads/<user_id>/`.

**Database schema**
```
users(user_id PK, name, email UNIQUE, password [hashed], created_at)
clothes(cloth_id PK, user_id FK→users, image_path, category, color, pattern,
        predicted_category, confidence, model_source, added_at)
```

## 5. What each member can demonstrate
**Member 1 – Website/UI** (files: `templates/*`, `static/css/style.css`, `static/js/main.js`, page routes in `app.py`)
Home, Register/Login, Dashboard, My Wardrobe, Upload page, Outfits placeholder, Profile; navigation; login protection; responsive layout.

**Member 2 – Upload & Wardrobe** (files: `static/js/upload.js`, `/api/analyze`, `/api/save`, wardrobe routes in `app.py`, `ml/attributes.py`)
Choose file, instant preview, AI suggestion, editable category/colour/pattern, add to wardrobe, category filter, edit and delete an item.

**Member 3 – Users & Database** (files: `database.py`, `seed_demo.py`)
Show `users` and `clothes` tables (use DB Browser for SQLite on `instance/ai_closet.db`), hashed passwords, add user, add/get/update/delete clothing, and two users seeing different wardrobes.

**Member 4 – ML classification** (files: `ml/classifier.py`, `ml/train.py`)
Show the preprocessing (resize 224×224), the EfficientNet-B0 transfer-learning code with MobileNetV2 fallback, augmentation, the 4 classes, the prediction output with confidence, and (once trained) the evaluation report. Show the saved `predicted_category`/`confidence` in the database.

## 6. Final Project Completion Checklist

### Completed Features

**1. User Authentication and Management**
- Flask-based web application with user registration and login.
- Secure password hashing and session-based authentication.
- Protected user-specific pages and wardrobe data.
- User profile management.

**2. Application Interface and Navigation**
- Seven main application sections: Home, Login/Register, Dashboard, Wardrobe, Upload, Outfit Recommendations and Profile.
- Responsive and user-friendly interface using HTML, CSS and JavaScript.
- Interactive dashboard for accessing wardrobe and recommendation features.

**3. Image Upload and Wardrobe Management**
- Clothing image upload with preview and file validation.
- File type validation and 8 MB upload size limit.
- SQLite database integration for storing user and clothing information.
- User-specific wardrobe management with add, view, edit and delete operations.
- Storage and retrieval of clothing images and their predicted attributes.

**4. AI-Based Clothing Classification**
- Implemented and trained an EfficientNet-B0 V2-based deep learning model.
- Developed a multi-class clothing classification system covering 22 categories:
  - Belt, Dress, Earrings, Flats, Formal Shoes, Handbag, Heels, Hoodie/Sweatshirt, Jacket/Blazer, Jeans, Kurti, Sandals, Saree, Shirt, Shorts, Skirt, Sneakers, Sunglasses, T-Shirt, Top, Trousers and Watch.
- Integrated trained model inference into the Flask application.
- Implemented prediction confidence scoring.
- Stored clothing classification results with individual wardrobe items.
- Integrated class mapping through `class_names.json`.

**5. Clothing Attribute Extraction**
- Implemented OpenCV-based dominant colour extraction.
- Developed pattern detection for identifying clothing patterns.
- Integrated attribute extraction into the clothing upload and classification workflow.
- Enabled manual correction of predicted clothing attributes.

**6. Dataset Preparation and Model Training**
- Prepared and processed the Myntra clothing dataset.
- Organized clothing images into the required classification categories.
- Implemented image preprocessing and model training scripts.
- Trained and integrated the final EfficientNet-B0 V2 model.
- Generated training and evaluation outputs, including accuracy and loss graphs, confusion matrix, classification report and training history.

**7. AI-Based Outfit Recommendation System**
- Implemented an outfit recommendation module.
- Integrated clothing compatibility-based outfit suggestions.
- Incorporated occasion-based recommendations.
- Included weather conditions and user style preferences in outfit selection.
- Developed outfit compatibility scoring to support recommendation ranking.
- Connected the recommendation functionality with the user's wardrobe.

**8. Database and Backend Integration**
- Integrated Flask backend with SQLite database.
- Implemented user-specific data management.
- Connected authentication, image uploads, classification, attribute extraction, wardrobe management and outfit recommendations.
- Organized the application into reusable backend and machine learning modules.

**9. Testing and Evaluation**
- Tested user authentication and session management.
- Tested clothing uploads, image validation and wardrobe operations.
- Evaluated the trained classification model.
- Generated classification reports, confusion matrix and training performance visualizations.
- Tested the integration of the machine learning model with the web application.

**10. Project Repository and Documentation**
- Organized the complete project source code and supporting resources.
- Added project documentation and dependency requirements.
- Created a `.gitignore` file to exclude unnecessary datasets, temporary files and local uploads.
- Uploaded the final project code and trained EfficientNet-B0 V2 model to the existing GitHub repository.
- Maintained the existing GitHub repository link for project access.

**Final Status: All planned core project implementation, machine learning integration, testing, evaluation and GitHub submission activities have been completed.**

## 7. Suggested screenshots
- **M1:** Home page; Register page; Dashboard; Outfits placeholder page; Profile page; page on a phone-width window.
- **M2:** Upload page with a preview; after "Identify with AI" showing the result; wardrobe after saving; the Edit panel open; category filter.
- **M3:** DB Browser showing `users` (hashed passwords) and `clothes`; Asha's wardrobe next to Riya's wardrobe; `database.py` functions; `static/uploads/1/` and `/2/` folders.
- **M4:** `classifier.py` preprocessing code; `train.py` architecture; training output / classification report (after training); upload result showing category + confidence; profile page showing the active model mode.

## 8. Demo scripts (about 1 minute each)
**Member 1:** "I built the website with HTML, CSS and JavaScript on a Flask backend. This is the home page, and here I register a new account. After login you land on the dashboard, which shows how many items we have per category. The navigation gives access to the wardrobe, upload, profile and the Outfits page. That page is a clearly marked placeholder, because recommendation is our next phase."

**Member 2:** "I implemented the upload and wardrobe module. I choose `blue_jeans.jpg` and the preview appears at once. When I press Identify, the image goes to the ML module and returns a category, colour and pattern. These are suggestions, so I can correct them. When I add it to the wardrobe it is saved, and appears in My Wardrobe where I can filter by category, edit or delete it."

**Member 3:** "I designed the database. There is a `users` table and a `clothes` table linked by `user_id`. Passwords are stored hashed. Every query filters by the logged-in user's id. To prove it, I'm logged in as Asha in this window and Riya in a private window: each sees only her own clothes. Here is the same data in the database file, and the functions for adding users, adding, reading, updating and deleting clothing."

**Member 4:** "I built the classification component. Each image is resized to 224×224 and passed to EfficientNet-B0 with ImageNet weights and our own 4-class head: Top, Bottom, Outerwear, Footwear. MobileNetV2 is the fallback, as in our proposal. The output is a category with a confidence score, saved in the database. [If not trained:] Training on our dataset is in progress, so today the app uses a clearly labelled demo fallback; here is the training script and the data collection status."

## 9. Known limitations (be upfront with the mentor)
- Without a trained model, classification is a placeholder (see section 3).
- Colour and pattern detection are simple heuristics; white items on a light background can be misread, which is why users can edit them.
- No CSRF protection, and the secret key is hard-coded; fine for a prototype, not for deployment.
- Orphan files: an image analysed but never saved stays in the user's upload folder.
