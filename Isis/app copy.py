import os
import uuid
import numpy as np
from PIL import Image, ImageOps

from flask import Flask, render_template, request, jsonify, url_for
from werkzeug.utils import secure_filename

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions

MODEL_PATH = "model_da_nang.h5"   
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

KEEP_LAST_UPLOADS = 3

MIN_CONF = 0.35


app = Flask(__name__, static_folder=os.path.join(BASE_DIR, "static"))
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5MB
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def cleanup_uploads(folder: str, keep_last: int = 3):
    if not os.path.isdir(folder):
        return

    files = []
    for name in os.listdir(folder):
        if not name.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
            continue
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            files.append(path)

    files.sort(key=lambda p: (os.path.getmtime(p), os.path.basename(p)), reverse=True)

    for old_path in files[keep_last:]:
        try:
            os.remove(old_path)
        except Exception:
            pass

cleanup_uploads(UPLOAD_FOLDER, keep_last=KEEP_LAST_UPLOADS)


model = MobileNetV2(weights="imagenet")


IMG_H, IMG_W = 224, 224

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess_image_imagenet(image_path: str) -> np.ndarray:
    img = Image.open(image_path).convert("RGB")
    img = ImageOps.exif_transpose(img)
    img = img.resize((IMG_W, IMG_H))

    x = np.array(img, dtype=np.float32)
    x = np.expand_dims(x, axis=0)

    x = preprocess_input(x)
    return x


CAT_LABELS = {"tabby", "tiger_cat", "persian_cat", "siamese_cat", "egyptian_cat"}

DOG_KEYWORDS = {
    "dog", "retriever", "terrier", "shepherd", "bulldog", "poodle", "husky",
    "labrador", "beagle", "rottweiler", "doberman", "chihuahua", "pug",
    "malamute", "collie", "spaniel", "dachshund", "boxer"
}

def map_imagenet_to_cat_dog_other(top_preds):
    """
    top_preds: list of tuples (class_id, label, prob) từ decode_predictions
    trả về: (label_3class, conf, raw_label)
    """
    best_id, best_label, best_prob = top_preds[0]
    best_label_l = best_label.lower()

    if float(best_prob) < MIN_CONF:
        return "other", float(best_prob), best_label

    best_cat = None  # (raw_label, prob)
    best_dog = None

    for _, lab, p in top_preds:
        lab_l = lab.lower()

        # cat
        if lab_l in CAT_LABELS:
            if best_cat is None or p > best_cat[1]:
                best_cat = (lab, float(p))

        
        if ("dog" in lab_l) or any(k in lab_l for k in DOG_KEYWORDS):
            if best_dog is None or p > best_dog[1]:
                best_dog = (lab, float(p))

    
    if best_cat and best_dog:
        if best_cat[1] >= best_dog[1]:
            return "cat", best_cat[1], best_cat[0]
        return "dog", best_dog[1], best_dog[0]

    if best_cat:
        return "cat", best_cat[1], best_cat[0]

    if best_dog:
        return "dog", best_dog[1], best_dog[0]

    
    return "other", float(best_prob), best_label


def predict_cat_dog_other(image_path: str, topk: int = 5):
    x = preprocess_image_imagenet(image_path)
    probs = model.predict(x, verbose=0)

    
    top = decode_predictions(probs, top=topk)[0]  
    label3, conf, raw_label = map_imagenet_to_cat_dog_other(top)

    return label3, conf, raw_label, top  


@app.route("/", methods=["GET"])
def home():
    return render_template("index_cat.html", result=None)


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return render_template("index_cat.html", result={"error": "Thiếu file ảnh."})

    file = request.files["image"]
    if file.filename == "":
        return render_template("index_cat.html", result={"error": "Bạn chưa chọn ảnh."})

    if not allowed_file(file.filename):
        return render_template("index_cat.html", result={"error": "Chỉ hỗ trợ png / jpg / jpeg / webp."})

    
    ext = secure_filename(file.filename).rsplit(".", 1)[1].lower()
    unique_name = f"{uuid.uuid4().hex}.{ext}"
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
    file.save(save_path)

    cleanup_uploads(app.config["UPLOAD_FOLDER"], keep_last=KEEP_LAST_UPLOADS)

    image_url = url_for("static", filename=f"uploads/{unique_name}")

    try:
        label, conf, raw_label, top = predict_cat_dog_other(save_path, topk=5)

        result = {
            "label": label,  # cat/dog/other
            "confidence": round(conf * 100, 2),
            "image_url": image_url,
            "raw_label": raw_label,
            "top1": f"{top[0][1]} ({top[0][2]*100:.2f}%)"
        }
    except Exception as e:
        result = {"error": f"Lỗi dự đoán: {str(e)}"}

    return render_template("index_cat.html", result=result)


@app.route("/predict_api", methods=["POST"])
def predict_api():
    if "image" not in request.files:
        return jsonify({"error": "Missing image file"}), 400

    file = request.files["image"]
    if file.filename == "" or not allowed_file(file.filename):
        return jsonify({"error": "Invalid image file"}), 400

    ext = secure_filename(file.filename).rsplit(".", 1)[1].lower()
    unique_name = f"{uuid.uuid4().hex}.{ext}"
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
    file.save(save_path)

    cleanup_uploads(app.config["UPLOAD_FOLDER"], keep_last=KEEP_LAST_UPLOADS)

    image_url = url_for("static", filename=f"uploads/{unique_name}")

    try:
        label, conf, raw_label, top = predict_cat_dog_other(save_path, topk=5)

        return jsonify({
            "label": label,  # cat/dog/other
            "confidence": float(conf),
            "image_url": image_url,
            "raw_label": raw_label,
            "top1": {"label": top[0][1], "prob": float(top[0][2])}
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500



if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
