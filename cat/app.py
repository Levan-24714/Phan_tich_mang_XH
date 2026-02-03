from flask import Flask, request, jsonify, render_template, url_for
from werkzeug.utils import secure_filename

import os
import uuid
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps


MODEL_PATH = "Cat_Dog_classifier.h5"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
UPLOAD_FOLDER = os.path.join(STATIC_DIR, "uploads")

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
KEEP_LAST_UPLOADS = 3

CLASS_0_LABEL = "cat"
CLASS_1_LABEL = "dog"
INDEX_TO_LABEL = {0: CLASS_0_LABEL, 1: CLASS_1_LABEL}


app = Flask(__name__, static_folder=STATIC_DIR)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5MB
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


model = tf.keras.models.load_model(MODEL_PATH)
_, H, W, C = model.input_shape



def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def cleanup_uploads(keep_last: int = KEEP_LAST_UPLOADS):
    """
    Giữ tối đa keep_last ảnh mới nhất trong UPLOAD_FOLDER.
    (Không xoá file mới vừa lưu vì dùng sort mtime + tên)
    """
    try:
        files = []
        for name in os.listdir(UPLOAD_FOLDER):
            if not name.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                continue
            path = os.path.join(UPLOAD_FOLDER, name)
            if os.path.isfile(path):
                files.append(path)

        files.sort(
            key=lambda p: (os.path.getmtime(p), os.path.basename(p)),
            reverse=True
        )

        for old_path in files[keep_last:]:
            try:
                os.remove(old_path)
            except:
                pass
    except:
        pass


def preprocess_image(image_path: str) -> np.ndarray:
    img = Image.open(image_path).convert("RGB")
    img = ImageOps.exif_transpose(img)  
    img = img.resize((W, H))

    x = np.array(img, dtype=np.float32) / 255.0
    x = np.expand_dims(x, axis=0)
    return x


def predict_cat_dog(image_path: str):
    x = preprocess_image(image_path)
    y = model.predict(x, verbose=0)[0]

    
    if np.size(y) == 1:
        prob_class1 = float(y[0])  
        if prob_class1 >= 0.5:
            return CLASS_1_LABEL, prob_class1, prob_class1
        return CLASS_0_LABEL, 1 - prob_class1, prob_class1

 
    probs = np.array(y, dtype=float)
    idx = int(np.argmax(probs))
    conf = float(probs[idx])
    raw = float(probs[1]) if probs.size >= 2 else conf
    label = INDEX_TO_LABEL.get(idx, f"class_{idx}")
    return label, conf, raw



cleanup_uploads()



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
        return render_template("index_cat.html", result={"error": "Chỉ hỗ trợ png/jpg/jpeg/webp."})

    
    ext = secure_filename(file.filename).rsplit(".", 1)[1].lower()
    filename = f"{uuid.uuid4().hex}.{ext}"
    save_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(save_path)

   
    cleanup_uploads()


    image_url = url_for("static", filename=f"uploads/{filename}")

    try:
        label, conf, raw = predict_cat_dog(save_path)
        result = {
            "label": label,
            "confidence": round(conf * 100, 2),
            "raw_score": round(raw, 6),   
            "image_url": image_url
        }
    except Exception as e:
        result = {"error": f"Lỗi dự đoán: {str(e)}"}

    return render_template("index_cat.html", result=result)


@app.route("/predict_api", methods=["POST"])
def predict_api():
    if "image" not in request.files:
        return jsonify({"error": "Missing image"}), 400

    file = request.files["image"]
    if file.filename == "" or not allowed_file(file.filename):
        return jsonify({"error": "Invalid image"}), 400

    ext = secure_filename(file.filename).rsplit(".", 1)[1].lower()
    filename = f"{uuid.uuid4().hex}.{ext}"
    save_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(save_path)

    cleanup_uploads()
    image_url = url_for("static", filename=f"uploads/{filename}")

    try:
        label, conf, raw = predict_cat_dog(save_path)
        return jsonify({
            "label": label,
            "confidence": float(conf),
            "raw_score": float(raw),
            "image_url": image_url
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
