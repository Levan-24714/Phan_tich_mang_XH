from flask import Flask, jsonify, request, render_template
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("iris_model.pkl")

Label_map = {
    0: "setosa",
    1: "versicolor",
    2: "virginica"
}

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict_iris", methods=["POST"])
def predict():
    data = request.get_json()

    if "features" not in data:
        return jsonify({"error": "Missing features"}), 400

    features = np.array(data["features"]).reshape(1, -1)
    if features.shape[1] != 4:
        return jsonify({"error": "Iris requires 4 features"}), 400

    prediction = model.predict(features)[0]

    return jsonify({
        "class_id": int(prediction),
        "class_name": Label_map[int(prediction)]
    })

if __name__ == "__main__":
    app.run(debug=True)
