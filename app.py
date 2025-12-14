from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("model.pkl")

@app.route("/")
def home():
    return "Kidney Disease Prediction API"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    features = np.array(list(data.values())).reshape(1, -1)

    prediction = model.predict(features)[0]

    result = "Chronic Kidney Disease" if prediction == 0 else "No Kidney Disease"

    return jsonify({
        "prediction": result
    })

if __name__ == "__main__":
    app.run(debug=True)
