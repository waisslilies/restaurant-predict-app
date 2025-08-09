from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# Load preprocessor & model
preprocessor = joblib.load("preprocessor.pkl")
model = joblib.load("model.pkl")

@app.route("/", methods=["GET"])
def home():
    return "API Prediksi Profitabilitas Menu Restoran - Random Forest"

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Ambil data JSON dari request
        data = request.get_json()

        # Buat dataframe dari input
        df = pd.DataFrame([data])

        # Preprocessing data
        X_processed = preprocessor.transform(df)

        # Prediksi
        pred = model.predict(X_processed)[0]

        # Return hasil
        return jsonify({
            "input_data": data,
            "prediction": pred
        })
    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True)