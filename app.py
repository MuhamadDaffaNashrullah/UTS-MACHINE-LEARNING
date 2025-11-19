from flask import Flask, render_template, request
import pickle
import numpy as np
import os

# LOAD MODEL & SCALER

model = pickle.load(open("model_credit_risk.pkl", "rb"))
scaler = pickle.load(open("scaler_credit_risk.pkl", "rb"))
FEATURE_NAMES = list(scaler.feature_names_in_)

app = Flask(__name__)


@app.after_request
def add_cache_headers(response):
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response

# HALAMAN UTAMA

@app.route("/")
def home():
    return render_template("index.html", form_data={})

# PROSES PREDIKSI

@app.route("/predict", methods=["POST"])
def predict():
    form_data = request.form.to_dict(flat=True)

    try:
        features = []
        for name in FEATURE_NAMES:
            value = form_data.get(name, "").strip()
            if value == "":
                raise ValueError(f"Field '{name}' belum diisi.")
            features.append(float(value))

        final_input = np.array([features])
        final_input = scaler.transform(final_input)
        result = int(model.predict(final_input)[0])

        if result == 1:
            prediction_text = "Hasil Prediksi: Risiko Kredit TINGGI"
        else:
            prediction_text = "Hasil Prediksi: Risiko Kredit RENDAH"

        return render_template(
            "index.html",
            prediction_text=prediction_text,
            form_data=form_data
        )

    except ValueError as exc:
        error_message = f"Input tidak valid: {exc}"
    except Exception as exc:
        error_message = f"Terjadi kesalahan: {exc}"

    return render_template(
        "index.html",
        error_message=error_message,
        form_data=form_data
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
