from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# 1. Load the trained Random‑Forest model (.pkl must be in the same folder)
# ─────────────────────────────────────────────────────────────────────────────
model = joblib.load("fake_model.pkl")

# ─────────────────────────────────────────────────────────────────────────────
# 2. Routes
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/")
def home():
    """Render the smart‑system landing page with the donor form."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    Receive donor features from the form, make a prediction, and
    send the result + trust score to result.html.
    """
    # ------- 2.1 Collect & cast inputs -------
    age            = int(request.form["age"])
    donation_count = int(request.form["donation_count"])
    has_referrer   = int(request.form["has_referrer"])
    feedback_score = int(request.form["feedback_score"])

    # ------- 2.2 Predict -------
    features = np.array([[age, donation_count, has_referrer, feedback_score]])
    pred_label      = model.predict(features)[0]          # 0 = genuine, 1 = fake
    prob_fake       = model.predict_proba(features)[0][1] # probability the donor is fake
    trust_score_pct = round((1 - prob_fake) * 100, 2)     # 0–100 % genuine confidence

    # ------- 2.3 Prepare values for template -------
    status_text = "❌ Fake Donor Detected" if pred_label == 1 else "✅ Genuine Donor"

    return render_template(
        "result.html",
        prediction=status_text,
        trust_score=trust_score_pct           # will show only if {{ trust_score }} exists
    )


# ─────────────────────────────────────────────────────────────────────────────
# 3. Flask entry‑point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Set debug=False in production!
    app.run(debug=True)
