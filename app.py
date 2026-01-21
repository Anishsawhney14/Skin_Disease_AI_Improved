from flask import Flask, request, jsonify, render_template, redirect, url_for, session, flash
from keras.models import load_model
from keras.preprocessing.image import img_to_array, load_img
import numpy as np
import os

app = Flask(__name__, static_folder="static", template_folder="templates")
app.secret_key = "your_secret_key"  # change in production

# Load your trained model once at startup
MODEL_PATH = "skin_major_model.keras"
model = load_model(MODEL_PATH)

# --- helpers ---
def preprocess_image(image_path, target_size=(224, 224)):

    image = load_img(image_path, target_size=target_size)
    image = img_to_array(image)
    image = np.expand_dims(image, axis=0)
    image = image / 255.0
    return image

# class index -> label
LABELS = {
    0: "Acne",
    1: "Actinic_Keratosis",
    2: "Benign_tumors",
    3: "Eczema",
    4: "Lupus",
    5: "SkinCancer",
    6: "Vasculitis",
    7: "Warts"
}


PRECAUTIONS = {
    "Acne": (
        "Wash your face twice daily with a mild cleanser, avoid oily cosmetics, "
        "do not squeeze pimples, and consult a dermatologist if acne persists."
    ),

    "Actinic_Keratosis": (
        "Avoid prolonged sun exposure, use broad-spectrum sunscreen (SPF 30+), "
        "wear protective clothing, and attend regular skin check-ups."
    ),

    "Benign_tumors": (
        "Monitor the skin lesion for changes in size or color, avoid irritation, "
        "and consult a dermatologist if there is pain, bleeding, or rapid growth."
    ),

    "Eczema": (
        "Keep skin moisturized, avoid harsh soaps and allergens, "
        "use prescribed topical creams, and reduce stress triggers."
    ),

    "Lupus": (
        "Avoid direct sunlight, use sunscreen regularly, manage stress, "
        "follow prescribed medications, and attend regular medical check-ups."
    ),

    "SkinCancer": (
        "Avoid excessive sun exposure, use sunscreen daily, perform regular self-examinations, "
        "and consult a dermatologist immediately if suspicious changes are noticed."
    ),

    "Vasculitis": (
        "Follow prescribed medications, avoid known triggers, rest adequately, "
        "and seek medical advice if symptoms worsen."
    ),

    "Warts": (
        "Avoid touching or scratching warts, keep the area clean and dry, "
        "do not share personal items, and use medical treatment if required."
    )
}


CAUSES_RECS = {
    "Acne": {
        "cause": (
            "Blockage of hair follicles due to excess oil, bacteria, "
            "and accumulation of dead skin cells."
        ),
        "recommendations": (
            "Use dermatologist-recommended topical treatments such as "
            "benzoyl peroxide or retinoids; maintain proper skin hygiene."
        )
    },

    "Actinic_Keratosis": {
        "cause": (
            "Long-term exposure to ultraviolet (UV) radiation from sunlight."
        ),
        "recommendations": (
            "Apply sunscreen regularly, limit sun exposure, "
            "and seek medical treatment such as cryotherapy if required."
        )
    },

    "Benign_tumors": {
        "cause": (
            "Abnormal but non-cancerous cell growth often influenced "
            "by genetic or environmental factors."
        ),
        "recommendations": (
            "Regular monitoring and consultation with a dermatologist "
            "if there are changes in size, color, or shape."
        )
    },

    "Eczema": {
        "cause": (
            "Genetic factors, immune system response, and exposure to "
            "irritants or allergens."
        ),
        "recommendations": (
            "Use moisturizers, avoid known triggers, "
            "and apply prescribed topical medications."
        )
    },

    "Lupus": {
        "cause": (
            "Autoimmune disorder in which the immune system "
            "attacks healthy skin and tissues."
        ),
        "recommendations": (
            "Avoid sunlight exposure, follow prescribed medications, "
            "and attend regular medical follow-ups."
        )
    },

    "SkinCancer": {
        "cause": (
            "Uncontrolled growth of abnormal skin cells, mainly caused "
            "by prolonged UV radiation exposure."
        ),
        "recommendations": (
            "Early diagnosis through skin examination, avoidance of UV exposure, "
            "and medical treatments such as surgery or therapy as advised."
        )
    },

    "Vasculitis": {
        "cause": (
            "Inflammation of blood vessels due to immune system disorders, "
            "infections, or certain medications."
        ),
        "recommendations": (
            "Medical supervision, use of prescribed anti-inflammatory drugs, "
            "and regular monitoring of symptoms."
        )
    },

    "Warts": {
        "cause": (
            "Viral infection caused by the human papillomavirus (HPV)."
        ),
        "recommendations": (
            "Avoid direct contact with warts, maintain hygiene, "
            "and use medical removal techniques if necessary."
        )
    }
}


# --- routes ---
@app.route("/")
def index():
    if "username" not in session:
        return redirect(url_for("login"))
    return render_template("index.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "")
        password = request.form.get("password", "")
        if username == "admin" and password == "admin":
            session["username"] = username
            return redirect(url_for("index"))
        flash("Invalid credentials. Try admin / admin.", "error")
        return redirect(url_for("login"))
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.pop("username", None)
    return redirect(url_for("login"))

@app.route("/predict", methods=["POST"])
def predict():
    if "username" not in session:
        return redirect(url_for("login"))

    if "file" not in request.files:
        flash("No file provided.", "error")
        return redirect(url_for("index"))

    file = request.files["file"]
    if file.filename == "":
        flash("No file selected.", "error")
        return redirect(url_for("index"))

    upload_path = os.path.join("static", "uploads")
    os.makedirs(upload_path, exist_ok=True)
    saved_path = os.path.join(upload_path, "temp.jpg")
    file.save(saved_path)

    
    image = preprocess_image(saved_path, target_size=(224, 224))

    preds = model.predict(image)
    predicted_idx = int(np.argmax(preds, axis=1)[0])
    predicted_label = LABELS.get(predicted_idx, "Unknown")

    precaution = PRECAUTIONS.get(predicted_label, "No specific precautions available.")
    cause = CAUSES_RECS.get(predicted_label, {}).get("cause", "Unknown cause.")
    recommendations = CAUSES_RECS.get(predicted_label, {}).get("recommendations", "No specific recommendations available.")




    # ---- PRINT ALL PERCENTAGES IN CMD ----
    print("\n===== Prediction Results =====")
    probabilities = preds[0] * 100  # convert to %
    sorted_results = sorted(
        [(LABELS[i], prob) for i, prob in enumerate(probabilities)],
        key=lambda x: x[1],
        reverse=True
    )
    for disease, prob in sorted_results:
        print(f"{disease}: {prob:.2f}%")

    print("Predicted class:", predicted_label)
    print("Confidence (Highest Probability):", np.max(probabilities), "%")
    print("================================\n")

    # render a nice result page
    return render_template(
        "result.html",
        image_url=url_for("static", filename="uploads/temp.jpg"),
        label=predicted_label,
        precaution=precaution,
        cause=cause,
        recommendations=recommendations,
        score=float(np.max(preds))
    )

if __name__ == "__main__":
    app.run(debug=True)

