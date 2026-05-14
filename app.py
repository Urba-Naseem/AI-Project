from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image
import io

# =========================
# 1. LOAD MODEL
# =========================
model = tf.keras.models.load_model("../model/crop_disease_model.keras")

# =========================
# 2. CLASS LABELS
# =========================
class_names = [
    "Pepper__bell___Bacterial_spot",
    "Pepper__bell___healthy",
    "Potato___Early_blight",
    "Potato___healthy",
    "Potato___Late_blight",
    "Tomato___Target_Spot",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___healthy",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites_Two_spotted_spider_mite"
]

# =========================
# 3. FULL RULE BASE (15 CLASSES)
# =========================
rules = {

    # Tomato
    "Tomato___Late_blight": {
        "severity": "High",
        "cause": "Fungal infection (Phytophthora infestans)",
        "treatment": "Apply copper fungicide, remove infected leaves",
        "prevention": "Avoid wet leaves, improve airflow",
        "symptoms": ["dark spots", "white mold", "water soaked"]
    },
    "Tomato___Early_blight": {
        "severity": "Medium",
        "cause": "Alternaria fungus",
        "treatment": "Use fungicide, prune leaves",
        "prevention": "Crop rotation",
        "symptoms": ["brown spots", "rings", "yellowing"]
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "severity": "High",
        "cause": "Virus (whiteflies)",
        "treatment": "Remove plant",
        "prevention": "Control whiteflies",
        "symptoms": ["yellow leaves", "curling", "stunted growth"]
    },
    "Tomato___Tomato_mosaic_virus": {
        "severity": "Medium",
        "cause": "Viral infection",
        "treatment": "Remove infected plants",
        "prevention": "Use clean tools",
        "symptoms": ["mosaic pattern", "distortion"]
    },
    "Tomato___Bacterial_spot": {
        "severity": "Medium",
        "cause": "Bacteria",
        "treatment": "Copper spray",
        "prevention": "Avoid moisture",
        "symptoms": ["black spots", "yellow halo"]
    },
    "Tomato___Target_Spot": {
        "severity": "Medium",
        "cause": "Fungus",
        "treatment": "Apply fungicide",
        "prevention": "Reduce humidity",
        "symptoms": ["target rings"]
    },
    "Tomato___Leaf_Mold": {
        "severity": "Medium",
        "cause": "Fungal infection",
        "treatment": "Remove infected leaves",
        "prevention": "Ventilation",
        "symptoms": ["yellow patches", "green mold"]
    },
    "Tomato___Septoria_leaf_spot": {
        "severity": "Medium",
        "cause": "Fungus",
        "treatment": "Fungicide",
        "prevention": "Avoid overhead watering",
        "symptoms": ["small gray spots"]
    },
    "Tomato___Spider_mites_Two_spotted_spider_mite": {
        "severity": "Medium",
        "cause": "Pest infestation",
        "treatment": "Neem oil",
        "prevention": "Check leaves regularly",
        "symptoms": ["yellow dots", "webbing"]
    },
    "Tomato___healthy": {
        "severity": "None",
        "cause": "Healthy plant",
        "treatment": "No treatment needed",
        "prevention": "Maintain care",
        "symptoms": []
    },

    # Potato
    "Potato___Early_blight": {
        "severity": "Medium",
        "cause": "Alternaria fungus",
        "treatment": "Use fungicide",
        "prevention": "Crop rotation",
        "symptoms": ["brown spots"]
    },
    "Potato___Late_blight": {
        "severity": "High",
        "cause": "Fungal infection",
        "treatment": "Systemic fungicide",
        "prevention": "Avoid moisture",
        "symptoms": ["dark lesions"]
    },
    "Potato___healthy": {
        "severity": "None",
        "cause": "Healthy plant",
        "treatment": "No treatment needed",
        "prevention": "Good care",
        "symptoms": []
    },

    # Pepper
    "Pepper__bell___Bacterial_spot": {
        "severity": "Medium",
        "cause": "Bacteria",
        "treatment": "Copper spray",
        "prevention": "Avoid wet leaves",
        "symptoms": ["water spots"]
    },
    "Pepper__bell___healthy": {
        "severity": "None",
        "cause": "Healthy plant",
        "treatment": "No treatment needed",
        "prevention": "Maintain nutrients",
        "symptoms": []
    }
}

# =========================
# 4. FLASK APP
# =========================
app = Flask(__name__)
CORS(app)

IMG_SIZE = 128

# =========================
# 5. PREPROCESS IMAGE
# =========================
def preprocess_image(image):
    image = image.resize((IMG_SIZE, IMG_SIZE))
    image = np.array(image)

    if image.shape[-1] == 4:
        image = image[:, :, :3]

    image = image / 255.0
    image = np.expand_dims(image, axis=0)

    return image

# =========================
# 6. PREDICT ROUTE
# =========================
@app.route("/")
def home():
    return "AgroMedic API Running"

@app.route("/predict", methods=["POST"])
def predict():
    try:
        file = request.files.get("image")
        if not file:
            return jsonify({"error": "No image received"}), 400

        symptoms_text = request.form.get("symptoms", "").lower()

        # SAFE IMAGE READ
        image = Image.open(file.stream).convert("RGB")

        processed = preprocess_image(image)

        # CNN prediction
        prediction = model.predict(processed)
        class_index = int(np.argmax(prediction))
        confidence = float(np.max(prediction))
        disease = class_names[class_index]

        # Rule lookup
        info = rules.get(disease, {})

        severity = info.get("severity", "Unknown")

        # Hybrid reasoning
        if symptoms_text:
            if "severe" in symptoms_text or "spreading" in symptoms_text:
                severity = "High"
            elif "mild" in symptoms_text:
                severity = "Low"
            elif "yellow" in symptoms_text and "wilting" in symptoms_text:
                severity = "High"

        return jsonify({
            "disease": disease,
            "confidence": confidence,
            "severity": severity,
            "cause": info.get("cause", "N/A"),
            "treatment": info.get("treatment", "N/A"),
            "prevention": info.get("prevention", "N/A")
        })

    except Exception as e:
        return jsonify({"error": str(e)})

# =========================
# 7. RUN SERVER
# =========================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True, use_reloader=False)