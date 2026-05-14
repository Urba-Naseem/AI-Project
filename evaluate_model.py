import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# =========================
# 1. LOAD MODEL
# =========================
model = tf.keras.models.load_model("model/crop_disease_model.keras")

# =========================
# 2. LOAD VALIDATION DATA
# =========================
IMG_SIZE = 128
BATCH_SIZE = 32

val_gen = ImageDataGenerator(rescale=1./255)

val_data = val_gen.flow_from_directory(
    "dataset/validation",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False   # VERY IMPORTANT
)

# =========================
# 3. PREDICTIONS
# =========================
predictions = model.predict(val_data)

y_pred = np.argmax(predictions, axis=1)
y_true = val_data.classes

class_names = list(val_data.class_indices.keys())

# OPTIONAL: CLEAN CLASS NAMES (recommended for report)
class_names = [name.split("___")[-1].replace("_", " ") for name in class_names]

# =========================
# 4. METRICS
# =========================
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, average='weighted')
recall = recall_score(y_true, y_pred, average='weighted')
f1 = f1_score(y_true, y_pred, average='weighted')

print("\n===== OVERALL METRICS =====")
print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

# =========================
# 5. CLASSIFICATION REPORT
# =========================
print("\n===== CLASSIFICATION REPORT =====\n")

report = classification_report(
    y_true,
    y_pred,
    target_names=class_names
)

print(report)

# =========================
# 6. CONFUSION MATRIX (FIXED)
# =========================
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(16, 12))

sns.heatmap(
    cm,
    annot=False,   # cleaner for many classes
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("Confusion Matrix", fontsize=16)
plt.xlabel("Predicted Labels", fontsize=12)
plt.ylabel("True Labels", fontsize=12)

plt.xticks(rotation=45, ha="right", fontsize=8)
plt.yticks(rotation=0, fontsize=8)

plt.tight_layout()
plt.show()

# =========================
# 7. SAVE CLEAN PDF REPORT
# =========================
from matplotlib.backends.backend_pdf import PdfPages

with PdfPages("model_evaluation_report.pdf") as pdf:

    # -------- PAGE 1: TITLE + METRICS --------
    plt.figure(figsize=(11.7, 8.3))  # A4 landscape
    plt.axis('off')

    plt.text(0.5, 0.9, "MODEL EVALUATION REPORT",
             ha='center', fontsize=20, weight='bold')

    metrics_text = f"""
Accuracy  : {accuracy:.4f}
Precision : {precision:.4f}
Recall    : {recall:.4f}
F1 Score  : {f1:.4f}
"""

    plt.text(0.1, 0.6, metrics_text, fontsize=14)

    pdf.savefig()
    plt.close()

    # -------- PAGE 2: CLASSIFICATION REPORT --------
    plt.figure(figsize=(11.7, 8.3))
    plt.axis('off')

    plt.text(0.5, 0.95, "Classification Report",
             ha='center', fontsize=18, weight='bold')

    # Wrap long text safely
    y_pos = 0.9
    for line in report.split('\n'):
        plt.text(0.05, y_pos, line,
                 fontsize=8, family='monospace')
        y_pos -= 0.025

    pdf.savefig()
    plt.close()

    # -------- PAGE 3: CONFUSION MATRIX --------
    plt.figure(figsize=(11.7, 8.3))

    sns.heatmap(
        cm,
        annot=False,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.title("Confusion Matrix", fontsize=16)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()

    pdf.savefig()
    plt.close()

print("✅ PDF saved as model_evaluation_report.pdf")