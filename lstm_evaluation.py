import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    roc_curve
)

# Load test dataset
data = np.load("dataset/lstm_train_test.npz")

X_test = data["X_test"]
y_test = data["y_test"]

# Load trained LSTM model
model = load_model("models/lstm_rainfall_model.keras")

# Predictions
y_probability = model.predict(X_test).ravel()

y_pred = (y_probability >= 0.5).astype(int)

# Evaluation metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_probability)

print("\nLSTM FINAL EVALUATION")
print("-----------------------------")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"ROC AUC   : {roc_auc:.4f}")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["No Rain", "Rain"],
    zero_division=0
))

# Save confusion matrix
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Rain", "Rain"]
)

disp.plot(cmap="Blues")

plt.title("LSTM Confusion Matrix")
plt.savefig(
    "results/lstm_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ROC Curve
fpr, tpr, thresholds = roc_curve(
    y_test,
    y_probability
)

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"LSTM (AUC = {roc_auc:.4f})"
)

plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("LSTM ROC Curve")
plt.legend()

plt.savefig(
    "results/lstm_roc_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# Save metrics
results = pd.DataFrame([{
    "Model": "LSTM",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1,
    "ROC AUC": roc_auc
}])

results.to_csv(
    "results/lstm_evaluation.csv",
    index=False
)

print("\nLSTM EVALUATION COMPLETED!")
print("Results saved successfully!")