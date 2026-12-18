import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc
)

# Load datasets
all_data = pd.read_csv(
    "dataset/weatherAUS_outlier_removed.csv"
)

selected_data = pd.read_csv(
    "dataset/weatherAUS_selected.csv"
)

datasets = {
    "all_features": all_data,
    "selected_features": selected_data
}

for name, data in datasets.items():

    print("\nANN EVALUATION:", name)
    print("------------------------")

    X = data.drop("RainTomorrow", axis=1)
    y = data["RainTomorrow"]

    # Same train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Load trained ANN model
    model = joblib.load(
        f"models/{name}_ANN.pkl"
    )

    # Predictions
    y_pred = model.predict(X_test)

    y_probability = model.predict_proba(X_test)[:, 1]

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["No Rain", "Rain"],
            zero_division=0
        )
    )

    # Save Confusion Matrix
    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Rain", "Rain"],
        yticklabels=["No Rain", "Rain"]
    )

    plt.title(f"ANN Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.tight_layout()

    plt.savefig(
        f"results/{name}_ANN_confusion_matrix.png"
    )

    plt.close()

    # ROC Curve
    fpr, tpr, thresholds = roc_curve(
        y_test,
        y_probability
    )

    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(7, 5))

    plt.plot(
        fpr,
        tpr,
        label=f"ANN (AUC = {roc_auc:.4f})"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--"
    )

    plt.title(f"ANN ROC Curve - {name}")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        f"results/{name}_ANN_roc_curve.png"
    )

    plt.close()

    print("\nANN Evaluation Images Saved!")

print("\nANN EVALUATION COMPLETED!")