import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve
)

from features import build_features


# -----------------------------
# Train logistic regression
# -----------------------------
def train_logistic_regression(X, y):
    model = LogisticRegression(
        max_iter=1000,
        solver="lbfgs"
    )
    model.fit(X, y)
    return model


# -----------------------------
# Evaluate model
# -----------------------------
def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\n📊 Confusion Matrix")
    print(confusion_matrix(y_test, y_pred))

    print("\n📊 Classification Report")
    print(classification_report(y_test, y_pred))

    roc_auc = roc_auc_score(y_test, y_prob)
    print("📈 ROC-AUC Score:", roc_auc)

    return roc_auc


# -----------------------------
# Main training pipeline
# -----------------------------
def main():
    TARGET_COLUMN = "dropout_binary"
    ORIGINAL_TARGET_COLUMN = "target"

    X, y, scaler = build_features(
        target_col=TARGET_COLUMN,
        original_target_col=ORIGINAL_TARGET_COLUMN
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = train_logistic_regression(X_train, y_train)

    print("\n✅ Logistic Regression Model Trained")
    evaluate_model(model, X_test, y_test)


if __name__ == "__main__":
    main()
