import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler


# -----------------------------
# Load cleaned data
# -----------------------------
def load_clean_data() -> pd.DataFrame:
    project_root = Path(__file__).resolve().parents[1]
    data_path = project_root / "data" / "processed" / "student_dropout_clean.csv"
    return pd.read_csv(data_path)


# -----------------------------
# Split features and target
# -----------------------------
def split_features_target(
    df: pd.DataFrame,
    target_col: str,
    drop_cols: list | None = None
):
    """
    Split dataframe into features (X) and target (y)

    drop_cols: columns to remove from X (e.g. original string target)
    """
    if drop_cols is None:
        drop_cols = []

    X = df.drop(columns=[target_col] + drop_cols)
    y = df[target_col]

    return X, y


# -----------------------------
# Encode categorical features
# -----------------------------
def encode_categorical_features(X: pd.DataFrame) -> pd.DataFrame:
    """
    One-hot encode categorical features
    """
    X_encoded = pd.get_dummies(X, drop_first=True)
    return X_encoded


# -----------------------------
# Scale features
# -----------------------------
def scale_features(X: pd.DataFrame):
    """
    Scale features using StandardScaler
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


# -----------------------------
# Feature engineering pipeline
# -----------------------------
def build_features(
    target_col: str,
    original_target_col: str | None = None
):
    """
    Full feature engineering pipeline
    """
    df = load_clean_data()

    drop_cols = []
    if original_target_col:
        drop_cols.append(original_target_col)

    X, y = split_features_target(
        df,
        target_col=target_col,
        drop_cols=drop_cols
    )

    X = encode_categorical_features(X)
    X_scaled, scaler = scale_features(X)

    return X_scaled, y, scaler


# -----------------------------
# Test pipeline
# -----------------------------
def main():
    # 🔴 change column names if needed
    TARGET_COLUMN = "dropout_binary"
    ORIGINAL_TARGET_COLUMN = "target"   # string target column

    X, y, scaler = build_features(
        target_col=TARGET_COLUMN,
        original_target_col=ORIGINAL_TARGET_COLUMN
    )

    print("✅ Feature matrix shape:", X.shape)
    print("✅ Target shape:", y.shape)
    print("✅ Target distribution:\n", y.value_counts())


if __name__ == "__main__":
    main()
