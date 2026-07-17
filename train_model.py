from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split


# ==========================
# Project Paths
# ==========================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "train.csv"

MODEL_DIR = BASE_DIR / "model"

MODEL_PATH = MODEL_DIR / "house_price_model.pkl"


# ==========================
# Load Dataset
# ==========================

def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"\nDataset not found:\n{DATA_PATH}"
        )

    # Since your copied file is TAB separated
    data = pd.read_csv(DATA_PATH, sep="\t")

    print("\nDataset Loaded Successfully.")

    print("\nColumns Found:\n")
    print(data.columns.tolist())

    required_columns = [
        "GrLivArea",
        "BedroomAbvGr",
        "FullBath",
        "SalePrice",
    ]

    for column in required_columns:
        if column not in data.columns:
            raise ValueError(
                f"Required column '{column}' not found."
            )

    return data


# ==========================
# Train Model
# ==========================

def train_model():

    data = load_dataset()

    print("\nFirst Five Rows\n")
    print(data.head())

    print("\nDataset Shape")
    print(data.shape)

    print("\nMissing Values")
    print(
        data[
            [
                "GrLivArea",
                "BedroomAbvGr",
                "FullBath",
                "SalePrice",
            ]
        ].isnull().sum()
    )

    # Keep only required columns

    data = data[
        [
            "GrLivArea",
            "BedroomAbvGr",
            "FullBath",
            "SalePrice",
        ]
    ]

    data = data.dropna()

    # Features

    X = data[
        [
            "GrLivArea",
            "BedroomAbvGr",
            "FullBath",
        ]
    ]

    # Target

    y = data["SalePrice"]

    # Split Dataset

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    print("\nTraining Records:", len(X_train))
    print("Testing Records :", len(X_test))

    # Create Model

    model = LinearRegression()

    # Train

    model.fit(X_train, y_train)

    # Predict

    predictions = model.predict(X_test)

    # ==========================
    # Evaluation
    # ==========================

    mae = mean_absolute_error(
        y_test,
        predictions,
    )

    mse = mean_squared_error(
        y_test,
        predictions,
    )

    rmse = mse ** 0.5

    r2 = r2_score(
        y_test,
        predictions,
    )

    print("\n==========================")
    print("MODEL PERFORMANCE")
    print("==========================")

    print(f"MAE  : {mae:.2f}")
    print(f"MSE  : {mse:.2f}")
    print(f"RMSE : {rmse:.2f}")
    print(f"R²   : {r2:.4f}")

    # ==========================
    # Coefficients
    # ==========================

    print("\nModel Coefficients")

    print("---------------------")

    print(
        "GrLivArea:",
        model.coef_[0],
    )

    print(
        "BedroomAbvGr:",
        model.coef_[1],
    )

    print(
        "FullBath:",
        model.coef_[2],
    )

    print(
        "Intercept:",
        model.intercept_,
    )

    # ==========================
    # Save Model
    # ==========================

    MODEL_DIR.mkdir(exist_ok=True)

    joblib.dump(
        model,
        MODEL_PATH,
    )

    print("\nModel Saved Successfully")

    print(MODEL_PATH)

    # ==========================
    # Comparison Table
    # ==========================

    results = pd.DataFrame(
        {
            "Actual Price": y_test.values,
            "Predicted Price": predictions,
        }
    )

    print("\nActual vs Predicted")

    print(results.head(20))

    # ==========================
    # Plot
    # ==========================

    plt.figure(figsize=(8, 6))

    plt.scatter(
        y_test,
        predictions,
        color="blue",
    )

    minimum = min(
        y_test.min(),
        predictions.min(),
    )

    maximum = max(
        y_test.max(),
        predictions.max(),
    )

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        color="red",
    )

    plt.title("Actual Price vs Predicted Price")

    plt.xlabel("Actual Price")

    plt.ylabel("Predicted Price")

    plt.grid(True)

    plt.tight_layout()

    plt.show()


# ==========================
# Main
# ==========================

if __name__ == "__main__":

    try:

        train_model()

    except Exception as e:

        print("\nError:", e)