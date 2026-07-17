from pathlib import Path

import joblib
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "model"
    / "house_price_model.pkl"
)


def read_positive_number(message: str) -> float:
    """Read a positive numeric value from the user."""

    while True:
        try:
            value = float(input(message))

            if value <= 0:
                print(
                    "Please enter a value greater than zero."
                )
                continue

            return value

        except ValueError:
            print(
                "Invalid input. Please enter a number."
            )


def read_non_negative_integer(message: str) -> int:
    """Read a non-negative integer from the user."""

    while True:
        try:
            value = int(input(message))

            if value < 0:
                print(
                    "Please enter zero or a positive number."
                )
                continue

            return value

        except ValueError:
            print(
                "Invalid input. Please enter a whole number."
            )


def predict_price() -> None:
    """Load the model and predict a house price."""

    if not MODEL_PATH.exists():
        print("\nTrained model not found.")
        print("First run: python train_model.py")
        return

    model = joblib.load(MODEL_PATH)

    print("\nHOUSE PRICE PREDICTION")
    print("----------------------")

    living_area = read_positive_number(
        "Enter above-ground living area in square feet: "
    )

    bedrooms = read_non_negative_integer(
        "Enter number of bedrooms above ground: "
    )

    full_bathrooms = read_non_negative_integer(
        "Enter number of full bathrooms: "
    )

    new_house = pd.DataFrame(
        [
            {
                "GrLivArea": living_area,
                "BedroomAbvGr": bedrooms,
                "FullBath": full_bathrooms,
            }
        ]
    )

    predicted_price = model.predict(new_house)[0]

    print("\nHOUSE DETAILS")
    print("-------------")
    print(f"Living area: {living_area:,.0f} sq. ft.")
    print(f"Bedrooms: {bedrooms}")
    print(f"Full bathrooms: {full_bathrooms}")

    print("\nPREDICTED PRICE")
    print("---------------")
    print(f"${predicted_price:,.2f}")


if __name__ == "__main__":
    predict_price()