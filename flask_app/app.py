import os
import joblib
import pandas as pd

from flask import Flask, render_template, request

app = Flask(__name__)

# Project directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load trained Random Forest pipeline
MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "best_random_forest.pkl"
)

model = joblib.load(MODEL_PATH)

# Category mappings
locations = [
    "AliceSprings", "Brisbane", "Cairns", "Canberra",
    "Cobar", "CoffsHarbour", "Darwin", "Hobart",
    "Melbourne", "MelbourneAirport", "Mildura", "Moree",
    "MountGambier", "NorfolkIsland", "Nuriootpa", "Perth",
    "PerthAirport", "Portland", "Sale", "Sydney",
    "SydneyAirport", "Townsville", "WaggaWagga",
    "Watsonia", "Williamtown", "Woomera"
]

directions = [
    "E", "ENE", "ESE", "N", "NE", "NNE", "NNW", "NW",
    "S", "SE", "SSE", "SSW", "SW", "W", "WNW", "WSW"
]


@app.route("/")
def home():
    return render_template(
        "index.html",
        locations=locations,
        directions=directions
    )


@app.route("/predict", methods=["POST"])
def predict():

    features = [
        "Location",
        "MinTemp",
        "MaxTemp",
        "Rainfall",
        "Evaporation",
        "Sunshine",
        "WindGustDir",
        "WindGustSpeed",
        "WindDir9am",
        "WindDir3pm",
        "WindSpeed9am",
        "WindSpeed3pm",
        "Humidity9am",
        "Humidity3pm",
        "Pressure9am",
        "Pressure3pm",
        "Cloud9am",
        "Cloud3pm",
        "Temp9am",
        "Temp3pm",
        "RainToday",
        "Month"
    ]

    try:
        # Get form values
        values = [
            float(request.form[feature])
            for feature in features
        ]

        input_data = pd.DataFrame(
            [values],
            columns=features
        )

        # Validate humidity (0 to 100)
        for column in ["Humidity9am", "Humidity3pm"]:

            value = input_data[column].iloc[0]

            if not 0 <= value <= 100:
                raise ValueError(
                    f"{column} must be between 0 and 100."
                )

        # Validate cloud values (0 to 8)
        for column in ["Cloud9am", "Cloud3pm"]:

            value = input_data[column].iloc[0]

            if not 0 <= value <= 8:
                raise ValueError(
                    f"{column} must be between 0 and 8."
                )

        # Validate month (1 to 12)
        month = input_data["Month"].iloc[0]

        if not month.is_integer() or not 1 <= month <= 12:
            raise ValueError(
                "Month must be a whole number between 1 and 12."
            )

        # Validate non-negative weather values
        non_negative_columns = [
            "Rainfall",
            "Evaporation",
            "Sunshine",
            "WindGustSpeed",
            "WindSpeed9am",
            "WindSpeed3pm"
        ]

        for column in non_negative_columns:

            value = input_data[column].iloc[0]

            if value < 0:
                raise ValueError(
                    f"{column} cannot be negative."
                )

        # Validate category codes
        if not 0 <= input_data["Location"].iloc[0] < len(locations):
            raise ValueError("Invalid Location selected.")

        for column in ["WindGustDir", "WindDir9am", "WindDir3pm"]:

            value = input_data[column].iloc[0]

            if not value.is_integer() or not 0 <= value < len(directions):
                raise ValueError(f"Invalid {column} selected.")

        rain_today = input_data["RainToday"].iloc[0]

        if rain_today not in [0, 1]:
            raise ValueError("Rain Today must be No or Yes.")

        # Make prediction
        prediction = model.predict(input_data)[0]

        result = (
            "Rain Tomorrow"
            if prediction == 1
            else "No Rain Tomorrow"
        )

        return render_template(
            "index.html",
            locations=locations,
            directions=directions,
            prediction_text=result
        )

    except ValueError as error:

        return render_template(
            "index.html",
            locations=locations,
            directions=directions,
            prediction_text=f"Invalid Input: {error}"
        )

    except Exception as error:

        return render_template(
            "index.html",
            locations=locations,
            directions=directions,
            prediction_text=f"Prediction Error: {error}"
        )


if __name__ == "__main__":
    app.run(debug=True)