"""Predict a flight fare with the model saved by train.py."""
import argparse

import joblib
import pandas as pd

CITIES = ["Delhi", "Mumbai", "Bangalore", "Kolkata", "Hyderabad", "Chennai"]
TIMES = ["Early_Morning", "Morning", "Afternoon", "Evening", "Night", "Late_Night"]
CHOICES = {
    "airline": ["SpiceJet", "AirAsia", "Vistara", "GO_FIRST", "Indigo", "Air_India"],
    "source_city": CITIES,
    "departure_time": TIMES,
    "stops": ["zero", "one", "two_or_more"],
    "arrival_time": TIMES,
    "destination_city": CITIES,
    "class": ["Economy", "Business"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, choices in CHOICES.items():
        parser.add_argument(f"--{name}", choices=choices, required=True)
    parser.add_argument("--duration", type=float, required=True, help="hours")
    parser.add_argument("--days_left", type=int, required=True)
    args = vars(parser.parse_args())
    if args["source_city"] == args["destination_city"]:
        parser.error("source and destination must differ")

    model = joblib.load("model.joblib")
    price = model.predict(pd.DataFrame([args]))[0]
    print(f"Predicted fare: Rs {price:,.0f}")


if __name__ == "__main__":
    main()
