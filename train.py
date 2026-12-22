"""Train and compare regression models that predict Indian flight fares."""
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

DATA_PATH = "Clean_Dataset.csv"
MODEL_PATH = "model.joblib"
CATEGORICAL = [
    "airline", "source_city", "departure_time", "stops",
    "arrival_time", "destination_city", "class",
]
NUMERIC = ["duration", "days_left"]


def main():
    df = pd.read_csv(DATA_PATH)
    X, y = df[CATEGORICAL + NUMERIC], df["price"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(min_samples_leaf=5, random_state=42),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, min_samples_leaf=5, n_jobs=-1, random_state=42
        ),
    }
    fitted, scores = {}, {}
    print(f"{'Model':<20}{'MAE':>10}{'RMSE':>10}{'R2':>8}")
    for name, model in models.items():
        encode = ColumnTransformer(
            [("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)],
            remainder="passthrough",
        )
        pipe = make_pipeline(encode, model).fit(X_train, y_train)
        pred = pipe.predict(X_test)
        fitted[name], scores[name] = pipe, r2_score(y_test, pred)
        print(
            f"{name:<20}{mean_absolute_error(y_test, pred):>10,.0f}"
            f"{root_mean_squared_error(y_test, pred):>10,.0f}{scores[name]:>8.3f}"
        )
    best = max(scores, key=scores.get)
    joblib.dump(fitted[best], MODEL_PATH, compress=3)
    print(f"\nSaved {best} to {MODEL_PATH}")


if __name__ == "__main__":
    main()
