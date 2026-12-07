from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset" / "pricepulse_demo.csv"
MODEL_DIR = ROOT / "models"
FEATURES = ["category", "base_price", "demand_index", "inventory",
            "competitor_price", "seasonality", "unit_cost"]

def make_preprocessor():
    return ColumnTransformer([
        ("category", OneHotEncoder(handle_unknown="ignore"), ["category"]),
        ("numeric", StandardScaler(), [c for c in FEATURES if c != "category"]),
    ])

def main():
    df = pd.read_csv(DATA)
    X, y = df[FEATURES], df["recommended_price"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    models = {
        "Random Forest": Pipeline([
            ("preprocessor", make_preprocessor()),
            ("regressor", RandomForestRegressor(n_estimators=250, max_depth=14,
             min_samples_leaf=2, random_state=42, n_jobs=-1))
        ]),
        "XGBoost": Pipeline([
            ("preprocessor", make_preprocessor()),
            ("regressor", XGBRegressor(n_estimators=350, max_depth=5, learning_rate=0.045,
             subsample=0.9, colsample_bytree=0.9, objective="reg:squarederror",
             random_state=42, n_jobs=4))
        ])
    }
    report = {}
    fitted = {}
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        report[name] = {
            "MAE": round(float(mean_absolute_error(y_test, pred)), 2),
            "RMSE": round(float(mean_squared_error(y_test, pred) ** 0.5), 2),
            "R2": round(float(r2_score(y_test, pred)), 4)
        }
        fitted[name] = pipe
        print(name, report[name])
    best_name = min(report, key=lambda n: report[n]["MAE"])
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": fitted["Random Forest"], "features": FEATURES},
                MODEL_DIR / "pricepulse_rf.joblib")
    joblib.dump({"model": fitted["XGBoost"], "features": FEATURES},
                MODEL_DIR / "pricepulse_xgb.joblib")
    (MODEL_DIR / "metrics.json").write_text(json.dumps({
        "models": report, "selected_model": best_name,
        "training_data": "synthetic demonstration data",
        "test_rows": len(X_test)
    }, indent=2), encoding="utf-8")
    print("Selected model by lowest test MAE:", best_name)

if __name__ == "__main__":
    main()
