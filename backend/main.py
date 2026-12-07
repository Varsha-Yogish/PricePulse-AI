
from pathlib import Path
from datetime import datetime, timezone
import sqlite3
import joblib
import pandas as pd
import numpy as np
import shap

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
DB_PATH = ROOT / "backend" / "pricepulse.db"

FEATURES = [
    "category",
    "base_price",
    "demand_index",
    "inventory",
    "competitor_price",
    "seasonality",
    "unit_cost"
]

app = FastAPI(
    title="PricePulse AI API",
    version="3.0.0",
    description="Dynamic pricing API with model comparison and explainability."
)


def connect_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with connect_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                category TEXT NOT NULL,
                base_price REAL NOT NULL,
                demand_index REAL NOT NULL,
                inventory INTEGER NOT NULL,
                competitor_price REAL NOT NULL,
                seasonality REAL NOT NULL,
                unit_cost REAL NOT NULL,
                model_price REAL NOT NULL,
                recommended_price REAL NOT NULL,
                price_change_pct REAL NOT NULL,
                estimated_margin REAL NOT NULL,
                model_name TEXT DEFAULT 'XGBoost'
            )
        """)

        cols = [
            r["name"]
            for r in conn.execute(
                "PRAGMA table_info(predictions)"
            ).fetchall()
        ]

        if "model_name" not in cols:
            conn.execute("""
                ALTER TABLE predictions
                ADD COLUMN model_name TEXT DEFAULT 'Random Forest'
            """)

        conn.commit()


init_db()


class PredictionInput(BaseModel):
    category: str = Field(
        pattern="^(Electronics|Fashion|Home|Beauty|Sports)$"
    )
    base_price: float = Field(gt=0, le=1000000)
    demand_index: float = Field(ge=0, le=100)
    inventory: int = Field(ge=0, le=1000000)
    competitor_price: float = Field(gt=0, le=1000000)
    seasonality: float = Field(ge=0.5, le=1.8)
    unit_cost: float = Field(gt=0, le=1000000)
    model_name: str = Field(
        default="XGBoost",
        pattern="^(XGBoost|Random Forest)$"
    )


def load_model(name):
    filename = (
        "pricepulse_xgb.joblib"
        if name == "XGBoost"
        else "pricepulse_rf.joblib"
    )

    path = MODEL_DIR / filename

    if not path.exists():
        raise HTTPException(
            status_code=503,
            detail=f"{name} model missing. Run setup.bat."
        )

    return joblib.load(path)["model"]


def make_input_row(data):
    return pd.DataFrame([
        {feature: getattr(data, feature) for feature in FEATURES}
    ], columns=FEATURES)


@app.get("/")
def home():
    return {
        "message": "PricePulse AI API is running",
        "version": "3.0.0",
        "docs": "/docs"
    }


@app.get("/health")
def health():
    return {
        "status": "online",
        "xgboost_available": (
            MODEL_DIR / "pricepulse_xgb.joblib"
        ).exists(),
        "random_forest_available": (
            MODEL_DIR / "pricepulse_rf.joblib"
        ).exists(),
        "database": DB_PATH.name
    }


@app.post("/predict")
def predict(data: PredictionInput):
    model = load_model(data.model_name)
    row = make_input_row(data)

    model_price = float(model.predict(row)[0])

    recommended = round(
        max(
            data.unit_cost * 1.05,
            min(model_price, data.base_price * 1.25)
        ),
        2
    )

    change = round(
        (recommended / data.base_price - 1) * 100,
        2
    )

    margin = round(recommended - data.unit_cost, 2)
    stamp = datetime.now(timezone.utc).isoformat()

    with connect_db() as conn:
        cur = conn.execute("""
            INSERT INTO predictions (
                created_at,
                category,
                base_price,
                demand_index,
                inventory,
                competitor_price,
                seasonality,
                unit_cost,
                model_price,
                recommended_price,
                price_change_pct,
                estimated_margin,
                model_name
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            stamp,
            data.category,
            data.base_price,
            data.demand_index,
            data.inventory,
            data.competitor_price,
            data.seasonality,
            data.unit_cost,
            round(model_price, 2),
            recommended,
            change,
            margin,
            data.model_name
        ))

        pid = cur.lastrowid
        conn.commit()

    return {
        "prediction_id": pid,
        "created_at": stamp,
        "model_name": data.model_name,
        "model_price": round(model_price, 2),
        "recommended_price": recommended,
        "price_change_pct": change,
        "estimated_margin": margin,
        "margin_rate_pct": (
            round(margin / recommended * 100, 2)
            if recommended else 0
        ),
        "note": (
            "Estimate from synthetic training data; "
            "not a validated commercial price."
        )
    }


@app.get("/history")
def history(limit: int = 100):
    if not 1 <= limit <= 500:
        raise HTTPException(
            status_code=400,
            detail="limit must be between 1 and 500"
        )

    with connect_db() as conn:
        rows = conn.execute(
            "SELECT * FROM predictions ORDER BY id DESC LIMIT ?",
            (limit,)
        ).fetchall()

    return {
        "count": len(rows),
        "items": [dict(row) for row in rows]
    }


@app.get("/stats")
def stats():
    with connect_db() as conn:
        result = conn.execute("""
            SELECT
                COUNT(*) total,
                AVG(recommended_price) avg_price,
                AVG(estimated_margin) avg_margin
            FROM predictions
        """).fetchone()

    return {
        "total_predictions": result["total"],
        "average_recommended_price": round(
            result["avg_price"] or 0, 2
        ),
        "average_estimated_margin": round(
            result["avg_margin"] or 0, 2
        )
    }


@app.post("/explain")
def explain(data: PredictionInput):
    try:
        model = load_model(data.model_name)
        row = make_input_row(data)

        sample_path = ROOT / "dataset" / "pricepulse_demo.csv"

        if not sample_path.exists():
            raise HTTPException(
                status_code=503,
                detail="Demo dataset missing. Run setup.bat."
            )

        background = pd.read_csv(sample_path)[FEATURES]
        background = background.sample(
            min(20, len(background)),
            random_state=42
        ).reset_index(drop=True)

        # Keep category as text and numeric columns as numbers.
        background["category"] = background["category"].astype(str)
        row["category"] = row["category"].astype(str)

        for feature in FEATURES:
            if feature != "category":
                background[feature] = pd.to_numeric(
                    background[feature]
                )
                row[feature] = pd.to_numeric(row[feature])

        # KernelExplainer supports this mixed text/numeric input
        # through the prediction wrapper below.
        def prediction_function(values):
            values = np.asarray(values, dtype=object)

            if values.ndim == 1:
                values = values.reshape(1, -1)

            frame = pd.DataFrame(
                values,
                columns=FEATURES
            )

            frame["category"] = frame["category"].astype(str)

            for feature in FEATURES:
                if feature != "category":
                    frame[feature] = pd.to_numeric(
                        frame[feature]
                    )

            return np.asarray(
                model.predict(frame),
                dtype=float
            )

        explainer = shap.KernelExplainer(
            prediction_function,
            background.to_numpy(dtype=object)
        )

        shap_values = explainer.shap_values(
            row.to_numpy(dtype=object),
            nsamples=100
        )

        # Handle SHAP output formats across versions.
        if isinstance(shap_values, list):
            shap_values = shap_values[0]

        shap_values = np.asarray(shap_values)

        if shap_values.ndim == 2:
            impacts_array = shap_values[0]
        else:
            impacts_array = shap_values.reshape(-1)

        base_value = np.asarray(
            explainer.expected_value
        ).reshape(-1)[0]

        impacts = []

        for feature, value in zip(FEATURES, impacts_array):
            impact = float(value)

            impacts.append({
                "feature": feature,
                "impact": round(impact, 4),
                "direction": (
                    "increases prediction"
                    if impact > 0
                    else "decreases prediction"
                )
            })

        impacts.sort(
            key=lambda item: abs(item["impact"]),
            reverse=True
        )

        prediction = float(model.predict(row)[0])

        return {
            "model_name": data.model_name,
            "base_value": round(float(base_value), 2),
            "prediction": round(prediction, 2),
            "feature_impacts": impacts,
            "method": "SHAP KernelExplainer"
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"SHAP explanation failed: {str(error)}"
        )


@app.get("/model-metrics")
def model_metrics():
    import json

    path = MODEL_DIR / "metrics.json"

    if not path.exists():
        raise HTTPException(
            status_code=503,
            detail="Metrics missing; run setup.bat."
        )

    return json.loads(
        path.read_text(encoding="utf-8")
    )
