from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dataset" / "pricepulse_demo.csv"

def main():
    rng = np.random.default_rng(42)
    n = 5000
    categories = ["Electronics", "Fashion", "Home", "Beauty", "Sports"]
    category = rng.choice(categories, n)
    base_price = rng.uniform(150, 5000, n).round(2)
    demand_index = rng.uniform(20, 100, n)
    inventory = rng.integers(5, 500, n)
    competitor_price = (base_price * rng.uniform(0.82, 1.18, n)).round(2)
    seasonality = rng.uniform(0.75, 1.35, n)
    cost = base_price * rng.uniform(0.48, 0.78, n)
    demand_factor = 0.88 + (demand_index - 50) / 250
    stock_factor = np.where(inventory < 30, 1.06, np.where(inventory > 250, 0.96, 1.0))
    seasonal_factor = 0.92 + (seasonality - 1.0) * 0.30
    competitor_factor = 0.35 + 0.65 * (competitor_price / base_price)
    target = base_price * demand_factor * stock_factor * seasonal_factor
    target = 0.65 * target + 0.35 * competitor_price * competitor_factor
    target = np.maximum(target, cost * 1.08)
    target = np.minimum(target, base_price * 1.35)
    target *= rng.normal(1.0, 0.025, n)
    target = np.maximum(target, cost * 1.03)
    df = pd.DataFrame({
        "category": category, "base_price": base_price,
        "demand_index": demand_index.round(1), "inventory": inventory,
        "competitor_price": competitor_price, "seasonality": seasonality.round(3),
        "unit_cost": cost.round(2), "recommended_price": target.round(2)
    })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Saved {len(df)} synthetic records to {OUT}")

if __name__ == "__main__":
    main()
