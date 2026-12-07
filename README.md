# PricePulse AI — Phase 3

Adds XGBoost, Random Forest vs XGBoost evaluation, SHAP explanations and a scenario-based price/revenue simulator.

## Important data note
The included dataset is synthetic demonstration data. The elasticity simulator uses an explicitly illustrative demand-response assumption; it is not learned from customer purchase history. Validate with real sales, price and competitor data before commercial use.

## Windows
1. Extract this ZIP.
2. Open the inner `PricePulse_AI` folder in VS Code.
3. Keep your old Phase 2 folder as a backup.
4. Run `setup.bat`.
5. Run `run.bat`.

Dashboard: http://localhost:8501
API docs: http://127.0.0.1:8000/docs

The existing SQLite database is not included in this upgrade package. If you want to retain previous prediction records, copy your Phase 2 `backend/pricepulse.db` into the Phase 3 `backend` folder before first launch. Do not overwrite it after new Phase 3 predictions have been created.
