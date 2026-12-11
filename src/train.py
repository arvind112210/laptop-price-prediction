from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import ALL_FEATURE_COLS, FEATURE_CAT_COLS, FEATURE_NUM_COLS, build_feature_table


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_path = root / "data" / "laptop_data.csv"
    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(data_path)
    df = build_feature_table(raw_df, drop_dupes=True).dropna(subset=ALL_FEATURE_COLS + ["Price"])

    X = df[ALL_FEATURE_COLS]
    y_log = np.log(df["Price"].astype(float))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_log, test_size=0.2, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), FEATURE_NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), FEATURE_CAT_COLS),
        ]
    )

    candidates: dict[str, object] = {
        "Ridge": Ridge(alpha=10.0),
        "RandomForest": RandomForestRegressor(
            n_estimators=300, max_depth=16, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
    }

    try:
        from xgboost import XGBRegressor

        candidates["XGBoost"] = XGBRegressor(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=5.0,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
        )
    except ImportError:
        print("Note: xgboost not installed; comparing Ridge and RandomForest.")

    best_name = None
    best_rmse = float("inf")
    best_pipeline = None

    actual_test_inr = np.exp(y_test)

    for name, estimator in candidates.items():
        pipe = Pipeline([("prep", preprocessor), ("model", estimator)])
        pipe.fit(X_train, y_train)
        pred_log = pipe.predict(X_test)
        pred_inr = np.exp(pred_log)

        log_r2 = r2_score(y_test, pred_log)
        log_rmse = float(np.sqrt(mean_squared_error(y_test, pred_log)))
        inr_mae = float(mean_absolute_error(actual_test_inr, pred_inr))
        inr_rmse = float(np.sqrt(mean_squared_error(actual_test_inr, pred_inr)))

        print(
            f"{name:14s} | Log R2: {log_r2:.4f} | Log RMSE: {log_rmse:.4f} "
            f"| INR MAE: Rs.{inr_mae:,.0f} | INR RMSE: Rs.{inr_rmse:,.0f}"
        )

        if log_rmse < best_rmse:
            best_rmse = log_rmse
            best_name = name
            best_pipeline = pipe

    out_path = models_dir / "laptop_price_pipeline.pkl"
    joblib.dump(best_pipeline, out_path)
    print(f"\nSaved best model ({best_name}) to {out_path}")


if __name__ == "__main__":
    main()