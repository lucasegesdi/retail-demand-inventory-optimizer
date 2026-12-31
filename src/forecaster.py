from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor


def weighted_ape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """WAPE: robusto frente a ceros y quiebres de stock."""
    denom = np.sum(np.abs(y_true))
    if denom == 0:
        return 0.0
    return float(np.sum(np.abs(y_true - y_pred)) / denom)


def build_weekly_features(sales_df: pd.DataFrame) -> pd.DataFrame:
    """Agrega ventas a nivel semanal y construye lags + estacionalidad."""
    df = sales_df.copy()
    df["effective_units"] = np.where(
        df["is_stockout"] & (df["units_sold"] == 0),
        np.nan,
        df["units_sold"],
    )
    df["week"] = df["date"].dt.to_period("W").dt.start_time

    weekly = (
        df.groupby(["sku", "category", "week"], as_index=False)
        .agg(
            units_week=("units_sold", "sum"),
            eff_units_week=("effective_units", "mean"),
            stockout_days=("is_stockout", "sum"),
        )
        .sort_values(["sku", "week"])
    )

    weekly["target_units"] = np.where(
        weekly["stockout_days"] > 0,
        np.maximum(weekly["units_week"], weekly["eff_units_week"] * 7.0),
        weekly["units_week"],
    )

    g = weekly.groupby("sku")
    for lag in (1, 2, 3, 4, 8):
        weekly[f"lag_{lag}"] = g["target_units"].shift(lag)

    weekly["roll_mean_4"] = g["target_units"].transform(
        lambda s: s.shift(1).rolling(4, min_periods=1).mean()
    )
    weekly["roll_std_4"] = (
        g["target_units"]
        .transform(lambda s: s.shift(1).rolling(4, min_periods=1).std())
        .fillna(0.0)
    )

    week_dt = pd.to_datetime(weekly["week"])
    weekly["week_of_year"] = week_dt.dt.isocalendar().week.astype(int)
    weekly["month"] = week_dt.dt.month.astype(int)
    weekly["sin_week"] = np.sin(2 * np.pi * weekly["week_of_year"] / 52.0)
    weekly["cos_week"] = np.cos(2 * np.pi * weekly["week_of_year"] / 52.0)

    weekly["sku_code"] = weekly["sku"].astype("category").cat.codes
    weekly["cat_code"] = weekly["category"].astype("category").cat.codes
    return weekly


def train_and_forecast_4w(sales_df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Entrena con validación temporal (últimas 8 semanas) y proyecta 4 semanas."""
    weekly = build_weekly_features(sales_df).dropna(subset=["lag_1"]).copy()

    feature_cols = [
        "sku_code",
        "cat_code",
        "lag_1",
        "lag_2",
        "lag_3",
        "lag_4",
        "lag_8",
        "roll_mean_4",
        "roll_std_4",
        "sin_week",
        "cos_week",
        "month",
    ]

    cutoff = weekly["week"].max() - pd.Timedelta(weeks=8)
    train_df = weekly[weekly["week"] <= cutoff]
    val_df = weekly[weekly["week"] > cutoff]

    model = HistGradientBoostingRegressor(
        max_iter=250,
        learning_rate=0.05,
        max_depth=6,
        random_state=42,
    )
    model.fit(train_df[feature_cols], train_df["target_units"])

    val_preds = np.clip(model.predict(val_df[feature_cols]), 0.0, None)
    val_wape = weighted_ape(val_df["target_units"].to_numpy(), val_preds)

    model.fit(weekly[feature_cols], weekly["target_units"])
    latest_week = weekly["week"].max()
    latest_rows = weekly[weekly["week"] == latest_week].copy()

    next_week_pred = np.clip(model.predict(latest_rows[feature_cols]), 0.0, None)
    demand_std = weekly.groupby("sku")["target_units"].std().fillna(1.0)

    forecast_df = pd.DataFrame(
        {
            "sku": latest_rows["sku"].to_numpy(),
            "category": latest_rows["category"].to_numpy(),
            "forecast_weekly": np.round(next_week_pred, 2),
            "forecast_4w": np.round(next_week_pred * 4.0, 2),
        }
    ).merge(demand_std.rename("demand_std_weekly"), on="sku", how="left")

    return forecast_df, val_wape