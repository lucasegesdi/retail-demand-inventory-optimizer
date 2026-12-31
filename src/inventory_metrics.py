from __future__ import annotations

import numpy as np
import pandas as pd


def compute_abc_xyz_classification(sales_df: pd.DataFrame) -> pd.DataFrame:
    """Calcula segmentación ABC (ingresos acumulados) y XYZ (variabilidad semanal)."""
    sku_rev = (
        sales_df.groupby(["sku", "category"], as_index=False)["revenue"]
        .sum()
        .sort_values("revenue", ascending=False)
    )
    total_rev = sku_rev["revenue"].sum()
    sku_rev["rev_share"] = np.where(total_rev > 0, sku_rev["revenue"] / total_rev, 0.0)
    sku_rev["cum_rev_share"] = sku_rev["rev_share"].cumsum()

    sku_rev["abc_class"] = np.where(
        sku_rev["cum_rev_share"] <= 0.80,
        "A",
        np.where(sku_rev["cum_rev_share"] <= 0.95, "B", "C"),
    )

    weekly = (
        sales_df.assign(week=sales_df["date"].dt.to_period("W").dt.start_time)
        .groupby(["sku", "week"], as_index=False)["units_sold"]
        .sum()
    )
    stats = weekly.groupby("sku", as_index=False)["units_sold"].agg(mean_w="mean", std_w="std")
    stats["std_w"] = stats["std_w"].fillna(0.0)
    stats["cv"] = np.where(stats["mean_w"] > 0, stats["std_w"] / stats["mean_w"], np.inf)

    stats["xyz_class"] = np.where(
        stats["cv"] <= 0.50,
        "X",
        np.where(stats["cv"] <= 1.00, "Y", "Z"),
    )

    merged = sku_rev.merge(stats[["sku", "mean_w", "std_w", "cv", "xyz_class"]], on="sku", how="left")
    merged["abc_xyz"] = merged["abc_class"] + merged["xyz_class"]
    return merged


def calculate_reorder_parameters(
    catalog_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    current_stock: pd.DataFrame,
    service_level_z: float = 1.65,  # ~95% nivel de servicio
) -> pd.DataFrame:
    """Calcula stock de seguridad, punto de reorden (ROP) y cantidad sugerida de compra."""
    df = forecast_df.merge(catalog_df, on=["sku", "category"], how="left")
    df = df.merge(current_stock[["sku", "on_hand_units"]], on="sku", how="left")
    df["on_hand_units"] = df["on_hand_units"].fillna(0.0)

    lead_time_weeks = df["lead_time_days"] / 7.0
    demand_std_weekly = df["demand_std_weekly"].fillna(0.0)

    df["safety_stock"] = np.ceil(service_level_z * demand_std_weekly * np.sqrt(lead_time_weeks))
    df["reorder_point"] = np.ceil(df["forecast_weekly"] * lead_time_weeks + df["safety_stock"])

    target_stock = df["forecast_4w"] + df["safety_stock"]
    df["suggested_order_units"] = np.where(
        df["on_hand_units"] <= df["reorder_point"],
        np.maximum(0.0, np.ceil(target_stock - df["on_hand_units"])),
        0.0,
    )
    df["suggested_order_cost"] = df["suggested_order_units"] * df["unit_cost"]

    df["status"] = np.where(
        df["on_hand_units"] <= df["reorder_point"] * 0.5,
        "Quiebre / Urgente",
        np.where(
            df["on_hand_units"] <= df["reorder_point"],
            "Pedir hoy",
            np.where(df["on_hand_units"] > df["forecast_4w"] * 2.5, "Sobrestock", "Saludable"),
        ),
    )
    return df