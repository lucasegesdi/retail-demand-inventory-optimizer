from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def generate_retail_dataset(
    n_skus: int = 150,
    days: int = 730,
    seed: int = 42,
    output_dir: str | Path = "data/raw",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Genera catálogo de SKUs y serie diaria de ventas con quiebres de stock."""
    rng = np.random.default_rng(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    categories = [
        ("Limpieza", 1.25, (3, 7)),
        ("Almacen", 1.22, (4, 10)),
        ("Higiene", 1.35, (3, 8)),
        ("Hogar", 1.50, (7, 15)),
        ("Bebidas", 1.28, (2, 5)),
    ]

    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=days, freq="D")
    catalog_rows = []
    sales_rows = []

    for i in range(1, n_skus + 1):
        sku = f"SKU-{i:03d}"
        cat_name, margin_mult, lt_range = categories[i % len(categories)]

        base_daily_demand = float(np.clip(rng.lognormal(mean=1.1, sigma=1.05), 0.15, 45.0))
        unit_cost = float(np.round(rng.uniform(450, 18000), 2))
        unit_price = float(np.round(unit_cost * margin_mult, 2))
        lead_time_days = int(rng.integers(lt_range[0], lt_range[1] + 1))

        catalog_rows.append(
            {
                "sku": sku,
                "category": cat_name,
                "unit_cost": unit_cost,
                "unit_price": unit_price,
                "lead_time_days": lead_time_days,
            }
        )

        day_of_year = dates.dayofyear.to_numpy()
        seasonal = 1.0 + 0.22 * np.sin(2 * np.pi * day_of_year / 365.25)
        weekend_boost = np.where(
            dates.dayofweek.isin([4, 5]), 1.28, np.where(dates.dayofweek == 6, 0.55, 1.0)
        )
        month_end_boost = np.where(dates.day >= 25, 1.15, 1.0)

        expected_units = base_daily_demand * seasonal * weekend_boost * month_end_boost
        raw_demand = rng.poisson(lam=np.maximum(expected_units, 0.05))

        stockout_prob = rng.uniform(0.01, 0.09)
        is_stockout = rng.random(days) < stockout_prob
        observed_units = np.where(is_stockout, 0, raw_demand)

        for dt, true_d, obs_d, stockout in zip(dates, raw_demand, observed_units, is_stockout):
            sales_rows.append(
                {
                    "date": dt,
                    "sku": sku,
                    "category": cat_name,
                    "units_sold": int(obs_d),
                    "true_demand": int(true_d),
                    "is_stockout": bool(stockout),
                    "revenue": float(obs_d * unit_price),
                    "cogs": float(obs_d * unit_cost),
                }
            )

    catalog_df = pd.DataFrame(catalog_rows)
    sales_df = pd.DataFrame(sales_rows)

    catalog_df.to_csv(out_path / "sku_catalog.csv", index=False)
    sales_df.to_parquet(out_path / "daily_sales.parquet", index=False)

    return catalog_df, sales_df


if __name__ == "__main__":
    cat, sales = generate_retail_dataset()
    print(f"Catálogo: {cat.shape} | Ventas diarias: {sales.shape}")