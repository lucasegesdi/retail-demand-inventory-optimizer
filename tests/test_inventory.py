import pandas as pd
from src.inventory_metrics import calculate_reorder_parameters, compute_abc_xyz_classification


def test_abc_xyz_and_reorder_point():
    dates = pd.date_range("2026-01-01", periods=28, freq="D")
    sales = pd.DataFrame(
        {
            "date": list(dates) * 2,
            "sku": ["SKU-001"] * 28 + ["SKU-002"] * 28,
            "category": ["Limpieza"] * 56,
            "units_sold": [10] * 28 + [1] * 28,
            "revenue": [1000.0] * 28 + [100.0] * 28,
        }
    )
    abc = compute_abc_xyz_classification(sales)
    assert set(abc["abc_class"]).issubset({"A", "B", "C"})

    catalog = pd.DataFrame(
        {
            "sku": ["SKU-001", "SKU-002"],
            "category": ["Limpieza", "Limpieza"],
            "unit_cost": [50.0, 50.0],
            "unit_price": [100.0, 100.0],
            "lead_time_days": [7, 7],
        }
    )
    forecast = pd.DataFrame(
        {
            "sku": ["SKU-001", "SKU-002"],
            "category": ["Limpieza", "Limpieza"],
            "forecast_weekly": [70.0, 7.0],
            "forecast_4w": [280.0, 28.0],
            "demand_std_weekly": [5.0, 1.0],
        }
    )
    stock = pd.DataFrame({"sku": ["SKU-001", "SKU-002"], "on_hand_units": [10, 500]})

    plan = calculate_reorder_parameters(catalog, forecast, stock)
    assert plan.loc[plan["sku"] == "SKU-001", "suggested_order_units"].iloc[0] > 0
    assert plan.loc[plan["sku"] == "SKU-002", "suggested_order_units"].iloc[0] == 0
