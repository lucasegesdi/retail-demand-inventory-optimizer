from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_generator import generate_retail_dataset
from src.forecaster import train_and_forecast_4w
from src.inventory_metrics import calculate_reorder_parameters, compute_abc_xyz_classification

st.set_page_config(page_title="RetailPulse AR", layout="wide")
st.title("RetailPulse AR — Pronóstico de Demanda y Reposición")

with st.sidebar:
    st.header("Parámetros operativos")
    n_skus = st.slider("Cantidad de SKUs", 50, 250, 150, step=25)
    service_z = st.selectbox("Nivel de servicio (Z)", options=[1.28, 1.65, 2.33], index=1)
    status_filter = st.multiselect(
        "Filtrar estado",
        ["Quiebre / Urgente", "Pedir hoy", "Saludable", "Sobrestock"],
        default=["Quiebre / Urgente", "Pedir hoy"],
    )

catalog_df, sales_df = generate_retail_dataset(n_skus=n_skus, days=730, seed=42)
sales_df["date"] = pd.to_datetime(sales_df["date"])

abc_xyz_df = compute_abc_xyz_classification(sales_df)
forecast_df, val_wape = train_and_forecast_4w(sales_df)

rng = np.random.default_rng(123)
current_stock = pd.DataFrame(
    {
        "sku": catalog_df["sku"],
        "on_hand_units": rng.integers(0, 180, size=len(catalog_df)),
    }
)

plan_df = calculate_reorder_parameters(catalog_df, forecast_df, current_stock, service_level_z=service_z)
plan_df = plan_df.merge(abc_xyz_df[["sku", "abc_xyz", "revenue"]], on="sku", how="left")

c1, c2, c3, c4 = st.columns(4)
c1.metric("WAPE validación (8 sem.)", f"{val_wape * 100:.1f}%")
c2.metric("SKUs a pedir / urgentes", int(plan_df["status"].isin(["Quiebre / Urgente", "Pedir hoy"]).sum()))
c3.metric("Inversión sugerida ($)", f"{plan_df['suggested_order_cost'].sum():,.0f}")
c4.metric("Facturación histórica ($)", f"{sales_df['revenue'].sum():,.0f}")

fig = px.treemap(
    abc_xyz_df,
    path=["abc_xyz", "category", "sku"],
    values="revenue",
    title="Matriz ABC-XYZ por facturación",
)
st.plotly_chart(fig, use_container_width=True)

filtered = plan_df[plan_df["status"].isin(status_filter)] if status_filter else plan_df
st.subheader("Orden de compra sugerida")
st.dataframe(filtered.sort_values("suggested_order_cost", ascending=False), use_container_width=True)

csv_bytes = filtered.to_csv(index=False).encode("utf-8")
st.download_button("Descargar orden (.csv)", data=csv_bytes, file_name="orden_compra_sugerida.csv", mime="text/csv")