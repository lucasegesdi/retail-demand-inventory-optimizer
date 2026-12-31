# retail-demand-inventory-optimizer
Optimización de Inventario y Pronóstico de Demanda para Pymes
retail-demand-inventory-optimizer/
├── data/
│   ├── raw/                  # Script generador de ventas históricas sintéticas (24 meses)
│   └── processed/            # Datasets limpios y tabla maestra de SKUs
├── notebooks/
│   ├── 01_eda_abc_xyz.ipynb          # Análisis exploratorio y matriz ABC-XYZ
│   └── 02_demand_forecasting.ipynb   # Comparación de modelos y métricas (MAE, RMSE, WAPE)
├── src/
│   ├── __init__.py
│   ├── data_generator.py     # Genera transacciones con estacionalidad, feriados y quiebres
│   ├── inventory_metrics.py  # Cálculo de rotación, margen, safety stock y punto de pedido
│   └── forecaster.py         # Pipeline de entrenamiento y predicción a 4 semanas
├── app/
│   └── streamlit_app.py      # Tablero interactivo con alertas de reposición
├── tests/
│   └── test_inventory.py     # Tests unitarios de fórmulas de stock
├── requirements.txt
└── README.md                 # Documentación ejecutiva con capturas y métricas