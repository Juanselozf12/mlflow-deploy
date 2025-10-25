# -*- coding: utf-8 -*-
"""
validate-1.py — Valida el último modelo registrado en MLflow para el experimento 'taller-mlops-final'.
- Evita depender de un 'model.pkl' en la raíz: carga el modelo desde MLflow (runs:/<run_id>/model).
- Usa el mismo dataset del entrenamiento (breast_cancer) para evitar mismatch de dimensiones.
"""

from pathlib import Path
import mlflow
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

# =========================
# CONFIGURACIÓN
# =========================
WORKSPACE_DIR = Path(
    r"C:\Users\LENOVO\OneDrive - universidadean.edu.co\Documentos\MAESTRÍA CIENCIA DE DATOS\MLOps y Analítica en la Nube\mlflow-deploy\TallerMlopsFinal"
).resolve()
MLRUNS_DIR = WORKSPACE_DIR / "mlruns"
TRACKING_URI = MLRUNS_DIR.as_uri()  # file:///C:/...

EXPERIMENT_NAME = "taller-mlops-final"
RUN_ORDER = ["start_time DESC"]  # último run primero

print(f"--- Debug: Tracking URI: {TRACKING_URI} ---")
mlflow.set_tracking_uri(TRACKING_URI)

# =========================
# OBTENER EL ÚLTIMO RUN
# =========================
exp = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
if exp is None:
    raise RuntimeError(f"No existe el experimento '{EXPERIMENT_NAME}' en {TRACKING_URI}")

df = mlflow.search_runs(
    experiment_ids=[exp.experiment_id],
    filter_string="attributes.status = 'FINISHED'",
    order_by=RUN_ORDER,
    max_results=1,
)

if df.empty:
    raise RuntimeError(f"No hay runs finalizados en el experimento '{EXPERIMENT_NAME}'.")

run_id = df.iloc[0]["run_id"]
print(f"--- Debug: Último run FINISHED -> run_id={run_id} ---")

# Por convención en train.py, el modelo quedó bajo el artifact 'model'
model_uri = f"runs:/{run_id}/model"
print(f"--- Debug: Cargando modelo desde: {model_uri} ---")

model = mlflow.sklearn.load_model(model_uri)

# =========================
# CARGAR DATASET (COINCIDENTE)
# =========================
print("--- Debug: Cargando dataset breast_cancer ---")
ds = load_breast_cancer()
X = ds.data
y = ds.target
print(f"--- Debug: Dimensiones X: {X.shape} ---")  # (n, 30) esperado

# =========================
# PREDICCIONES Y MÉTRICAS
# =========================
y_pred = model.predict(X)

acc = accuracy_score(y, y_pred)
f1 = f1_score(y, y_pred)
print(f"✅ Validación sobre breast_cancer: accuracy={acc:.4f} | f1={f1:.4f}")

# ROC AUC si el modelo soporta predict_proba
if hasattr(model, "predict_proba"):
    try:
        y_proba = model.predict_proba(X)[:, 1]
        roc = roc_auc_score(y, y_proba)
        print(f"   roc_auc={roc:.4f}")
    except Exception as e:
        print(f"   Warn: no se pudo calcular ROC AUC: {e}")

print("\n📁 Origen del modelo:", model_uri)
print("🧪 Experimento:", EXPERIMENT_NAME)
print("📂 MLRUNS:", MLRUNS_DIR)
