# -*- coding: utf-8 -*-
"""
train.py — Script de ejemplo para registrar experimentos en MLflow en Windows
Soluciona el error de "not a valid remote uri" usando Path.as_uri() -> file:///C:/...
Guarda métricas, artefactos (gráficas) y el modelo entrenado en la carpeta mlruns.
"""

from pathlib import Path
import os
import sys
import json
import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature

# ---- Dependencias de ejemplo para entrenamiento y métricas
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, RocCurveDisplay
import matplotlib.pyplot as plt


# =========================
# CONFIGURACIÓN DE RUTAS
# =========================
# Cambia esta ruta si moviste tu proyecto:
WORKSPACE_DIR = Path(
    r"C:\Users\LENOVO\OneDrive - universidadean.edu.co\Documentos\MAESTRÍA CIENCIA DE DATOS\MLOps y Analítica en la Nube\mlflow-deploy\TallerMlopsFinal"
).resolve()

MLRUNS_DIR = WORKSPACE_DIR / "mlruns"          # carpeta local para tracking/artefactos
ARTIFACTS_LOCAL_DIR = WORKSPACE_DIR / "outputs" # carpeta auxiliar local para gráficos/archivos
EXPERIMENT_NAME = "taller-mlops-final"

# Crear carpetas si no existen
MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_LOCAL_DIR.mkdir(parents=True, exist_ok=True)

# URI válida para Windows -> file:///C:/...
TRACKING_URI = MLRUNS_DIR.as_uri()

print(f"--- Debug: Initial CWD: {Path.cwd()} ---")
print(f"--- Debug: Workspace Dir: {WORKSPACE_DIR} ---")
print(f"--- Debug: MLRuns Dir: {MLRUNS_DIR} ---")
print(f"--- Debug: Tracking URI: {TRACKING_URI} ---")


# =========================
# CONFIG MLflow
# =========================
# Evitar usar "file://C:\..." (inválido). Usamos Path.as_uri() que produce "file:///C:/...".
mlflow.set_tracking_uri(TRACKING_URI)

# TIP: set_experiment crea el experimento si no existe (no necesitamos create_experiment con artifact_location).
mlflow.set_experiment(EXPERIMENT_NAME)


# =========================
# FUNCIÓN PRINCIPAL
# =========================
def main():
    # ---------------------
    # 1) Carga de datos
    # ---------------------
    # Si tienes un CSV propio, descomenta y ajusta:
    # data_path = WORKSPACE_DIR / "data" / "tu_archivo.csv"
    # df = pd.read_csv(data_path)
    # X = df.drop("target", axis=1).values
    # y = df["target"].values

    # Ejemplo reproducible: dataset de cáncer de mama (binario)
    ds = load_breast_cancer()
    X = ds.data
    y = ds.target
    feature_names = ds.feature_names

    # ---------------------
    # 2) Split de datos
    # ---------------------
    test_size = 0.25
    random_state = 42

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # ---------------------
    # 3) Pipeline de modelo
    # ---------------------
    # Puedes ajustar hiperparámetros aquí (C, penalty, solver)
    model_params = dict(C=1.0, penalty="l2", solver="lbfgs", max_iter=1000)

    pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(**model_params)),
        ]
    )

    # ---------------------
    # 4) Ejecutar run en MLflow
    # ---------------------
    with mlflow.start_run(run_name="logreg-breast_cancer"):
        # Log de parámetros "globales" del experimento
        mlflow.log_param("test_size", test_size)
        mlflow.log_param("random_state", random_state)

        # Log de parámetros del modelo
        for k, v in model_params.items():
            mlflow.log_param(f"model__{k}", v)

        # Entrenamiento
        pipe.fit(X_train, y_train)

        # Predicciones y probabilidades
        y_pred = pipe.predict(X_test)
        y_proba = None
        if hasattr(pipe, "predict_proba"):
            y_proba = pipe.predict_proba(X_test)[:, 1]

        # Métricas
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        mlflow.log_metric("accuracy", float(acc))
        mlflow.log_metric("f1", float(f1))

        # ROC AUC (si hay probas)
        if y_proba is not None:
            try:
                roc = roc_auc_score(y_test, y_proba)
                mlflow.log_metric("roc_auc", float(roc))
            except Exception as e:
                print(f"Warn: no se pudo calcular ROC AUC: {e}")

        # ---------------------
        # 5) Artefactos: gráficas
        # ---------------------
        # ROC Curve
        if y_proba is not None:
            try:
                plt.figure()
                RocCurveDisplay.from_predictions(y_test, y_proba)
                roc_path = ARTIFACTS_LOCAL_DIR / "roc_curve.png"
                plt.savefig(roc_path, bbox_inches="tight")
                plt.close()
                mlflow.log_artifact(str(roc_path))
            except Exception as e:
                print(f"Warn: no se pudo generar ROC curve: {e}")

        # Matriz de confusión
        try:
            cm = confusion_matrix(y_test, y_pred)
            plt.figure()
            plt.imshow(cm, interpolation="nearest")
            plt.title("Matriz de confusión")
            plt.xlabel("Predicción")
            plt.ylabel("Real")
            for (i, j), val in np.ndenumerate(cm):
                plt.text(j, i, int(val), ha="center", va="center")
            cm_path = ARTIFACTS_LOCAL_DIR / "confusion_matrix.png"
            plt.savefig(cm_path, bbox_inches="tight")
            plt.close()
            mlflow.log_artifact(str(cm_path))
        except Exception as e:
            print(f"Warn: no se pudo generar matriz de confusión: {e}")

        # ---------------------
        # 6) Registrar el modelo
        # ---------------------
        try:
            signature = infer_signature(X_train, pipe.predict(X_train))
        except Exception:
            signature = None

        mlflow.sklearn.log_model(
            sk_model=pipe,
            artifact_path="model",
            signature=signature,
            input_example=X_train[:5],
            registered_model_name=None,  # o pon un nombre para MLflow Registry si usas server con backend DB
        )

        # Guardar metadatos útiles como JSON
        meta = {
            "features": list(map(str, feature_names)),
            "n_train": int(X_train.shape[0]),
            "n_test": int(X_test.shape[0]),
        }
        meta_path = ARTIFACTS_LOCAL_DIR / "meta.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        mlflow.log_artifact(str(meta_path))

        print("✅ Run completado y registrado en MLflow.")
        print(f"   - accuracy: {acc:.4f} | f1: {f1:.4f}")
        if y_proba is not None:
            try:
                print(f"   - roc_auc: {roc:.4f}")
            except:
                pass


if __name__ == "__main__":
    try:
        main()
        print("\n📁 Revisa tus resultados en:")
        print(f"   Tracking URI (local): {TRACKING_URI}")
        print(f"   Experimento: {EXPERIMENT_NAME}")
        print(f"   Carpeta mlruns: {MLRUNS_DIR}")
        print(f"   Artefactos locales: {ARTIFACTS_LOCAL_DIR}")
    except Exception as e:
        # Re-lanzar para ver el stacktrace completo si algo falla
        print("\n❌ Error durante la ejecución:")
        raise



