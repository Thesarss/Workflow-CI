"""
Entry point MLflow Project untuk CI retraining (Kriteria 3).

Dijalankan oleh `mlflow run MLProject --env-manager=local --experiment-name "SML_CI_Pipeline"`.
Script ini:
1. Membaca dataset hasil preprocessing (`heart_disease_preprocessing/heart_clean.csv`).
2. Melatih Pipeline (StandardScaler + RandomForestClassifier) dengan parameter dari CLI.
3. Mencatat parameter, metrik, dan model ke MLflow run yang dibuat oleh `mlflow run`
   (melalui environment variable `MLFLOW_RUN_ID`).
4. Mengekspor artefak model ke `../model_artifact` dan run id ke `../run_id.txt`
   agar bisa di-commit serta dipakai untuk build Docker image di GitHub Actions.
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

# Pastikan output UTF-8 di Windows (MLflow mencetak emoji pada URL run)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_estimators", type=int, default=200)
    parser.add_argument("--max_depth", type=int, default=8)
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent
    repo_root = project_dir.parent
    df = pd.read_csv(project_dir / "heart_disease_preprocessing" / "heart_clean.csv")

    X = df.drop(columns=["target"])
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    active_run_id = os.getenv("MLFLOW_RUN_ID")
    if active_run_id:
        run_ctx = mlflow.start_run(run_id=active_run_id)
    else:
        mlflow.set_experiment("SML_CI_Pipeline")
        run_ctx = mlflow.start_run(run_name="ci_retrain_rf")

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=args.n_estimators,
                    max_depth=args.max_depth,
                    random_state=42,
                ),
            ),
        ]
    )

    with run_ctx as run:
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        mlflow.log_params({"n_estimators": args.n_estimators, "max_depth": args.max_depth})
        mlflow.log_metrics(
            {
                "accuracy": float(accuracy_score(y_test, y_pred)),
                "precision_weighted": float(precision_score(y_test, y_pred, average="weighted")),
                "recall_weighted": float(recall_score(y_test, y_pred, average="weighted")),
                "f1_weighted": float(f1_score(y_test, y_pred, average="weighted")),
            }
        )

        signature = infer_signature(X_train, pipeline.predict(X_train))
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
            signature=signature,
            input_example=X_train.iloc[:2],
        )

        export_dir = repo_root / "model_artifact"
        if export_dir.exists():
            shutil.rmtree(export_dir)
        mlflow.sklearn.save_model(
            sk_model=pipeline,
            path=str(export_dir),
            signature=signature,
            input_example=X_train.iloc[:2],
        )

        (repo_root / "run_id.txt").write_text(run.info.run_id, encoding="utf-8")
        print(f"CI Run ID: {run.info.run_id}")


if __name__ == "__main__":
    main()
