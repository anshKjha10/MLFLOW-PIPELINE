import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle
import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from mlflow.models import infer_signature
import os
import shutil  # ✅ to remove old artifact folders
from pathlib import Path

from sklearn.model_selection import train_test_split, GridSearchCV
import mlflow
from urllib.parse import urlparse


# Set MLflow tracking to DagsHub (URI is not secret). Credentials must come from environment.
os.environ['MLFLOW_TRACKING_URI'] = os.getenv('MLFLOW_TRACKING_URI', "https://dagshub.com/anshkjha10/ML-Pipeline.mlflow")
_mlflow_user = os.getenv('MLFLOW_TRACKING_USERNAME')
_mlflow_pass = os.getenv('MLFLOW_TRACKING_PASSWORD')
if _mlflow_user and _mlflow_pass:
    os.environ['MLFLOW_TRACKING_USERNAME'] = _mlflow_user
    os.environ['MLFLOW_TRACKING_PASSWORD'] = _mlflow_pass
else:
    print("Warning: MLFLOW_TRACKING_USERNAME/PASSWORD not set; remote logging may fail.")


def hyperparameter_tuning(X_train, y_train, param_grid):
    rf = RandomForestClassifier()
    grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=3, n_jobs=-1, verbose=2)
    grid_search.fit(X_train, y_train)
    return grid_search


# Load the params from params.yaml (robust to CWD)
_ROOT = Path(__file__).resolve().parents[1]
with open(_ROOT / "params.yaml", "r", encoding="utf-8") as f:
    params = yaml.safe_load(f)["train"]


def train(data_path, model_path, random_state, n_estimators, max_depth):
    data = pd.read_csv(data_path)
    X = data.drop(columns=['Outcome'], axis=1)
    y = data['Outcome']

    mlflow.set_tracking_uri("https://dagshub.com/anshkjha10/ML-Pipeline.mlflow")

    # start the mlflow run
    with mlflow.start_run():
        # split the dataset
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=random_state
        )
        signature = infer_signature(X_train, y_train)

        # Define hyperparameter grid
        param_grid = {
            'n_estimators': [50, 100],
            'max_depth': [None, 5, 10],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2]
        }
        grid_search = hyperparameter_tuning(X_train, y_train, param_grid)

        # best model
        best_model = grid_search.best_estimator_

        # evaluate
        y_pred = best_model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"Accuracy: {accuracy}")

        # log metrics & params
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_params(grid_search.best_params_)

        # log confusion matrix & classification report as artifacts
        cm = confusion_matrix(y_test, y_pred)
        cr = classification_report(y_test, y_pred)

        mlflow.log_text(str(cm), "confusion_matrix.txt")
        mlflow.log_text(cr, "classification_report.txt")

        # ✅ save + log model as artifact (works with DagsHub)
        local_model_path = "model_artifact"
        if os.path.exists(local_model_path):
            shutil.rmtree(local_model_path)  # ✅ clear previous model folder

        mlflow.sklearn.save_model(
            sk_model=best_model,
            path=local_model_path,
            signature=signature
        )
        mlflow.log_artifacts(local_model_path, artifact_path="model")

        # save locally too
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        with open(model_path, "wb") as f:
            pickle.dump(best_model, f)

        print(f"Model saved to {model_path}")


if __name__ == "__main__":
    train(
        params['data'],
        params['model'],
        params['random_state'],
        params['n_estimators'],
        params['max_depth']
    )
