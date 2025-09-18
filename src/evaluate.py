import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle
import yaml
from sklearn.metrics import accuracy_score
import os
from urllib.parse import urlparse
import mlflow

os.environ['MLFLOW_TRACKING_URI'] = "https://dagshub.com/anshkjha10/ML-Pipeline.mlflow"
os.environ['MLFLOW_TRACKING_USERNAME'] = "anshkjha10"
os.environ['MLFLOW_TRACKING_PASSWORD'] = "5e81456a05f38239b0a205dae47655108fddff03"

params = yaml.safe_load(open("params.yaml"))["train"]

def evaluate(data_path, model_path):
    data = pd.read_csv(data_path)
    X = data.drop(columns=['Outcome'])
    y = data['Outcome']

    mlflow.set_tracking_uri("https://dagshub.com/anshkjha10/ML-Pipeline.mlflow")

    # load the model
    model = pickle.load(open(model_path, 'rb'))

    predictions = model.predict(X)
    accuracy = accuracy_score(y, predictions)

    # log metrics to mlflow
    mlflow.log_metric("accuracy", accuracy)
    print("Model accuracy:", accuracy)

if __name__ == "__main__":
    evaluate(params["data"], params["model"])