import pandas as pd
import yaml
import sys

def preprocess(input_path, output_path):
    data = pd.read_csv(input_path)   # <-- raw dataset
    # do your cleaning/transformation here
    data.to_csv(output_path, index=False)   # <-- processed dataset

if __name__ == "__main__":
    params = yaml.safe_load(open("params.yaml"))["preprocess"]
    preprocess(params["input"], params["output"])

