
import sys
import os
from pathlib import Path
import pandas as pd

# Add src to path
sys.path.append(os.getcwd())

from src.data_loaders.local_data_loader import LocalDataLoader

def inspect_data():
    loader = LocalDataLoader("data")
    
    print("Loading drug data...")
    drug_data = loader.load_drug_data()
    for key, df in drug_data.items():
        print(f"\nDataset: {key}")
        print(f"Columns: {list(df.columns)}")
        print(f"Shape: {df.shape}")
        if not df.empty:
            print(f"First row: {df.iloc[0].to_dict()}")

    print("\nLoading biomarker data...")
    biomarker_data = loader.load_biomarker_data()
    for key, df in biomarker_data.items():
        print(f"\nDataset: {key}")
        print(f"Columns: {list(df.columns)}")
        print(f"Shape: {df.shape}")
        if not df.empty:
            print(f"First row: {df.iloc[0].to_dict()}")

if __name__ == "__main__":
    inspect_data()
