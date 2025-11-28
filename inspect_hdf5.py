
import h5py
import pandas as pd
import os
from pathlib import Path

def inspect_hdf5_structure():
    # Find a sample HDF5 file
    data_dir = Path("data/reports")
    h5_files = list(data_dir.rglob("*.h5"))
    
    if not h5_files:
        print("No HDF5 files found.")
        return

    sample_file = h5_files[0]
    print(f"Inspecting file: {sample_file}")

    try:
        print(f"Opening {sample_file}...", flush=True)
        with h5py.File(sample_file, 'r') as f:
            print(f"Root keys: {list(f.keys())}", flush=True)
            
            if 'clinical' in f:
                grp = f['clinical']
                print(f"Keys in 'clinical': {list(grp.keys())}", flush=True)
                
                for key in grp.keys():
                    obj = grp[key]
                    print(f"\nChecking {key}: {type(obj)}", flush=True)
                    if isinstance(obj, h5py.Dataset):
                        print(f"  Shape: {obj.shape}", flush=True)
                        print(f"  Dtype: {obj.dtype}", flush=True)
                        try:
                            # Extract the single element
                            data = obj[0]
                            print(f"  Value Type: {type(data)}", flush=True)
                            if isinstance(data, bytes):
                                try:
                                    # Try decoding as utf-8
                                    text = data.decode('utf-8')
                                    print(f"  Decoded Text (first 200 chars): {text[:200]}...", flush=True)
                                except:
                                    print(f"  Raw Bytes (first 50): {data[:50]}", flush=True)
                            else:
                                print(f"  Value: {str(data)[:200]}...", flush=True)
                        except Exception as e:
                            print(f"  Error reading value: {e}", flush=True)
    except Exception as e:
        print(f"Error: {e}", flush=True)

if __name__ == "__main__":
    inspect_hdf5_structure()
