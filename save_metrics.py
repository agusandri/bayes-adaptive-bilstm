# save_metrics.py
import os
import pandas as pd

def save_fold_metrics(output_dir, fold_num, metrics_dict):
    os.makedirs(output_dir, exist_ok=True)
    df = pd.DataFrame([metrics_dict])
    outfile = os.path.join(output_dir, f"fold_{fold_num}_metrics.csv")
    df.to_csv(outfile, index=False)
    return outfile
