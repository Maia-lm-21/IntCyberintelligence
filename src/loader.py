"""Stage 2 (Part A): Domain-adapted data ingestion."""

import glob
import os
import pandas as pd


def load_domain_data(config: dict) -> pd.DataFrame:
    """Loads the dataset according to the domain directory/file structure."""
    domain = config["domain_name"]
    path = config["data_path"]

    if domain == "darknet":
        df = pd.read_csv(path, low_memory=False)
        df.columns = df.columns.str.strip()
        if config.get("secondary_target_col") in df.columns:
            sec = config["secondary_target_col"]
            df[sec] = df[sec].astype(str).str.strip().str.title()
        return df

    elif domain == "andmal":
        # CICAndMal2017 is distributed across multiple CSVs inside category subfolders
        csv_files = glob.glob(os.path.join(path, "**", "*.csv"), recursive=True)
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {path}")

        frames = []
        for f in csv_files:
            temp = pd.read_csv(f, low_memory=False)
            temp.columns = temp.columns.str.strip()
            # If the CSV lacks an explicit Label column, extract it from the parent folder name
            if "Label" not in temp.columns:
                category = os.path.basename(os.path.dirname(f))
                temp["Label"] = category
            frames.append(temp)

        return pd.concat(frames, ignore_index=True)

    else:
        raise ValueError(f"Unsupported domain: {domain}")
