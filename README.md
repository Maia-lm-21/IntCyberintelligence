# End-to-End Cyber Intelligence Pipeline

Modular architecture shared between **CIC-Darknet2020** and **CICAndMal2017**.

## How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Place `Darknet.CSV` in the project root (or update `data_path` in `configs/darknet_config.py`).
3. For Android Malware you need to create a folder called `data` with all the CSVs in the project root.
4. Run for Darknet: `python main.py --domain darknet`
5. Run for Android Malware: `python main.py --domain andmal`

## Generated Outputs
- `outputs/plots/`: High-resolution (300 DPI) EDA class distributions, correlation heatmaps, confusion matrices, ROC curves, and feature importance charts.
- `outputs/<domain>_stix_alerts.json`: STIX 2.1 intelligence bundle mapped to MITRE ATT&CK.
