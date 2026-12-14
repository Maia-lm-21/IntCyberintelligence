"""Unified entry point for the End-to-End Cyber Intelligence Pipeline."""

import argparse
import os
from configs.andmal_config import ANDMAL_CONFIG
from configs.darknet_config import DARKNET_CONFIG
from src.features import prepare_features
from src.intel_producer import generate_stix_bundle, save_stix_bundle
from src.loader import load_domain_data
from src.models import get_top_features, train_and_evaluate
from src.preprocessor import clean_cicflow_dataset
from src.visualizer import generate_eda_plots, generate_interpretability_plots

CONFIGS = {
    "darknet": DARKNET_CONFIG,
    "andmal": ANDMAL_CONFIG,
}


def run_pipeline(domain: str):
    config = CONFIGS[domain]
    print(f"=== Running Cyber Intelligence Pipeline for domain: {domain.upper()} ===")

    # Stage 2: Collection, Cleaning & EDA
    raw_df = load_domain_data(config)
    clean_df, audit = clean_cicflow_dataset(raw_df, config["target_col"])
    print("Data cleaning audit:", audit)

    plots_dir = "outputs/plots"
    generate_eda_plots(clean_df, config, output_dir=plots_dir)
    print(f"EDA plots saved to '{plots_dir}/'.")

    # Stage 3: Feature Preparation & Stratified Split
    data = prepare_features(clean_df, config, random_state=42)
    print(f"Train: {data['X_train'].shape}, Val: {data['X_val'].shape}, Test: {data['X_test'].shape}")

    # Stage 4: ML Modeling, Evaluation & Interpretability
    models, metrics_df, predictions = train_and_evaluate(data, random_state=42)
    print("\nTest Set Evaluation Metrics:")
    print(metrics_df.to_string(index=False))

    best_model = models["RandomForest"]
    top_feats = get_top_features(best_model, data["feature_names"], top_n=10)
    print("\nTop 10 Features (Random Forest):")
    print(top_feats.to_string(index=False))

    generate_interpretability_plots(data, models, predictions, top_feats, config, output_dir=plots_dir)
    print(f"Evaluation and interpretability plots saved to '{plots_dir}/'.")

    # Stage 5: Intelligence Production (STIX 2.1)
    y_prob_test = predictions["RandomForest"]["y_prob"]
    bundle = generate_stix_bundle(y_prob_test, data["meta_test"], config, max_alerts=5)
    os.makedirs("outputs", exist_ok=True)
    out_file = f"outputs/{domain}_stix_alerts.json"
    save_stix_bundle(bundle, out_file)
    print(f"\nGenerated {len(bundle['objects'])} STIX 2.1 indicators in '{out_file}'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="End-to-End Cyber Intelligence Pipeline")
    parser.add_argument("--domain", choices=["darknet", "andmal"], default="darknet")
    args = parser.parse_args()
    run_pipeline(args.domain)
