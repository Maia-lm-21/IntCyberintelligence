"""Stage 2 & Stage 4: EDA and Model Interpretability Visualization Module."""

import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_auc_score, roc_curve

sns.set_theme(style="whitegrid", context="notebook")


def generate_eda_plots(clean_df: pd.DataFrame, config: dict, output_dir: str = "outputs/plots"):
    """Generates EDA plots: clean class distributions and correlation heatmap."""
    os.makedirs(output_dir, exist_ok=True)
    domain = config["domain_name"]
    target_col = config["target_col"]

    # 1. Primary Class Distribution (Grouped Categories vs Binary Target)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Group high-cardinality labels (e.g., ADWARE_DOWGIN -> ADWARE) so the chart stays readable
    raw_series = clean_df[target_col].astype(str).str.strip()
    if raw_series.nunique() > 12:
        grouped_series = raw_series.str.split("_").str[0].str.upper()
        left_title = f"[{domain.upper()}] Malware Category Distribution (Grouped)"
    else:
        grouped_series = raw_series
        left_title = f"[{domain.upper()}] Raw Class Distribution ({target_col})"

    cat_counts = grouped_series.value_counts()
    sns.barplot(
        x=cat_counts.values,
        y=cat_counts.index,
        ax=axes[0],
        palette="viridis",
        hue=cat_counts.index,
        legend=False,
    )
    axes[0].set_title(left_title)
    axes[0].set_xlabel("Flow Count")
    axes[0].set_ylabel("Category")
    axes[0].set_xlim(0, cat_counts.max() * 1.18)
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%d", padding=4, fontsize=9)

    # Binary Target Distribution
    mapping = config["binary_mapping"]
    if "default_positive_label" in config:
        binary_series = clean_df[target_col].map(
            lambda v: mapping.get(str(v).strip(), config["default_positive_label"])
        )
    else:
        binary_series = clean_df[target_col].map(mapping)

    bin_labels = binary_series.map({0: config["class_names"][0], 1: config["class_names"][1]})
    bin_counts = bin_labels.value_counts()
    sns.barplot(
        x=bin_counts.index,
        y=bin_counts.values,
        ax=axes[1],
        palette="magma",
        hue=bin_counts.index,
        legend=False,
    )
    axes[1].set_title(f"[{domain.upper()}] Binary Target Distribution")
    axes[1].set_xlabel("Binary Class")
    axes[1].set_ylabel("Flow Count")
    axes[1].set_ylim(0, bin_counts.max() * 1.12)
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%d", padding=3, fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{domain}_eda_class_distribution.png"), dpi=300)
    plt.close()

    # 2. Secondary Target Breakdown (if applicable, e.g., Label.1 in Darknet)
    sec_col = config.get("secondary_target_col")
    if sec_col and sec_col in clean_df.columns:
        plt.figure(figsize=(10, 5))
        sec_counts = clean_df[sec_col].value_counts()
        ax = sns.barplot(x=sec_counts.index, y=sec_counts.values, palette="crest", hue=sec_counts.index, legend=False)
        ax.set_title(f"[{domain.upper()}] Application / Activity Distribution ({sec_col})")
        ax.set_xlabel("Activity Type")
        ax.set_ylabel("Flow Count")
        plt.xticks(rotation=30, ha="right")
        for container in ax.containers:
            ax.bar_label(container, fmt="%d", padding=3, fontsize=9)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{domain}_eda_activity_distribution.png"), dpi=300)
        plt.close()

    # 3. Correlation Heatmap (Top 15 highest-variance numerical features)
    drop_cols = [c for c in config["leakage_cols"] + [target_col] if c in clean_df.columns]
    num_df = clean_df.drop(columns=drop_cols).select_dtypes(include=[np.number])
    top_var_cols = num_df.var().sort_values(ascending=False).head(15).index
    corr_matrix = num_df[top_var_cols].corr()

    plt.figure(figsize=(11, 9))
    sns.heatmap(corr_matrix, cmap="coolwarm", center=0, annot=False, linewidths=0.5)
    plt.title(f"[{domain.upper()}] Feature Correlation Heatmap (Top 15 High-Variance Features)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{domain}_eda_correlation_heatmap.png"), dpi=300)
    plt.close()


def generate_interpretability_plots(
    data: dict,
    models: dict,
    predictions: dict,
    top_feats_df: pd.DataFrame,
    config: dict,
    output_dir: str = "outputs/plots",
):
    """Generates model evaluation & interpretability plots: Confusion Matrices, ROC Curves, and Feature Importance."""
    os.makedirs(output_dir, exist_ok=True)
    domain = config["domain_name"]
    class_names = config["class_names"]

    # 1. Side-by-Side Confusion Matrices
    fig, axes = plt.subplots(1, len(models), figsize=(12, 5))
    if len(models) == 1:
        axes = [axes]

    for ax, (name, preds) in zip(axes, predictions.items()):
        cm = confusion_matrix(data["y_test"], preds["y_pred"])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title(f"[{domain.upper()}] Confusion Matrix - {name}")
        ax.grid(False)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{domain}_eval_confusion_matrices.png"), dpi=300)
    plt.close()

    # 2. ROC Curve Comparison
    plt.figure(figsize=(8, 6))
    for name, preds in predictions.items():
        fpr, tpr, _ = roc_curve(data["y_test"], preds["y_prob"])
        auc_val = roc_auc_score(data["y_test"], preds["y_prob"])
        plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc_val:.4f})")

    plt.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1)
    plt.xlabel("False Positive Rate (Alert Fatigue)")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title(f"[{domain.upper()}] ROC Curve Comparison")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{domain}_eval_roc_curves.png"), dpi=300)
    plt.close()

    # 3. Top Feature Importance Barplot (Random Forest)
    if not top_feats_df.empty:
        plt.figure(figsize=(10, 6))
        ax = sns.barplot(
            data=top_feats_df,
            x="Importance",
            y="Feature",
            palette="viridis",
            hue="Feature",
            legend=False,
        )
        ax.set_title(f"[{domain.upper()}] Top {len(top_feats_df)} Most Important Features (Random Forest)")
        ax.set_xlabel("Gini Importance")
        ax.set_ylabel("Network Flow Feature")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{domain}_interpretability_feature_importance.png"), dpi=300)
        plt.close()
