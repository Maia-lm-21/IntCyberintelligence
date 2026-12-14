"""Stage 4: Machine Learning Modeling, Operational Evaluation, and Interpretability."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def train_and_evaluate(data: dict, random_state: int = 42) -> tuple[dict, pd.DataFrame, dict]:
    """Trains two distinct classifiers and evaluates operational cost metrics."""
    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=random_state
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=150,
            max_depth=18,
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_state,
        ),
    }

    results = []
    trained_models = {}
    predictions = {}

    for name, model in models.items():
        model.fit(data["X_train"], data["y_train"])
        trained_models[name] = model

        y_pred = model.predict(data["X_test"])
        y_prob = model.predict_proba(data["X_test"])[:, 1]
        predictions[name] = {"y_pred": y_pred, "y_prob": y_prob}

        tn, fp, fn, tp = confusion_matrix(data["y_test"], y_pred).ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

        results.append({
            "Model": name,
            "Accuracy": round(accuracy_score(data["y_test"], y_pred), 4),
            "Precision": round(precision_score(data["y_test"], y_pred), 4),
            "Recall": round(recall_score(data["y_test"], y_pred), 4),
            "F1_Score": round(f1_score(data["y_test"], y_pred), 4),
            "ROC_AUC": round(roc_auc_score(data["y_test"], y_prob), 4),
            "FPR (Alert Fatigue)": round(fpr, 4),
        })

    metrics_df = pd.DataFrame(results)
    return trained_models, metrics_df, predictions


def get_top_features(model, feature_names: list[str], top_n: int = 10) -> pd.DataFrame:
    """Extracts feature importances or absolute coefficients for model interpretability."""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
    else:
        return pd.DataFrame()

    df_imp = pd.DataFrame({"Feature": feature_names, "Importance": importances})
    return df_imp.sort_values(by="Importance", ascending=False).head(top_n).reset_index(drop=True)
