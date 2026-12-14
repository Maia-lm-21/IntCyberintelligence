"""Stage 5: Intelligence Production and Dissemination (STIX 2.1 / JSON Alerts)."""

from datetime import datetime, timezone
import json
import uuid
import pandas as pd


def generate_stix_bundle(
    y_prob,
    meta_test: pd.DataFrame,
    config: dict,
    max_alerts: int = 10,
) -> dict:
    """Converts high-confidence detections into an actionable STIX 2.1 Bundle for SIEM/SOAR ingestion."""
    threshold = config["confidence_threshold"]
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    objects = []

    high_conf_indices = [i for i, p in enumerate(y_prob) if p >= threshold][:max_alerts]

    for idx in high_conf_indices:
        row = meta_test.iloc[idx]
        prob = float(y_prob[idx])
        raw_label = str(row.get(config["target_col"], "Unknown"))
        mitre = config["mitre_mapping"].get(
            raw_label, list(config["mitre_mapping"].values())[0]
        )

        indicator_id = f"indicator--{uuid.uuid4()}"
        dst_ip = row.get("Dst IP", "0.0.0.0")
        dst_port = int(row.get("Dst Port", 0))

        stix_indicator = {
            "type": "indicator",
            "spec_version": "2.1",
            "id": indicator_id,
            "created": now,
            "modified": now,
            "name": f"[{config['domain_name'].upper()}] Suspected {raw_label} Activity",
            "description": (
                f"Flow classified with {prob:.2%} confidence. "
                f"Target consumer: {config['consumer']}."
            ),
            "indicator_types": ["anomalous-activity"],
            "pattern": f"[network-traffic:dst_ref.value = '{dst_ip}' AND network-traffic:dst_port = {dst_port}]",
            "pattern_type": "stix",
            "valid_from": now,
            "confidence": int(round(prob * 100)),
            "x_mitre_tactic": mitre["tactic"],
            "x_mitre_technique_id": mitre["technique_id"],
            "x_mitre_technique_name": mitre["technique_name"],
            "x_activity_context": row.get("Label.1", "N/A"),
        }
        objects.append(stix_indicator)

    return {
        "type": "bundle",
        "id": f"bundle--{uuid.uuid4()}",
        "objects": objects,
    }


def save_stix_bundle(bundle: dict, output_path: str):
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2, ensure_ascii=False)
