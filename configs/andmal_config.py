"""Domain-specific configuration for CICAndMal2017."""

ANDMAL_CONFIG = {
    "domain_name": "andmal",
    "consumer": "Mobile Security Analyst / Incident Responder (MDM/EDR)",
    "intelligence_level": "Tactical / Operational",
    "data_path": "data/CICAndMal2017/",  # Root directory with Adware, Ransomware, Benign subfolders
    "target_col": "Label",
    "secondary_target_col": None,
    # Binary mapping (Benign = 0, any malware family = 1)
    "binary_mapping": {
        "BENIGN": 0,
        "Benign": 0,
    },
    "default_positive_label": 1,  # Any class outside binary_mapping is treated as Malware (1)
    "class_names": ["Benign", "Malware"],
    # Same CICFlowMeter identifier columns that leak lab device IPs
    "leakage_cols": [
        "Flow ID",
        "Src IP",
        "Source IP",
        "Dst IP",
        "Destination IP",
        "Src Port",
        "Source Port",
        "Timestamp",
    ],
    # MITRE ATT&CK for Mobile mapping
    "mitre_mapping": {
        "Malware": {
            "tactic": "Command and Control (TA0037)",
            "technique_id": "T1437",
            "technique_name": "Application Layer Protocol",
        }
    },
    "confidence_threshold": 0.80,
}
