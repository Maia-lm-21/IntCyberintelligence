"""Domain-specific configuration for CIC-Darknet2020."""

DARKNET_CONFIG = {
    "domain_name": "darknet",
    "consumer": "SOC Analyst (Tier 1/2) / Threat Hunter",
    "intelligence_level": "Tactical / Operational",
    "data_path": "Darknet.CSV",
    "target_col": "Label",
    "secondary_target_col": "Label.1",
    # Standard binary mapping (Tor + VPN = Darknet; Non-Tor + NonVPN = Non-Darknet)
    "binary_mapping": {
        "Tor": 1,
        "VPN": 1,
        "Non-Tor": 0,
        "NonVPN": 0,
    },
    "class_names": ["Non-Darknet", "Darknet"],
    # Identifier columns causing Data Leakage (UNB lab environment memorization)
    "leakage_cols": [
        "Flow ID",
        "Src IP",
        "Dst IP",
        "Src Port",
        "Timestamp",
        "Label.1",
    ],
    # MITRE ATT&CK Enterprise mapping
    "mitre_mapping": {
        "Tor": {
            "tactic": "Command and Control (TA0011)",
            "technique_id": "T1090.003",
            "technique_name": "Proxy: Multi-hop Proxy",
        },
        "VPN": {
            "tactic": "Command and Control (TA0011)",
            "technique_id": "T1572",
            "technique_name": "Protocol Tunneling",
        },
    },
    "confidence_threshold": 0.85,
}
