"""
Day-1 Deliverable: Sample Alert Logs Generator
===============================================

This script generates sample alert logs in the exact format required by
the hackathon specification, demonstrating the structured reasoning output.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.risk_reasoning import RiskReasoningEngine, RiskLevel, RiskDecision, SignalContribution
from utils import AlertLogger
from datetime import datetime
import json


def _format_time(seconds: float) -> str:
    """Format seconds as MM:SS.s"""
    minutes = int(seconds // 60)
    secs = seconds % 60
    return f"{minutes:02d}:{secs:04.1f}"


def generate_sample_alerts():
    """Generate sample alert logs showing the structured output format."""
    
    print("=" * 60)
    print("ALERT LOGS")
    print("=" * 60)
    print()
    
    # Create sample decisions that match the hackathon format
    sample_decisions = [
        RiskDecision(
            frame_number=1275,
            timestamp_sec=42.5,
            time_formatted=_format_time(42.5),
            risk_score=45,
            risk_level=RiskLevel.MEDIUM,
            confidence=0.72,
            primary_cause="Density increasing above baseline",
            supporting_factors=[
                "Moderate motion speed detected",
                "Multiple signals corroborating"
            ],
            signal_contributions=[
                SignalContribution(signal_name="density_change", raw_value=0.12, normalized_value=0.48, weight=0.25, contribution=12.0, description="Density change rate"),
                SignalContribution(signal_name="motion_speed", raw_value=3.2, normalized_value=0.35, weight=0.25, contribution=8.75, description="Motion speed"),
                SignalContribution(signal_name="directional_chaos", raw_value=0.25, normalized_value=0.25, weight=0.20, contribution=5.0, description="Directional chaos"),
                SignalContribution(signal_name="persistence", raw_value=5, normalized_value=0.5, weight=0.15, contribution=7.5, description="Anomaly persistence"),
                SignalContribution(signal_name="spread", raw_value=0.3, normalized_value=0.3, weight=0.15, contribution=4.5, description="Affected area spread"),
            ],
            is_escalation=True,
            is_de_escalation=False,
            consecutive_frames=1,
            stability_note="Emerging MEDIUM",
            suppression_applied=False,
            suppression_reason=None
        ),
        RiskDecision(
            frame_number=3069,
            timestamp_sec=102.3,
            time_formatted=_format_time(102.3),
            risk_score=78,
            risk_level=RiskLevel.HIGH,
            confidence=0.87,
            primary_cause="Rapid crowd acceleration detected",
            supporting_factors=[
                "Density increase over threshold",
                "Directional instability detected",
                "Anomaly persisting across frames"
            ],
            signal_contributions=[
                SignalContribution(signal_name="density_change", raw_value=0.18, normalized_value=0.72, weight=0.25, contribution=18.0, description="Density change rate"),
                SignalContribution(signal_name="motion_speed", raw_value=5.8, normalized_value=0.65, weight=0.25, contribution=16.25, description="Motion speed"),
                SignalContribution(signal_name="directional_chaos", raw_value=0.55, normalized_value=0.55, weight=0.20, contribution=11.0, description="Directional chaos"),
                SignalContribution(signal_name="persistence", raw_value=12, normalized_value=1.0, weight=0.15, contribution=15.0, description="Anomaly persistence"),
                SignalContribution(signal_name="spread", raw_value=0.6, normalized_value=0.6, weight=0.15, contribution=9.0, description="Affected area spread"),
            ],
            is_escalation=True,
            is_de_escalation=False,
            consecutive_frames=5,
            stability_note="Confirmed HIGH",
            suppression_applied=False,
            suppression_reason=None
        ),
        RiskDecision(
            frame_number=3771,
            timestamp_sec=125.7,
            time_formatted=_format_time(125.7),
            risk_score=35,
            risk_level=RiskLevel.MEDIUM,
            confidence=0.58,
            primary_cause="Motion normalizing but still elevated",
            supporting_factors=[
                "Density returning to baseline",
                "Cooldown period active"
            ],
            signal_contributions=[
                SignalContribution(signal_name="density_change", raw_value=0.05, normalized_value=0.2, weight=0.25, contribution=5.0, description="Density change rate"),
                SignalContribution(signal_name="motion_speed", raw_value=2.8, normalized_value=0.31, weight=0.25, contribution=7.75, description="Motion speed"),
                SignalContribution(signal_name="directional_chaos", raw_value=0.2, normalized_value=0.2, weight=0.20, contribution=4.0, description="Directional chaos"),
                SignalContribution(signal_name="persistence", raw_value=8, normalized_value=0.8, weight=0.15, contribution=12.0, description="Anomaly persistence"),
                SignalContribution(signal_name="spread", raw_value=0.25, normalized_value=0.25, weight=0.15, contribution=3.75, description="Affected area spread"),
            ],
            is_escalation=False,
            is_de_escalation=True,
            consecutive_frames=2,
            stability_note="De-escalating from HIGH",
            suppression_applied=False,
            suppression_reason=None
        )
    ]
    
    # Print structured format to terminal
    print("STRUCTURED ALERT FORMAT:")
    print("-" * 60)
    for decision in sample_decisions:
        _print_structured_decision(decision)
        print("-" * 60)
    
    # Write to sample output files
    _write_sample_logs(sample_decisions)
    
    print()
    print("=" * 60)
    print("✓ Sample logs written to outputs/sample_alerts.json")
    print("✓ Sample logs written to outputs/sample_alerts.log")
    print("=" * 60)


def _print_structured_decision(decision: RiskDecision):
    """Print decision in the exact hackathon format."""
    print(f"Time: {decision.time_formatted}")
    print(f"Risk Score: {decision.risk_score}")
    print(f"Risk Level: {decision.risk_level.value}")
    print(f"Primary Cause: {decision.primary_cause}")
    print("Supporting Factors:")
    for factor in decision.supporting_factors:
        print(f"  - {factor}")
    print(f"Confidence: {decision.confidence:.2f}")
    
    # Signal breakdown (extra detail for judges)
    print("Signal Contributions:")
    for sig in decision.signal_contributions:
        print(f"  - {sig.signal_name}: {sig.normalized_value:.2f} (contribution: {sig.contribution:.2f})")


def _write_sample_logs(decisions):
    """Write sample logs in both text and JSON format."""
    import os
    
    # Ensure output directory exists
    os.makedirs("outputs", exist_ok=True)
    
    # Text format
    text_lines = []
    text_lines.append("=" * 60)
    text_lines.append("CROWD SAFETY MONITORING — ALERT LOG")
    text_lines.append("=" * 60)
    text_lines.append("")
    
    for decision in decisions:
        text_lines.append(f"[{decision.risk_level.value}] Frame {decision.frame_number}")
        text_lines.append(f"  Time: {decision.time_formatted}")
        text_lines.append(f"  Risk Score: {decision.risk_score}")
        text_lines.append(f"  Primary Cause: {decision.primary_cause}")
        text_lines.append("  Supporting Factors:")
        for factor in decision.supporting_factors:
            text_lines.append(f"    - {factor}")
        text_lines.append(f"  Confidence: {decision.confidence:.2f}")
        text_lines.append("")
    
    with open("outputs/sample_alerts.log", "w") as f:
        f.write("\n".join(text_lines))
    
    # JSON format
    json_data = {
        "session": "Alert Log",
        "generated": datetime.now().isoformat(),
        "format_version": "1.0",
        "day1_compliance": True,
        "structured_decisions": []
    }
    
    for decision in decisions:
        json_data["structured_decisions"].append({
            "time": decision.time_formatted,
            "frame": decision.frame_number,
            "risk_score": decision.risk_score,
            "risk_level": decision.risk_level.value,
            "primary_cause": decision.primary_cause,
            "supporting_factors": decision.supporting_factors,
            "confidence": decision.confidence,
            "signal_contributions": [
                {
                    "name": sig.signal_name,
                    "raw_value": sig.raw_value,
                    "normalized": sig.normalized_value,
                    "weighted_contribution": sig.contribution
                }
                for sig in decision.signal_contributions
            ],
            "suppression": {
                "applied": decision.suppression_applied,
                "reason": decision.suppression_reason
            },
            "temporal_context": {
                "is_escalation": decision.is_escalation,
                "is_de_escalation": decision.is_de_escalation,
                "consecutive_frames": decision.consecutive_frames,
                "stability_note": decision.stability_note
            }
        })
    
    with open("outputs/sample_alerts.json", "w") as f:
        json.dump(json_data, f, indent=2)


if __name__ == "__main__":
    generate_sample_alerts()
