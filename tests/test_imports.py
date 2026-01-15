#!/usr/bin/env python3
"""Test all imports to detect any issues"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def test_imports():
    """Test that all modules import correctly."""
    print("\n" + "="*70)
    print("COMPREHENSIVE IMPORT TEST")
    print("="*70 + "\n")
    
    issues = []
    
    tests = [
        ("utils", "VideoReader"),
        ("utils", "FramePreprocessor"),
        ("core.optical_flow", "OpticalFlowComputer"),
        ("core.crowd_motion", "CrowdMotionAnalyzer"),
        ("core.crowd_density", "CrowdDensityEstimator"),
        ("core.anomaly_detection", "TemporalAnomalyDetector"),
        ("utils", "RiskClassifier"),
        ("utils", "AlertLogger"),
        ("main", "PublicSafetyMonitoringSystem"),
        ("addons.motion_texture", "MotionTextureAnalyzer"),
        ("addons.direction_dominance", "DirectionDominanceAnalyzer"),
        ("addons.sustained_condition", "SustainedConditionTimer"),
        ("addons.multi_metric_agreement", "MultiMetricAgreement"),
        ("addons.historical_percentile", "HistoricalPercentileTracker"),
        ("addons.zonal_risk", "ZoneRiskTracker"),
        ("addons.sudden_reversal", "SuddenReversalDetector"),
        ("addons.rolling_baseline", "RollingBaselineTracker"),
        ("addons.performance_metrics", "PerformanceTracker"),
    ]
    
    for module_name, class_name in tests:
        try:
            module = __import__(module_name, fromlist=[class_name])
            cls = getattr(module, class_name)
            print(f"✓ {module_name}.{class_name}")
        except ImportError as e:
            print(f"✗ {module_name}.{class_name}: ImportError: {e}")
            issues.append((f"{module_name}.{class_name}", f"ImportError: {e}"))
        except AttributeError as e:
            print(f"✗ {module_name}.{class_name}: AttributeError: {e}")
            issues.append((f"{module_name}.{class_name}", f"AttributeError: {e}"))
        except Exception as e:
            print(f"✗ {module_name}.{class_name}: {type(e).__name__}: {e}")
            issues.append((f"{module_name}.{class_name}", f"{type(e).__name__}: {e}"))
    
    print("\n" + "="*70)
    if issues:
        print(f"ISSUES FOUND: {len(issues)}")
        print("="*70)
        for module, error in issues:
            print(f"\n{module}:")
            print(f"  {error}")
        return False
    else:
        print("✓ ALL MODULES IMPORTED SUCCESSFULLY - NO ISSUES")
        print("="*70)
        return True


if __name__ == "__main__":
    success = test_imports()
    sys.exit(0 if success else 1)
