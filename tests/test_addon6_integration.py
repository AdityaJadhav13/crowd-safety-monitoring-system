#!/usr/bin/env python3
"""
Integration test for ADD-ON 6: Zonal Risk Heatmap

Verifies that zone tracking integrates correctly with anomaly detection.
"""

import numpy as np
from core.anomaly_detection import TemporalAnomalyDetector
from core.crowd_motion import CrowdMotionMetrics
from core.crowd_density import CrowdDensityMetrics
from addons.zonal_risk import RiskLevel


def test_zonal_tracking_integration():
    """Test that zone tracker integrates with anomaly detector"""
    print("\n" + "="*70)
    print("ADD-ON 6 INTEGRATION TEST: Zonal Tracking with Anomaly Detection")
    print("="*70)
    
    fps = 30.0
    baseline_frames = 900
    
    # Create detector with zonal tracking enabled
    detector = TemporalAnomalyDetector(
        fps=fps,
        enable_zonal_tracking=True,
        frame_width=640,
        frame_height=480,
        zone_grid_rows=3,
        zone_grid_cols=3
    )
    
    print(f"\n[SETUP]")
    print(f"Zonal tracking: {detector.enable_zonal_tracking}")
    print(f"Zone grid: {detector.zone_tracker.grid_rows}x{detector.zone_tracker.grid_cols}")
    print(f"Zone size: {detector.zone_tracker.zone_width}x{detector.zone_tracker.zone_height}")
    
    # Generate baseline data
    np.random.seed(42)
    baseline_speeds = np.random.exponential(scale=0.5, size=baseline_frames)
    baseline_chaos = np.random.exponential(scale=0.3, size=baseline_frames)
    baseline_density = np.random.beta(2, 5, baseline_frames)
    
    print(f"\n[BASELINE PHASE] Feeding {baseline_frames} frames")
    
    # Feed baseline
    for i in range(baseline_frames):
        motion_metrics = CrowdMotionMetrics(
            frame_number=i,
            timestamp_sec=i / fps,
            flow_magnitude_mean=float(baseline_speeds[i]),
            flow_magnitude_std=0.1,
            flow_magnitude_max=float(baseline_speeds[i]) * 1.5,
            flow_angle_entropy=float(baseline_chaos[i]),
            flow_angle_std=0.5
        )
        detector.add_motion_metrics(motion_metrics)
        
        density_metrics = CrowdDensityMetrics(
            frame_number=i,
            timestamp_sec=i / fps,
            foreground_pixel_count=int(baseline_density[i] * 10000),
            foreground_ratio=float(baseline_density[i])
        )
        detector.add_density_metrics(density_metrics)
    
    print(f"✓ Baseline established: {detector.is_baseline_established}")
    
    # Create synthetic optical flow with zone-specific patterns
    print(f"\n[ZONE UPDATE TEST] Update zones from optical flow")
    
    flow = np.zeros((480, 640, 2), dtype=np.float32)
    
    # Zone 0 (top-left): High speed
    flow[0:160, 0:213, 0] = 8.0  # High horizontal speed
    flow[0:160, 0:213, 1] = 0.0
    
    # Zone 4 (center): Moderate speed, chaotic
    np.random.seed(123)
    flow[160:320, 213:426, 0] = np.random.uniform(-3, 3, (160, 213))
    flow[160:320, 213:426, 1] = np.random.uniform(-3, 3, (160, 213))
    
    # Zone 8 (bottom-right): Low speed
    flow[320:480, 426:640, 0] = 0.2
    flow[320:480, 426:640, 1] = 0.2
    
    risk_map = detector.update_zone_tracker_from_flow(
        flow, 
        frame_number=baseline_frames,
        timestamp_sec=baseline_frames / fps
    )
    
    assert risk_map is not None, "Risk map should be returned"
    print(f"✓ Risk map generated for frame {risk_map.frame_number}")
    print(f"  Grid: {risk_map.grid_rows}x{risk_map.grid_cols}")
    print(f"  Max risk: {risk_map.max_risk_score:.3f}")
    
    # Check zone metrics
    z0 = risk_map.zones[0]
    z4 = risk_map.zones[4]
    z8 = risk_map.zones[8]
    
    print(f"\n[ZONE METRICS]")
    print(f"  Zone 0: speed={z0.avg_speed:.2f}, chaos={z0.avg_chaos:.2f}, risk={z0.risk_score:.2f}")
    print(f"  Zone 4: speed={z4.avg_speed:.2f}, chaos={z4.avg_chaos:.2f}, risk={z4.risk_score:.2f}")
    print(f"  Zone 8: speed={z8.avg_speed:.2f}, chaos={z8.avg_chaos:.2f}, risk={z8.risk_score:.2f}")
    
    assert z0.avg_speed > 5.0, "Zone 0 should have high speed"
    assert z8.avg_speed < 1.0, "Zone 8 should have low speed"
    
    print(f"✓ Zone metrics computed correctly")
    
    # Update zones from density mask
    print(f"\n[DENSITY UPDATE TEST] Update zones from density mask")
    
    density_mask = np.zeros((480, 640), dtype=np.uint8)
    
    # Zone 0: High density (80%)
    zone0_mask = (np.random.rand(160, 213) < 0.8).astype(np.uint8) * 255
    density_mask[0:160, 0:213] = zone0_mask
    
    # Zone 4: Moderate density (40%)
    zone4_mask = (np.random.rand(160, 213) < 0.4).astype(np.uint8) * 255
    density_mask[160:320, 213:426] = zone4_mask
    
    # Zone 8: Low density (10%)
    zone8_mask = (np.random.rand(160, 214) < 0.1).astype(np.uint8) * 255
    density_mask[320:480, 426:640] = zone8_mask
    
    risk_map = detector.update_zone_tracker_from_density(
        density_mask,
        frame_number=baseline_frames + 1,
        timestamp_sec=(baseline_frames + 1) / fps
    )
    
    z0 = risk_map.zones[0]
    z4 = risk_map.zones[4]
    z8 = risk_map.zones[8]
    
    print(f"  Zone 0 density: {z0.avg_density:.2f}")
    print(f"  Zone 4 density: {z4.avg_density:.2f}")
    print(f"  Zone 8 density: {z8.avg_density:.2f}")
    
    assert abs(z0.avg_density - 0.8) < 0.1, "Zone 0 should have ~80% density"
    assert abs(z4.avg_density - 0.4) < 0.1, "Zone 4 should have ~40% density"
    assert abs(z8.avg_density - 0.1) < 0.1, "Zone 8 should have ~10% density"
    
    print(f"✓ Zone density updated correctly")
    
    # Test risk scoring
    print(f"\n[RISK SCORING TEST]")
    
    high_risk_zones = risk_map.get_high_risk_zones()
    print(f"High-risk zones: {len(high_risk_zones)}")
    
    for zone in high_risk_zones:
        print(f"  {zone}")
    
    # Zone 0 should be high risk (high density + high speed)
    assert z0.risk_level in [RiskLevel.HIGH, RiskLevel.CRITICAL], \
        "Zone 0 should be high/critical risk"
    
    print(f"✓ Risk scoring working correctly")
    
    # Test zone localization
    print(f"\n[LOCALIZATION TEST]")
    
    test_points = [
        ((50, 50), 0),      # Top-left
        ((320, 240), 4),    # Center
        ((600, 450), 8),    # Bottom-right
    ]
    
    for (x, y), expected_zone in test_points:
        zone_id = detector.zone_tracker.localize_anomaly(x, y)
        print(f"  Point ({x}, {y}) -> Zone {zone_id}")
        assert zone_id == expected_zone, f"Should localize to zone {expected_zone}"
    
    print(f"✓ Zone localization working")
    
    # Test getting risk map
    print(f"\n[RISK MAP RETRIEVAL]")
    
    current_map = detector.get_current_risk_map()
    assert current_map is not None, "Should return current risk map"
    assert current_map.frame_number == baseline_frames + 1, "Should be latest frame"
    
    print(f"✓ Risk map retrieval working")
    print(f"  Current map: Frame {current_map.frame_number}, Max risk: {current_map.max_risk_score:.3f}")
    
    print(f"\n✓ ADD-ON 6 Integration Test Passed")


def test_zonal_tracking_disabled():
    """Test that system works normally when zonal tracking disabled"""
    print("\n" + "="*70)
    print("ADD-ON 6 INTEGRATION TEST: Zonal Tracking Disabled (Backward Compat)")
    print("="*70)
    
    fps = 30.0
    
    # Create detector WITHOUT zonal tracking (default)
    detector = TemporalAnomalyDetector(fps=fps, enable_zonal_tracking=False)
    
    print(f"\n[SETUP]")
    print(f"Zonal tracking: {detector.enable_zonal_tracking}")
    print(f"Zone tracker exists: {hasattr(detector, 'zone_tracker')}")
    
    assert not detector.enable_zonal_tracking, "Zonal tracking should be disabled"
    
    # Try to update zones (should return None)
    flow = np.zeros((480, 640, 2), dtype=np.float32)
    risk_map = detector.update_zone_tracker_from_flow(flow, 0, 0.0)
    
    assert risk_map is None, "Should return None when zonal tracking disabled"
    
    current_map = detector.get_current_risk_map()
    assert current_map is None, "Should return None when zonal tracking disabled"
    
    print(f"✓ System works normally without zonal tracking")
    print(f"✓ Backward compatibility maintained")


if __name__ == "__main__":
    print("\n" + "="*70)
    print("ADD-ON 6: ZONAL RISK HEATMAP - INTEGRATION TESTS")
    print("="*70)
    
    try:
        test_zonal_tracking_integration()
        test_zonal_tracking_disabled()
        
        print("\n" + "="*70)
        print("✓ ALL ADD-ON 6 INTEGRATION TESTS PASSED")
        print("="*70)
        print("\nSUMMARY:")
        print("- Zone tracker integrates with anomaly detector")
        print("- Optical flow updates zone metrics correctly")
        print("- Density mask updates zone metrics correctly")
        print("- Risk scoring working for zones")
        print("- Zone localization functional")
        print("- Risk map retrieval working")
        print("- Backward compatible (works when disabled)")
        print("\nADD-ON 6 is ready for production use.")
        print("="*70 + "\n")
        
    except AssertionError as e:
        print(f"\n❌ TEST FAILED: {e}")
        raise
    except Exception as e:
        print(f"\n❌ UNEXPECTED ERROR: {e}")
        import traceback
        traceback.print_exc()
        raise
