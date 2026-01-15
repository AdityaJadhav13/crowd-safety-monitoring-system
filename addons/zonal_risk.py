#!/usr/bin/env python3
"""
ADD-ON 6: Zonal Risk Heatmap
=============================

Divides surveillance area into spatial zones and tracks risk levels per zone.
Enables localized anomaly detection and spatial risk visualization.

Constraints:
- NO machine learning
- NO person tracking
- Deterministic zone-based aggregation only
- Spatial grid division of frame

Philosophy:
-----------
Instead of treating the entire frame as one unit, divide it into zones.
Track crowd metrics per zone to:
1. Localize anomalies to specific areas
2. Identify high-risk zones requiring attention
3. Provide spatial context for decision-making

Example Use Cases:
------------------
- Stadium: Identify which seating section has congestion
- Theater: Detect bottleneck near specific exit
- Concert: Localize crowd surge to stage-left area
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
from enum import Enum
import numpy as np


class RiskLevel(Enum):
    """Risk classification for zones"""
    SAFE = "safe"           # Normal conditions
    ELEVATED = "elevated"   # Slightly concerning
    HIGH = "high"           # Requires attention
    CRITICAL = "critical"   # Immediate action needed


@dataclass
class ZoneMetrics:
    """
    Metrics for a single spatial zone.
    
    Aggregates crowd-level data within zone boundaries.
    NO individual person information.
    """
    zone_id: int
    row: int
    col: int
    
    # Spatial bounds
    x_min: int
    y_min: int
    x_max: int
    y_max: int
    
    # Aggregated metrics
    avg_density: float = 0.0        # Average foreground ratio in zone
    avg_speed: float = 0.0          # Average optical flow magnitude
    avg_chaos: float = 0.0          # Average directional entropy
    pixel_count: int = 0            # Number of foreground pixels
    
    # Risk assessment
    risk_score: float = 0.0         # Composite risk score [0, 1]
    risk_level: RiskLevel = RiskLevel.SAFE
    
    # Anomaly tracking
    has_anomaly: bool = False
    anomaly_types: List[str] = field(default_factory=list)
    
    def __repr__(self) -> str:
        return (
            f"Zone[{self.zone_id}]({self.row},{self.col}) | "
            f"Risk: {self.risk_level.value} ({self.risk_score:.2f}) | "
            f"Density: {self.avg_density:.2f}, Speed: {self.avg_speed:.2f}"
        )


@dataclass
class ZonalRiskMap:
    """
    Complete risk heatmap for frame.
    
    Contains all zones with their metrics and risk levels.
    """
    frame_number: int
    timestamp_sec: float
    
    zones: Dict[int, ZoneMetrics]  # zone_id -> metrics
    grid_rows: int
    grid_cols: int
    
    # Aggregate statistics
    max_risk_score: float = 0.0
    high_risk_zones: List[int] = field(default_factory=list)
    critical_zones: List[int] = field(default_factory=list)
    
    def get_zone(self, row: int, col: int) -> Optional[ZoneMetrics]:
        """Get zone by grid coordinates"""
        zone_id = row * self.grid_cols + col
        return self.zones.get(zone_id)
    
    def get_high_risk_zones(self) -> List[ZoneMetrics]:
        """Get all zones with high or critical risk"""
        return [
            zone for zone in self.zones.values()
            if zone.risk_level in [RiskLevel.HIGH, RiskLevel.CRITICAL]
        ]
    
    def __repr__(self) -> str:
        return (
            f"RiskMap[Frame {self.frame_number}] | "
            f"Grid: {self.grid_rows}x{self.grid_cols} | "
            f"Max Risk: {self.max_risk_score:.2f} | "
            f"High-Risk Zones: {len(self.high_risk_zones)}"
        )


class ZoneRiskTracker:
    """
    Tracks risk levels across spatial zones.
    
    Divides frame into grid and aggregates metrics per zone.
    Computes zone-level risk scores based on local crowd behavior.
    
    Grid Structure:
    ---------------
    Frame divided into rows × cols grid:
    
        +-------+-------+-------+
        | Z0    | Z1    | Z2    |  Row 0
        +-------+-------+-------+
        | Z3    | Z4    | Z5    |  Row 1
        +-------+-------+-------+
        | Z6    | Z7    | Z8    |  Row 2
        +-------+-------+-------+
          Col 0   Col 1   Col 2
    
    Zone ID = row * cols + col
    """
    
    def __init__(
        self,
        frame_width: int,
        frame_height: int,
        grid_rows: int = 3,
        grid_cols: int = 3,
        density_threshold: float = 0.6,
        speed_threshold: float = 5.0,
        chaos_threshold: float = 0.7
    ):
        """
        Initialize zone risk tracker.
        
        Args:
            frame_width: Frame width in pixels
            frame_height: Frame height in pixels
            grid_rows: Number of rows in zone grid
            grid_cols: Number of columns in zone grid
            density_threshold: Density above which zone is high-risk
            speed_threshold: Speed above which zone is high-risk
            chaos_threshold: Chaos above which zone is high-risk
        """
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        
        # Risk thresholds
        self.density_threshold = density_threshold
        self.speed_threshold = speed_threshold
        self.chaos_threshold = chaos_threshold
        
        # Zone dimensions
        self.zone_width = frame_width // grid_cols
        self.zone_height = frame_height // grid_rows
        
        # Create zone grid
        self.zones = self._create_zones()
        
        # Historical tracking
        self.risk_history: List[ZonalRiskMap] = []
    
    def _create_zones(self) -> Dict[int, ZoneMetrics]:
        """
        Create spatial zone grid.
        
        Returns:
            Dictionary mapping zone_id to ZoneMetrics
        """
        zones = {}
        
        for row in range(self.grid_rows):
            for col in range(self.grid_cols):
                zone_id = row * self.grid_cols + col
                
                # Calculate zone boundaries
                x_min = col * self.zone_width
                y_min = row * self.zone_height
                x_max = (col + 1) * self.zone_width if col < self.grid_cols - 1 else self.frame_width
                y_max = (row + 1) * self.zone_height if row < self.grid_rows - 1 else self.frame_height
                
                zones[zone_id] = ZoneMetrics(
                    zone_id=zone_id,
                    row=row,
                    col=col,
                    x_min=x_min,
                    y_min=y_min,
                    x_max=x_max,
                    y_max=y_max
                )
        
        return zones
    
    def update_from_optical_flow(
        self,
        flow: np.ndarray,
        frame_number: int,
        timestamp_sec: float
    ) -> ZonalRiskMap:
        """
        Update zone metrics from optical flow field.
        
        Args:
            flow: Optical flow array (H, W, 2) with (dx, dy) per pixel
            frame_number: Current frame number
            timestamp_sec: Current timestamp
        
        Returns:
            ZonalRiskMap with updated metrics
        """
        # Reset zones for this frame
        for zone in self.zones.values():
            zone.avg_speed = 0.0
            zone.avg_chaos = 0.0
            zone.pixel_count = 0
            zone.has_anomaly = False
            zone.anomaly_types = []
        
        # Aggregate flow metrics per zone
        for zone in self.zones.values():
            # Extract zone slice from flow
            zone_flow = flow[zone.y_min:zone.y_max, zone.x_min:zone.x_max]
            
            if zone_flow.size == 0:
                continue
            
            # Compute flow magnitudes (speed)
            flow_mag = np.sqrt(zone_flow[:, :, 0]**2 + zone_flow[:, :, 1]**2)
            
            # Filter out zero/low flow (background)
            motion_mask = flow_mag > 0.5
            if np.any(motion_mask):
                zone.avg_speed = float(np.mean(flow_mag[motion_mask]))
                zone.pixel_count = int(np.sum(motion_mask))
                
                # Compute directional chaos (standard deviation of angles)
                flow_angles = np.arctan2(zone_flow[:, :, 1], zone_flow[:, :, 0])
                flow_angles_motion = flow_angles[motion_mask]
                
                if len(flow_angles_motion) > 1:
                    # Use circular standard deviation as chaos measure
                    # Convert to unit circle, compute variance
                    mean_angle = np.arctan2(
                        np.mean(np.sin(flow_angles_motion)),
                        np.mean(np.cos(flow_angles_motion))
                    )
                    angular_diff = np.abs(flow_angles_motion - mean_angle)
                    # Normalize angular differences to [0, pi]
                    angular_diff = np.minimum(angular_diff, 2*np.pi - angular_diff)
                    # Normalize to [0, 1]
                    zone.avg_chaos = float(np.std(angular_diff) / np.pi)
        
        # Compute risk scores
        return self._compute_risk_map(frame_number, timestamp_sec)
    
    def update_from_density_mask(
        self,
        density_mask: np.ndarray,
        frame_number: int,
        timestamp_sec: float
    ) -> ZonalRiskMap:
        """
        Update zone metrics from foreground density mask.
        
        Args:
            density_mask: Binary foreground mask (H, W)
            frame_number: Current frame number
            timestamp_sec: Current timestamp
        
        Returns:
            ZonalRiskMap with updated density metrics
        """
        # Aggregate density per zone
        for zone in self.zones.values():
            # Extract zone slice from mask
            zone_mask = density_mask[zone.y_min:zone.y_max, zone.x_min:zone.x_max]
            
            if zone_mask.size == 0:
                zone.avg_density = 0.0
            else:
                # Compute average foreground ratio in zone
                # Assume mask is binary (0 or 255) or boolean
                if zone_mask.max() > 1:
                    # Mask is 0-255, normalize
                    zone.avg_density = float(np.sum(zone_mask > 0) / zone_mask.size)
                else:
                    # Mask is already 0-1
                    zone.avg_density = float(np.mean(zone_mask))
        
        # Compute risk scores (will be combined with motion metrics)
        return self._compute_risk_map(frame_number, timestamp_sec)
    
    def _compute_risk_map(
        self,
        frame_number: int,
        timestamp_sec: float
    ) -> ZonalRiskMap:
        """
        Compute risk scores and levels for all zones.
        
        Risk Score Calculation:
        -----------------------
        Weighted combination of normalized metrics:
        - Density: 40% weight
        - Speed: 35% weight
        - Chaos: 25% weight
        
        Each metric normalized to [0, 1] using thresholds.
        
        Risk Levels:
        ------------
        - SAFE: score < 0.4
        - ELEVATED: 0.4 <= score < 0.6
        - HIGH: 0.6 <= score < 0.8
        - CRITICAL: score >= 0.8
        """
        max_risk = 0.0
        high_risk_zones = []
        critical_zones = []
        
        for zone in self.zones.values():
            # Normalize metrics to [0, 1]
            density_norm = min(zone.avg_density / self.density_threshold, 1.0)
            speed_norm = min(zone.avg_speed / self.speed_threshold, 1.0)
            chaos_norm = min(zone.avg_chaos / self.chaos_threshold, 1.0)
            
            # Weighted risk score
            zone.risk_score = (
                0.40 * density_norm +
                0.35 * speed_norm +
                0.25 * chaos_norm
            )
            
            # Classify risk level
            if zone.risk_score >= 0.8:
                zone.risk_level = RiskLevel.CRITICAL
                critical_zones.append(zone.zone_id)
            elif zone.risk_score >= 0.6:
                zone.risk_level = RiskLevel.HIGH
                high_risk_zones.append(zone.zone_id)
            elif zone.risk_score >= 0.4:
                zone.risk_level = RiskLevel.ELEVATED
            else:
                zone.risk_level = RiskLevel.SAFE
            
            # Track maximum risk
            max_risk = max(max_risk, zone.risk_score)
        
        # Create risk map
        risk_map = ZonalRiskMap(
            frame_number=frame_number,
            timestamp_sec=timestamp_sec,
            zones={zid: zone for zid, zone in self.zones.items()},
            grid_rows=self.grid_rows,
            grid_cols=self.grid_cols,
            max_risk_score=max_risk,
            high_risk_zones=high_risk_zones,
            critical_zones=critical_zones
        )
        
        # Store in history
        self.risk_history.append(risk_map)
        
        return risk_map
    
    def mark_zone_anomaly(
        self,
        zone_id: int,
        anomaly_type: str
    ) -> None:
        """
        Mark a zone as having an anomaly.
        
        Args:
            zone_id: ID of zone with anomaly
            anomaly_type: Type of anomaly detected
        """
        if zone_id in self.zones:
            self.zones[zone_id].has_anomaly = True
            if anomaly_type not in self.zones[zone_id].anomaly_types:
                self.zones[zone_id].anomaly_types.append(anomaly_type)
    
    def localize_anomaly(
        self,
        x: int,
        y: int
    ) -> Optional[int]:
        """
        Find which zone contains the given point.
        
        Args:
            x: X coordinate in frame
            y: Y coordinate in frame
        
        Returns:
            Zone ID containing point, or None if out of bounds
        """
        # Compute zone coordinates
        col = x // self.zone_width
        row = y // self.zone_height
        
        if 0 <= row < self.grid_rows and 0 <= col < self.grid_cols:
            return row * self.grid_cols + col
        return None
    
    def get_risk_heatmap_array(self) -> np.ndarray:
        """
        Get risk scores as 2D array for visualization.
        
        Returns:
            Array of shape (grid_rows, grid_cols) with risk scores
        """
        heatmap = np.zeros((self.grid_rows, self.grid_cols))
        
        for zone in self.zones.values():
            heatmap[zone.row, zone.col] = zone.risk_score
        
        return heatmap
    
    def get_zone_summary(self) -> str:
        """
        Get text summary of current zone states.
        
        Returns:
            Multi-line string with zone statistics
        """
        lines = [f"\nZone Risk Summary ({self.grid_rows}x{self.grid_cols} grid):"]
        lines.append("=" * 60)
        
        # Count by risk level
        risk_counts = {level: 0 for level in RiskLevel}
        for zone in self.zones.values():
            risk_counts[zone.risk_level] += 1
        
        lines.append(f"SAFE: {risk_counts[RiskLevel.SAFE]} zones")
        lines.append(f"ELEVATED: {risk_counts[RiskLevel.ELEVATED]} zones")
        lines.append(f"HIGH: {risk_counts[RiskLevel.HIGH]} zones")
        lines.append(f"CRITICAL: {risk_counts[RiskLevel.CRITICAL]} zones")
        lines.append("")
        
        # Detail high-risk zones
        high_risk = [z for z in self.zones.values() 
                     if z.risk_level in [RiskLevel.HIGH, RiskLevel.CRITICAL]]
        
        if high_risk:
            lines.append("High-Risk Zones:")
            for zone in high_risk:
                lines.append(f"  {zone}")
        
        return "\n".join(lines)


# ============================================================================
# Unit Tests
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("ADD-ON 6: ZONAL RISK HEATMAP - VERIFICATION")
    print("="*70)
    
    # Test 1: Zone creation
    print("\n[TEST 1] Create zone grid")
    try:
        tracker = ZoneRiskTracker(
            frame_width=640,
            frame_height=480,
            grid_rows=3,
            grid_cols=3
        )
        
        print(f"  ✓ Tracker created")
        print(f"    Frame size: {tracker.frame_width}x{tracker.frame_height}")
        print(f"    Grid: {tracker.grid_rows}x{tracker.grid_cols}")
        print(f"    Zone size: {tracker.zone_width}x{tracker.zone_height}")
        print(f"    Total zones: {len(tracker.zones)}")
        
        assert len(tracker.zones) == 9, "Should have 9 zones (3x3)"
        
        # Check zone 0 (top-left)
        z0 = tracker.zones[0]
        assert z0.row == 0 and z0.col == 0, "Zone 0 should be at (0,0)"
        assert z0.x_min == 0 and z0.y_min == 0, "Zone 0 should start at origin"
        
        # Check zone 8 (bottom-right)
        z8 = tracker.zones[8]
        assert z8.row == 2 and z8.col == 2, "Zone 8 should be at (2,2)"
        
        print(f"  ✓ Zone 0: {z0}")
        print(f"  ✓ Zone 8: {z8}")
        
    except Exception as e:
        print(f"  ❌ Failed: {e}")
        raise
    
    # Test 2: Optical flow aggregation
    print("\n[TEST 2] Aggregate optical flow by zone")
    try:
        # Create synthetic flow field
        flow = np.zeros((480, 640, 2), dtype=np.float32)
        
        # Zone 0 (top-left): high speed, low chaos (uniform right movement)
        flow[0:160, 0:213, 0] = 5.0  # dx = 5
        flow[0:160, 0:213, 1] = 0.0  # dy = 0
        
        # Zone 4 (center): moderate speed, high chaos (random directions)
        np.random.seed(42)
        flow[160:320, 213:426, 0] = np.random.uniform(-3, 3, (160, 213))
        flow[160:320, 213:426, 1] = np.random.uniform(-3, 3, (160, 213))
        
        # Zone 8 (bottom-right): low speed
        flow[320:480, 426:640, 0] = 0.1
        flow[320:480, 426:640, 1] = 0.1
        
        risk_map = tracker.update_from_optical_flow(flow, frame_number=0, timestamp_sec=0.0)
        
        z0_metrics = risk_map.zones[0]
        z4_metrics = risk_map.zones[4]
        z8_metrics = risk_map.zones[8]
        
        print(f"  Zone 0 speed: {z0_metrics.avg_speed:.2f} (expect ~5.0)")
        print(f"  Zone 0 chaos: {z0_metrics.avg_chaos:.2f} (expect low)")
        print(f"  Zone 4 speed: {z4_metrics.avg_speed:.2f} (expect ~2-4)")
        print(f"  Zone 4 chaos: {z4_metrics.avg_chaos:.2f} (expect high)")
        print(f"  Zone 8 speed: {z8_metrics.avg_speed:.2f} (expect ~0.1)")
        
        assert z0_metrics.avg_speed > 4.0, "Zone 0 should have high speed"
        assert z0_metrics.avg_chaos < 0.1, "Zone 0 should have low chaos (uniform)"
        assert z4_metrics.avg_chaos > 0.2, "Zone 4 should have higher chaos (random)"
        assert z8_metrics.avg_speed < 1.0, "Zone 8 should have low speed"
        
        print(f"  ✓ Optical flow aggregation correct")
        
    except Exception as e:
        print(f"  ❌ Failed: {e}")
        raise
    
    # Test 3: Density mask aggregation
    print("\n[TEST 3] Aggregate density mask by zone")
    try:
        # Create synthetic density mask
        density_mask = np.zeros((480, 640), dtype=np.uint8)
        
        # Zone 0: 80% density (high)
        zone0_mask = np.random.rand(160, 213) < 0.8
        density_mask[0:160, 0:213] = zone0_mask.astype(np.uint8) * 255
        
        # Zone 4: 40% density (moderate)
        zone4_mask = np.random.rand(160, 213) < 0.4
        density_mask[160:320, 213:426] = zone4_mask.astype(np.uint8) * 255
        
        # Zone 8: 10% density (low)
        zone8_mask = np.random.rand(160, 214) < 0.1
        density_mask[320:480, 426:640] = zone8_mask.astype(np.uint8) * 255
        
        risk_map = tracker.update_from_density_mask(density_mask, frame_number=1, timestamp_sec=0.033)
        
        z0_metrics = risk_map.zones[0]
        z4_metrics = risk_map.zones[4]
        z8_metrics = risk_map.zones[8]
        
        print(f"  Zone 0 density: {z0_metrics.avg_density:.2f} (expect ~0.80)")
        print(f"  Zone 4 density: {z4_metrics.avg_density:.2f} (expect ~0.40)")
        print(f"  Zone 8 density: {z8_metrics.avg_density:.2f} (expect ~0.10)")
        
        assert abs(z0_metrics.avg_density - 0.8) < 0.1, "Zone 0 density should be ~0.8"
        assert abs(z4_metrics.avg_density - 0.4) < 0.1, "Zone 4 density should be ~0.4"
        assert abs(z8_metrics.avg_density - 0.1) < 0.05, "Zone 8 density should be ~0.1"
        
        print(f"  ✓ Density aggregation correct")
        
    except Exception as e:
        print(f"  ❌ Failed: {e}")
        raise
    
    # Test 4: Risk score computation
    print("\n[TEST 4] Compute zone risk scores")
    try:
        # Set zone metrics manually for testing
        tracker.zones[0].avg_density = 0.8  # High
        tracker.zones[0].avg_speed = 6.0     # High
        tracker.zones[0].avg_chaos = 0.9     # High
        
        tracker.zones[4].avg_density = 0.2  # Low
        tracker.zones[4].avg_speed = 1.5     # Low
        tracker.zones[4].avg_chaos = 0.2     # Low
        
        risk_map = tracker._compute_risk_map(frame_number=2, timestamp_sec=0.066)
        
        z0_risk = risk_map.zones[0]
        z4_risk = risk_map.zones[4]
        
        print(f"  Zone 0 risk score: {z0_risk.risk_score:.2f} (expect high)")
        print(f"  Zone 0 risk level: {z0_risk.risk_level.value}")
        print(f"  Zone 4 risk score: {z4_risk.risk_score:.2f} (expect low)")
        print(f"  Zone 4 risk level: {z4_risk.risk_level.value}")
        
        assert z0_risk.risk_score > 0.7, "Zone 0 should have high risk score"
        assert z0_risk.risk_level in [RiskLevel.HIGH, RiskLevel.CRITICAL], "Zone 0 should be high/critical risk"
        assert z4_risk.risk_score < 0.4, "Zone 4 should have low risk score"
        assert z4_risk.risk_level == RiskLevel.SAFE, "Zone 4 should be safe"
        
        print(f"  ✓ Risk scoring correct")
        
    except Exception as e:
        print(f"  ❌ Failed: {e}")
        raise
    
    # Test 5: Anomaly localization
    print("\n[TEST 5] Localize point to zone")
    try:
        # Test various points
        test_points = [
            (50, 50, 0),      # Top-left zone
            (320, 240, 4),    # Center zone
            (600, 450, 8),    # Bottom-right zone
            (100, 300, 3),    # Left-center zone
        ]
        
        for x, y, expected_zone in test_points:
            zone_id = tracker.localize_anomaly(x, y)
            print(f"  Point ({x}, {y}) -> Zone {zone_id} (expected {expected_zone})")
            assert zone_id == expected_zone, f"Point ({x}, {y}) should be in zone {expected_zone}"
        
        print(f"  ✓ Anomaly localization correct")
        
    except Exception as e:
        print(f"  ❌ Failed: {e}")
        raise
    
    # Test 6: Risk heatmap array
    print("\n[TEST 6] Generate risk heatmap array")
    try:
        heatmap = tracker.get_risk_heatmap_array()
        
        print(f"  Heatmap shape: {heatmap.shape}")
        print(f"  Heatmap:\n{heatmap}")
        
        assert heatmap.shape == (3, 3), "Heatmap should be 3x3"
        assert heatmap[0, 0] > 0.7, "Zone 0 (high risk) should have high value"
        assert heatmap[1, 1] < 0.4, "Zone 4 (low risk) should have low value"
        
        print(f"  ✓ Heatmap generation correct")
        
    except Exception as e:
        print(f"  ❌ Failed: {e}")
        raise
    
    # Test 7: Zone summary
    print("\n[TEST 7] Generate zone summary")
    try:
        summary = tracker.get_zone_summary()
        print(summary)
        
        assert "CRITICAL" in summary or "HIGH" in summary, "Summary should mention high-risk zones"
        
        print(f"  ✓ Zone summary generated")
        
    except Exception as e:
        print(f"  ❌ Failed: {e}")
        raise
    
    # Test 8: Mark zone anomaly
    print("\n[TEST 8] Mark zone with anomaly")
    try:
        tracker.mark_zone_anomaly(zone_id=0, anomaly_type="speed_spike")
        tracker.mark_zone_anomaly(zone_id=0, anomaly_type="density_spike")
        tracker.mark_zone_anomaly(zone_id=4, anomaly_type="chaos_spike")
        
        z0 = tracker.zones[0]
        z4 = tracker.zones[4]
        
        assert z0.has_anomaly, "Zone 0 should be marked with anomaly"
        assert "speed_spike" in z0.anomaly_types, "Zone 0 should have speed_spike"
        assert "density_spike" in z0.anomaly_types, "Zone 0 should have density_spike"
        assert z4.has_anomaly, "Zone 4 should be marked with anomaly"
        assert "chaos_spike" in z4.anomaly_types, "Zone 4 should have chaos_spike"
        
        print(f"  Zone 0 anomalies: {z0.anomaly_types}")
        print(f"  Zone 4 anomalies: {z4.anomaly_types}")
        print(f"  ✓ Anomaly marking correct")
        
    except Exception as e:
        print(f"  ❌ Failed: {e}")
        raise
    
    print("\n" + "="*70)
    print("✓ ADD-ON 6 VERIFICATION PASSED")
    print("="*70)
    print("\nAll 8 tests passed:")
    print("  1. Zone grid creation")
    print("  2. Optical flow aggregation by zone")
    print("  3. Density mask aggregation by zone")
    print("  4. Risk score computation")
    print("  5. Anomaly localization to zone")
    print("  6. Risk heatmap array generation")
    print("  7. Zone summary text generation")
    print("  8. Zone anomaly marking")
    print("\nADD-ON 6 module is ready for integration.")
    print("="*70 + "\n")
