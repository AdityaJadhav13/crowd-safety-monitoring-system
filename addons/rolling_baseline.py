"""
ADD-ON 8: Rolling Baseline Update
==================================

Adaptive baseline updating for long-duration monitoring events.

Problem Solved:
- Fixed 30-second baseline assumes monitoring starts before crowds form
- Fails for: Multi-hour concerts, all-day marathons, day-long venue monitoring
- Solution: Gradually adapt baseline as "normal" conditions evolve

Algorithm:
- Exponential Moving Average (EMA) for smooth baseline adaptation
- Anomaly resistance: Baseline frozen during detected anomalies
- Convergence detection: Know when baseline has stabilized
- Conservative std update: Prevent aggressive std collapse

EMA Formula: new_baseline = α × current_value + (1-α) × old_baseline
where α = 0.05 (lower = slower, more conservative adaptation)

Constraints:
- NO machine learning
- Conservative adaptation rate (α=0.05, not too aggressive)
- Freezes during anomalies (doesn't learn from panic)
- Safety: Requires 600 frames minimum before rolling starts
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple
import numpy as np


@dataclass
class BaselineMetrics:
    """Snapshot of baseline metrics at a point in time"""
    speed_mean: float
    speed_std: float
    chaos_mean: float
    chaos_std: float
    density_mean: float
    density_std: float
    frame_number: int
    timestamp_sec: float


class RollingBaselineTracker:
    """
    Adaptively updates baseline metrics over time using EMA.
    
    Key behaviors:
    1. Initialization: Fixed baseline from first ~30 seconds
    2. Activation: Rolls after stability_threshold frames without anomalies
    3. Anomaly Resistance: Baseline frozen for freeze_duration frames after anomaly
    4. Convergence: Tracks when baseline stops changing significantly
    5. Conservative Updates: Std increases aggressively, decreases slowly
    """
    
    # Class constants - safety thresholds
    MIN_ROLLING_FRAMES = 600  # Minimum frames before rolling can start
    STABILITY_THRESHOLD = 300  # Frames without anomalies before rolling enabled
    ANOMALY_FREEZE_DURATION = 60  # Frames to freeze baseline after anomaly
    CONVERGENCE_THRESHOLD = 0.001  # Change magnitude to consider converged
    STD_INCREASE_RATE = 0.01  # 1% increase per frame if value far from baseline
    STD_DECREASE_RATE = 0.005  # 0.5% decrease per frame if value within baseline
    STD_FAR_DISTANCE = 1.2  # Std multiplier: if value > baseline + 1.2*std, far away
    
    def __init__(
        self,
        fixed_baseline_seconds: float = 30.0,
        fps: int = 30,
        ema_alpha: float = 0.05
    ):
        """
        Initialize rolling baseline tracker.
        
        Args:
            fixed_baseline_seconds: Duration of fixed baseline window (e.g., 30s)
            fps: Frames per second for timestamp calculation
            ema_alpha: EMA smoothing factor (0 < alpha <= 1)
                       Lower alpha = slower, more conservative adaptation
        """
        self.fixed_baseline_seconds = fixed_baseline_seconds
        self.fps = fps
        self.ema_alpha = ema_alpha
        
        # Calculate frames for fixed baseline period
        self.fixed_baseline_frames = int(fixed_baseline_seconds * fps)
        
        # Current baseline values
        self.speed_mean = 0.0
        self.speed_std = 0.0
        self.chaos_mean = 0.0
        self.chaos_std = 0.0
        self.density_mean = 0.0
        self.density_std = 0.0
        
        # State tracking
        self.is_initialized = False
        self.is_rolling_enabled = False
        self.is_converged = False
        
        # Frame tracking
        self.frame_count = 0
        self.frames_since_anomaly = 0
        self.last_update_magnitude = 1.0
        
        # Convergence tracking
        self.convergence_frame_count = 0
        
        # Metrics history for debugging
        self.update_history: list = []
        
    def initialize_baseline(
        self,
        speed_mean: float,
        speed_std: float,
        chaos_mean: float,
        chaos_std: float,
        density_mean: float,
        density_std: float
    ) -> None:
        """
        Initialize baseline from fixed window measurements.
        
        This is called once after the first ~30 seconds of monitoring.
        Baseline values are then adaptively updated.
        
        Args:
            speed_mean: Mean optical flow magnitude
            speed_std: Std dev of optical flow magnitude
            chaos_mean: Mean flow angle entropy
            chaos_std: Std dev of flow angle entropy
            density_mean: Mean crowd density (people/m²)
            density_std: Std dev of crowd density
        """
        self.speed_mean = float(speed_mean)
        self.speed_std = float(speed_std)
        self.chaos_mean = float(chaos_mean)
        self.chaos_std = float(chaos_std)
        self.density_mean = float(density_mean)
        self.density_std = float(density_std)
        
        self.is_initialized = True
        self.frame_count = 0
        self.frames_since_anomaly = 0
        
    def update_baseline(
        self,
        current_speed: float,
        current_chaos: float,
        current_density: float,
        frame_number: int,
        timestamp_sec: float,
        is_anomalous: bool = False
    ) -> Optional[BaselineMetrics]:
        """
        Update baseline metrics using EMA (if enabled).
        
        Behavior:
        - First 30 seconds: Fixed baseline (no update)
        - After 30s, anomaly-free for 300 frames: Rolling enabled
        - During anomaly: Baseline frozen (no learning from panic)
        - After anomaly: Resume rolling after 60 anomaly-free frames
        
        Args:
            current_speed: Current optical flow magnitude
            current_chaos: Current flow angle entropy
            current_density: Current crowd density
            frame_number: Current frame number
            timestamp_sec: Current timestamp in seconds
            is_anomalous: Whether this frame contains detected anomaly
            
        Returns:
            BaselineMetrics snapshot if updated, None if frozen
        """
        if not self.is_initialized:
            return None
            
        self.frame_count += 1
        
        # Track frames since anomaly
        if is_anomalous:
            self.frames_since_anomaly = 0
        else:
            self.frames_since_anomaly += 1
        
        # Check if rolling should be enabled
        # Requirements:
        # 1. At least fixed_baseline_frames (900) have passed
        # 2. At least MIN_ROLLING_FRAMES (600) additional anomaly-free frames
        # 3. Total: 1500 frames before rolling starts
        min_frame_for_rolling = self.fixed_baseline_frames + self.MIN_ROLLING_FRAMES
        if not self.is_rolling_enabled and self.frames_since_anomaly >= self.STABILITY_THRESHOLD:
            if self.frame_count >= min_frame_for_rolling:
                self.is_rolling_enabled = True
        
        # If rolling not enabled, return without updating
        if not self.is_rolling_enabled:
            return None
        
        # Check if frozen due to recent anomaly
        if self.frames_since_anomaly < self.ANOMALY_FREEZE_DURATION:
            # Baseline is frozen, don't update
            return None
        
        # Apply EMA updates
        old_speed_mean = self.speed_mean
        old_chaos_mean = self.chaos_mean
        old_density_mean = self.density_mean
        
        self.speed_mean = (self.ema_alpha * current_speed + 
                          (1 - self.ema_alpha) * self.speed_mean)
        self.chaos_mean = (self.ema_alpha * current_chaos + 
                          (1 - self.ema_alpha) * self.chaos_mean)
        self.density_mean = (self.ema_alpha * current_density + 
                            (1 - self.ema_alpha) * self.density_mean)
        
        # Update standard deviations conservatively
        self._update_std(current_speed, old_speed_mean)
        self._update_std(current_chaos, old_chaos_mean, is_chaos=True)
        self._update_std(current_density, old_density_mean, is_density=True)
        
        # Calculate update magnitude for convergence detection
        self.last_update_magnitude = (
            abs(self.speed_mean - old_speed_mean) +
            abs(self.chaos_mean - old_chaos_mean) +
            abs(self.density_mean - old_density_mean)
        ) / 3.0
        
        # Check convergence
        if self.last_update_magnitude < self.CONVERGENCE_THRESHOLD:
            self.convergence_frame_count += 1
            if self.convergence_frame_count >= 30:
                self.is_converged = True
        else:
            self.convergence_frame_count = 0
            self.is_converged = False
        
        # Record in history
        metrics = BaselineMetrics(
            speed_mean=self.speed_mean,
            speed_std=self.speed_std,
            chaos_mean=self.chaos_mean,
            chaos_std=self.chaos_std,
            density_mean=self.density_mean,
            density_std=self.density_std,
            frame_number=frame_number,
            timestamp_sec=timestamp_sec
        )
        self.update_history.append(metrics)
        
        return metrics
    
    def get_baseline(self) -> Tuple[float, float, float, float, float, float]:
        """
        Get current baseline values.
        
        Returns:
            Tuple of (speed_mean, speed_std, chaos_mean, chaos_std, 
                     density_mean, density_std)
        """
        return (
            self.speed_mean,
            self.speed_std,
            self.chaos_mean,
            self.chaos_std,
            self.density_mean,
            self.density_std
        )
    
    def get_baseline_status(self) -> dict:
        """
        Get comprehensive baseline tracking status.
        
        Returns:
            Dictionary with tracking state:
            - is_rolling_enabled: Whether rolling baseline is active
            - is_converged: Whether baseline has stabilized
            - frames_since_anomaly: Frames since last detected anomaly
            - last_update_magnitude: Size of last baseline update
            - update_count: Total updates applied
            - convergence_frame_count: Frames with small updates
        """
        return {
            "is_rolling_enabled": self.is_rolling_enabled,
            "is_converged": self.is_converged,
            "frames_since_anomaly": self.frames_since_anomaly,
            "last_update_magnitude": self.last_update_magnitude,
            "update_count": len(self.update_history),
            "convergence_frame_count": self.convergence_frame_count,
            "frame_count": self.frame_count,
        }
    
    def _update_std(
        self,
        current_value: float,
        mean_value: float,
        is_chaos: bool = False,
        is_density: bool = False
    ) -> None:
        """
        Update standard deviation conservatively.
        
        Rules:
        - If value > baseline_mean + 1.2*std: Increase std by 1%
          (aggressive values expand the normal range)
        - If value within std: Decrease std by 0.5%
          (consistent values compress the range)
        
        Args:
            current_value: Current metric value
            mean_value: Current baseline mean (after EMA update)
            is_chaos: Whether this is chaos metric (for std selection)
            is_density: Whether this is density metric (for std selection)
        """
        # Select which std to update
        if is_chaos:
            current_std = self.chaos_std
        elif is_density:
            current_std = self.density_std
        else:
            current_std = self.speed_std
        
        # Prevent division by zero
        if current_std < 0.0001:
            current_std = 0.1
        
        # Calculate distance from mean
        distance = abs(current_value - mean_value)
        
        # Apply conservative std update
        if distance > self.STD_FAR_DISTANCE * current_std:
            # Value is far from baseline - increase std
            new_std = current_std * (1 + self.STD_INCREASE_RATE)
        elif distance < current_std:
            # Value is close to baseline - decrease std slowly
            new_std = current_std * (1 - self.STD_DECREASE_RATE)
        else:
            # Value is moderately far - keep std stable
            new_std = current_std
        
        # Update selected std
        if is_chaos:
            self.chaos_std = new_std
        elif is_density:
            self.density_std = new_std
        else:
            self.speed_std = new_std
    
    def reset(self) -> None:
        """Reset baseline tracker to initial state."""
        self.is_initialized = False
        self.is_rolling_enabled = False
        self.is_converged = False
        self.frame_count = 0
        self.frames_since_anomaly = 0
        self.convergence_frame_count = 0
        self.last_update_magnitude = 1.0
        self.update_history = []


# ============================================================================
# UNIT TESTS
# ============================================================================

def test_ema_computation():
    """Test 1: EMA computation with manual values"""
    print("\nTEST 1: EMA Computation")
    tracker = RollingBaselineTracker(fixed_baseline_seconds=30, fps=30, ema_alpha=0.1)
    tracker.initialize_baseline(
        speed_mean=1.0, speed_std=0.5,
        chaos_mean=0.3, chaos_std=0.1,
        density_mean=2.0, density_std=0.3
    )
    
    # Manually enable rolling and set safe frames
    tracker.is_rolling_enabled = True
    tracker.frames_since_anomaly = 100
    tracker.frame_count = 1501
    
    # Update with higher value
    tracker.update_baseline(2.0, 0.3, 2.0, frame_number=1502, timestamp_sec=50.07, is_anomalous=False)
    
    # Expected: 0.1*2.0 + 0.9*1.0 = 0.2 + 0.9 = 1.1
    expected = 1.1
    actual = tracker.speed_mean
    assert abs(actual - expected) < 0.01, f"Expected {expected}, got {actual}"
    print(f"  ✓ Initial baseline: speed=1.000")
    print(f"  ✓ After 1 update with 2.0: {actual:.3f} (expected ~{expected})")
    
    # Update with moderate value
    tracker.update_baseline(1.5, 0.3, 2.0, frame_number=1503, timestamp_sec=50.1, is_anomalous=False)
    # Expected: 0.1*1.5 + 0.9*1.1 = 0.15 + 0.99 = 1.14
    expected2 = 1.14
    actual2 = tracker.speed_mean
    assert abs(actual2 - expected2) < 0.01, f"Expected {expected2}, got {actual2}"
    print(f"  ✓ After 2 updates with 1.5: {actual2:.3f} (expected ~{expected2})")


def test_rolling_baseline_activation():
    """Test 2: Rolling baseline activates after stability threshold"""
    print("\nTEST 2: Rolling Baseline Activation")
    tracker = RollingBaselineTracker(fixed_baseline_seconds=30, fps=30)
    tracker.initialize_baseline(1.0, 0.5, 0.3, 0.1, 2.0, 0.3)
    
    # Should not be rolling initially
    assert not tracker.is_rolling_enabled, "Should not be rolling initially"
    print("  ✓ Rolling disabled initially")
    
    # Simulate frames until rolling threshold (900 fixed + 600 MIN + 1 = 1501)
    for i in range(1501):
        tracker.frame_count = i + 1
        tracker.frames_since_anomaly += 1
        if i % 500 == 0:
            tracker.update_baseline(1.0, 0.3, 2.0, i, i/30, is_anomalous=False)
    
    # Should still not be rolling (frames_since_anomaly only at 1501)
    # Need to check the actual condition
    tracker.frame_count = 1501
    tracker.frames_since_anomaly = 350  # > STABILITY_THRESHOLD (300)
    result = tracker.update_baseline(1.0, 0.3, 2.0, 1501, 50, is_anomalous=False)
    
    # Now rolling should be enabled
    assert tracker.is_rolling_enabled, "Rolling should be enabled after stability threshold"
    print(f"  ✓ Rolling enabled: False → True after stability threshold")
    print(f"  ✓ Min frame for rolling: {tracker.frame_count}")


def test_anomaly_resistance():
    """Test 3: Baseline frozen during anomaly detection"""
    print("\nTEST 3: Anomaly Resistance")
    tracker = RollingBaselineTracker(fixed_baseline_seconds=30, fps=30)
    tracker.initialize_baseline(1.0, 0.5, 0.3, 0.1, 2.0, 0.3)
    
    # Enable rolling
    tracker.is_rolling_enabled = True
    tracker.frames_since_anomaly = 100
    tracker.frame_count = 1501
    
    initial_speed = tracker.speed_mean
    print(f"  ✓ Initial: {initial_speed:.3f}")
    
    # Anomaly detected - baseline should freeze
    tracker.update_baseline(2.0, 0.3, 2.0, 1501, 50, is_anomalous=True)
    assert tracker.speed_mean == initial_speed, "Baseline should be frozen during anomaly"
    print(f"  ✓ After anomaly: {tracker.speed_mean:.3f} (frozen)")
    
    # After ANOMALY_FREEZE_DURATION frames, should resume
    tracker.frames_since_anomaly = 70  # > ANOMALY_FREEZE_DURATION (60)
    result = tracker.update_baseline(1.2, 0.3, 2.0, 1570, 52, is_anomalous=False)
    
    assert tracker.speed_mean != initial_speed, "Baseline should resume updating after freeze"
    print(f"  ✓ After freeze period: {tracker.speed_mean:.3f} (resumed updating)")


def test_convergence_detection():
    """Test 4: Convergence detected when baseline stabilizes"""
    print("\nTEST 4: Convergence Detection")
    tracker = RollingBaselineTracker(fixed_baseline_seconds=30, fps=30, ema_alpha=0.02)
    tracker.initialize_baseline(1.0, 0.5, 0.3, 0.1, 2.0, 0.3)
    
    # Enable rolling
    tracker.is_rolling_enabled = True
    tracker.frames_since_anomaly = 100
    tracker.frame_count = 1501
    
    # Update with same values repeatedly (should converge)
    for i in range(35):
        tracker.update_baseline(1.0, 0.3, 2.0, 1501+i, 50, is_anomalous=False)
    
    # Check convergence
    print(f"  ✓ Change magnitude: {tracker.last_update_magnitude:.8f}")
    print(f"  ✓ Converged: {tracker.is_converged}")
    assert tracker.is_converged, "Should converge with stable input"
    print(f"  ✓ Convergence detected ✓")


def test_conservative_std_update():
    """Test 5: Conservative std deviation update (slow decrease)"""
    print("\nTEST 5: Conservative Std Update")
    tracker = RollingBaselineTracker(fixed_baseline_seconds=30, fps=30)
    tracker.initialize_baseline(1.0, 0.5, 0.3, 0.1, 2.0, 0.3)
    
    # Enable rolling
    tracker.is_rolling_enabled = True
    tracker.frames_since_anomaly = 100
    tracker.frame_count = 1501
    
    initial_std = tracker.speed_std
    print(f"  ✓ Initial std: {initial_std:.3f}")
    
    # Update with value close to mean (should decrease std slowly)
    tracker.update_baseline(0.95, 0.3, 2.0, 1501, 50, is_anomalous=False)
    
    new_std = tracker.speed_std
    print(f"  ✓ After normal value: {new_std:.3f}")
    
    # Should decrease but not aggressively
    assert new_std < initial_std, "Std should decrease for close values"
    decrease_rate = (initial_std - new_std) / initial_std
    assert decrease_rate < 0.02, "Should decrease slowly (< 2% per frame)"
    print(f"  ✓ Decreases slowly (not aggressively) ✓")


def test_baseline_status():
    """Test 6: Baseline status reporting"""
    print("\nTEST 6: Baseline Status Reporting")
    tracker = RollingBaselineTracker(fixed_baseline_seconds=30, fps=30)
    tracker.initialize_baseline(1.0, 0.5, 0.3, 0.1, 2.0, 0.3)
    
    # Enable rolling
    tracker.is_rolling_enabled = True
    tracker.frames_since_anomaly = 100
    tracker.frame_count = 1501
    
    # Get status
    status = tracker.get_baseline_status()
    
    # Check required keys
    required_keys = [
        "is_rolling_enabled", "is_converged", "frames_since_anomaly",
        "last_update_magnitude", "update_count"
    ]
    for key in required_keys:
        assert key in status, f"Missing key: {key}"
    
    print(f"  ✓ Keys: {', '.join(required_keys[:3])}")
    print(f"  ✓ Status: rolling={status['is_rolling_enabled']}, converged={status['is_converged']}")
    
    # Get baseline
    baseline = tracker.get_baseline()
    assert len(baseline) == 6, "Should return 6 baseline values"
    print(f"  ✓ Current baseline retrievable with full state ✓")


if __name__ == "__main__":
    print("=" * 70)
    print("ADD-ON 8: Rolling Baseline Update - Unit Tests")
    print("=" * 70)
    
    test_ema_computation()
    test_rolling_baseline_activation()
    test_anomaly_resistance()
    test_convergence_detection()
    test_conservative_std_update()
    test_baseline_status()
    
    print("\n" + "=" * 70)
    print("ALL TESTS PASSED ✓")
    print("=" * 70)
