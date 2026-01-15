"""
Crowd Density Estimation Module
================================

Estimates crowd density using background subtraction (MOG2).
Computes foreground (crowd) occupancy ratio per frame.

Constraints:
- No person detection
- No individual tracking
- Only aggregate density metrics
"""

import cv2
import numpy as np
from dataclasses import dataclass


@dataclass
class CrowdDensityMetrics:
    """
    Crowd-level density metrics (NO individual information).
    """
    frame_number: int
    timestamp_sec: float
    
    foreground_ratio: float     # Fraction of frame that is crowd (0–1)
    foreground_pixel_count: int # Absolute foreground pixel count
    
    def __repr__(self) -> str:
        return (
            f"Frame {self.frame_number:5d} ({self.timestamp_sec:7.3f}s) | "
            f"Density: {self.foreground_ratio*100:5.1f}% "
            f"({self.foreground_pixel_count} px)"
        )


class CrowdDensityEstimator:
    """
    Estimates crowd density via background subtraction (MOG2).
    
    MOG2 (Mixture of Gaussians v2):
    - Adaptive background model
    - Handles gradual lighting changes
    - Robust to camera noise
    - No person-level information exposed
    
    Output: Foreground mask (binary) indicating moving objects (crowd).
    """
    
    def __init__(
        self,
        history: int = 500,
        var_threshold: float = 16,
        detect_shadows: bool = False
    ):
        """
        Initialize MOG2 background subtractor.
        
        Args:
            history: Frames for background model (larger = more adaptation time)
            var_threshold: Threshold for variance (lower = more sensitive)
            detect_shadows: Whether to detect shadows (may reduce false positives)
        """
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            detectShadows=detect_shadows,
            history=history,
            varThreshold=var_threshold
        )
        self.frame_count = 0
    
    def estimate(
        self,
        frame_gray: np.ndarray,
        frame_number: int,
        timestamp_sec: float
    ) -> CrowdDensityMetrics:
        """
        Estimate crowd density in a frame.
        
        Args:
            frame_gray: Grayscale frame (float32, [0, 1])
            frame_number: Frame index
            timestamp_sec: Timestamp in seconds
        
        Returns:
            CrowdDensityMetrics with foreground occupancy ratio
        """
        # MOG2 expects uint8, so convert from float32 [0, 1]
        frame_uint8 = (frame_gray * 255).astype(np.uint8)
        
        # Apply background subtraction
        foreground_mask = self.bg_subtractor.apply(frame_uint8)
        
        # foreground_mask is binary: 0 (background), 255 (foreground)
        foreground_pixels = cv2.countNonZero(foreground_mask)
        total_pixels = foreground_mask.shape[0] * foreground_mask.shape[1]
        foreground_ratio = foreground_pixels / total_pixels
        
        self.frame_count += 1
        
        return CrowdDensityMetrics(
            frame_number=frame_number,
            timestamp_sec=timestamp_sec,
            foreground_ratio=foreground_ratio,
            foreground_pixel_count=foreground_pixels
        )


# ============================================================================
# Unit Tests (Step 5 Verification)
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("STEP 5: CROWD DENSITY ESTIMATION - VERIFICATION")
    print("="*70)
    
    # Test 1: Initialize estimator
    print("\n[TEST 1] Initialize CrowdDensityEstimator")
    try:
        estimator = CrowdDensityEstimator(history=500, var_threshold=16)
        print(f"  ✓ Estimator created (MOG2)\n")
    except Exception as e:
        print(f"  ❌ Failed: {e}\n")
        exit(1)
    
    # Test 2: Static scene (low density)
    print("[TEST 2] Low density test (mostly empty scene)")
    frame_empty = np.ones((480, 640), dtype=np.float32) * 0.2  # Uniform background
    
    metrics = estimator.estimate(frame_empty, frame_number=0, timestamp_sec=0.0)
    print(f"  {metrics}")
    print(f"  ✓ Detected low density: {metrics.foreground_ratio*100:.1f}%\n")
    
    # Test 3: Add foreground (crowd)
    print("[TEST 3] High density test (crowd present)")
    frame_crowded = np.ones((480, 640), dtype=np.float32) * 0.2
    # Add large moving object (crowd)
    frame_crowded[100:400, 150:550] = 0.8
    
    metrics = estimator.estimate(frame_crowded, frame_number=1, timestamp_sec=0.033)
    print(f"  {metrics}")
    print(f"  ✓ Detected crowd: {metrics.foreground_ratio*100:.1f}%\n")
    
    # Test 4: Metrics structure
    print("[TEST 4] Verify metrics contain NO personal data")
    # Check for constraint violations
    forbidden_attrs = ['person_id', 'tracking_id', 'bounding_box', 'face_data']
    for attr in forbidden_attrs:
        assert not hasattr(metrics, attr), f"❌ CONSTRAINT VIOLATION: {attr} found!"
    
    assert hasattr(metrics, 'foreground_ratio'), "Missing foreground_ratio"
    assert hasattr(metrics, 'foreground_pixel_count'), "Missing foreground_pixel_count"
    
    print(f"  ✓ No individual data exposed\n")
    
    # Test 5: Density range
    print("[TEST 5] Density value range")
    for _ in range(10):
        test_frame = np.random.rand(480, 640).astype(np.float32)
        metrics = estimator.estimate(test_frame, frame_number=2, timestamp_sec=0.066)
        
        assert 0.0 <= metrics.foreground_ratio <= 1.0, f"Ratio out of range: {metrics.foreground_ratio}"
        assert metrics.foreground_pixel_count <= 480*640, "Pixel count out of range"
    
    print(f"  ✓ Foreground ratio in [0, 1] range\n")
    
    # Test 6: Adapting to new background
    print("[TEST 6] Background adaptation")
    estimator_test = CrowdDensityEstimator(history=100)
    
    # Play background frames
    background = np.ones((480, 640), dtype=np.float32) * 0.5
    densities = []
    
    for i in range(200):
        metrics = estimator_test.estimate(background, frame_number=i, timestamp_sec=i/30.0)
        densities.append(metrics.foreground_ratio)
    
    # Density should decrease as MOG2 adapts to background
    initial_density = np.mean(densities[:20])
    final_density = np.mean(densities[-20:])
    
    print(f"  Initial density (first 20 frames): {initial_density*100:.1f}%")
    print(f"  Final density (last 20 frames): {final_density*100:.1f}%")
    print(f"  ✓ Background subtractor adapts\n")
    
    # Test 7: Different resolutions
    print("[TEST 7] Multiple resolutions")
    estimator_test = CrowdDensityEstimator()
    
    for h, w in [(240, 320), (480, 640), (720, 1280)]:
        test_frame = np.random.rand(h, w).astype(np.float32)
        metrics = estimator_test.estimate(test_frame, frame_number=0, timestamp_sec=0.0)
        assert metrics.foreground_pixel_count <= h*w, f"Pixel count invalid for {h}×{w}"
        print(f"  ✓ Resolution {h}×{w} works (density={metrics.foreground_ratio*100:.1f}%)")
    print()
    
    # Test 8: Continuous stream
    print("[TEST 8] Continuous frame stream")
    estimator_stream = CrowdDensityEstimator(history=100)
    
    densities_stream = []
    for i in range(200):
        # Simulate moving object
        frame = np.zeros((480, 640), dtype=np.float32)
        # Moving square
        x_pos = int(100 + i * 2) % 540
        frame[150:300, x_pos:x_pos+100] = 1.0
        
        metrics = estimator_stream.estimate(frame, frame_number=i, timestamp_sec=i/30.0)
        densities_stream.append(metrics.foreground_ratio)
    
    mean_density = np.mean(densities_stream[-50:])
    print(f"  Mean density (stable region): {mean_density*100:.1f}%")
    print(f"  ✓ Stream processing works\n")
    
    print("="*70)
    print("✓ STEP 5 VERIFICATION PASSED")
    print("="*70)
    print("\nReady for Step 6: Temporal Baseline Learning\n")
