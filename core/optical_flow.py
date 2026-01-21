"""
Optical Flow Computation Module
================================

Computes dense optical flow using Farneback algorithm.
Extracts pixel-level motion to be aggregated at crowd-level.

Constraints:
- No person detection
- No individual tracking
- Output is raw motion field (to be aggregated later)
"""

import cv2
import numpy as np


class OpticalFlowComputer:
    """
    Computes dense optical flow using Farneback algorithm.
    
    The Farneback algorithm:
    - Computes motion at EVERY pixel (dense)
    - Based on polynomial expansion
    - Fast and stable
    - Well-suited for crowd analysis
    
    Output: 2-channel flow field (vx, vy) representing velocity at each pixel.
    """
    
    def __init__(
        self,
        pyr_scale: float = 0.5,
        levels: int = 3,
        winsize: int = 15,
        iterations: int = 3,
        poly_n: int = 5,
        poly_sigma: float = 1.2,
        fast_mode: bool = False
    ):
        """
        Initialize Farneback optical flow computer.
        
        Args:
            pyr_scale: Pyramid scale factor (0.5 = half resolution per level)
            levels: Number of pyramid levels (more = faster but coarser)
            winsize: Averaging window size (larger = smoother, slower)
            iterations: Iterations per pyramid level
            poly_n: Polynomial expansion size (5 or 7)
            poly_sigma: Gaussian std dev for polynomial expansion
            fast_mode: If True, use faster but less accurate parameters
        
        Notes on parameters:
        - pyr_scale=0.5, levels=3: Good balance of speed vs detail
        - winsize=15: Appropriate for crowd-scale motion
        - iterations=3: Sufficient convergence for real-time processing
        """
        self.fast_mode = fast_mode
        
        if fast_mode:
            # Faster parameters (~1.5x speedup)
            self.pyr_scale = 0.5
            self.levels = 2        # Reduced from 3
            self.winsize = 10      # Reduced from 15
            self.iterations = 2    # Reduced from 3
            self.poly_n = 5
            self.poly_sigma = 1.1
        else:
            # Normal parameters
            self.pyr_scale = pyr_scale
            self.levels = levels
            self.winsize = winsize
            self.iterations = iterations
            self.poly_n = poly_n
            self.poly_sigma = poly_sigma
    
    def compute(
        self,
        frame_prev: np.ndarray,
        frame_curr: np.ndarray
    ) -> np.ndarray:
        """
        Compute dense optical flow between two consecutive frames.
        
        Args:
            frame_prev: Previous grayscale frame (float32, [0, 1])
            frame_curr: Current grayscale frame (float32, [0, 1])
        
        Returns:
            flow: Dense optical flow field
                  Shape: (height, width, 2)
                  Channels: [vx, vy] (horizontal and vertical velocity)
                  Range: Unbounded (typically -100 to +100 pixels/frame)
        """
        flow = cv2.calcOpticalFlowFarneback(
            frame_prev,
            frame_curr,
            flow=None,
            pyr_scale=self.pyr_scale,
            levels=self.levels,
            winsize=self.winsize,
            iterations=self.iterations,
            poly_n=self.poly_n,
            poly_sigma=self.poly_sigma,
            flags=cv2.OPTFLOW_FARNEBACK_GAUSSIAN
        )
        return flow
    
    def get_flow_magnitude(self, flow: np.ndarray) -> np.ndarray:
        """
        Compute optical flow magnitude (speed) at each pixel.
        
        Args:
            flow: Optical flow field (height, width, 2)
        
        Returns:
            magnitude: Speed at each pixel (height, width)
                      Range: [0, ∞), typically 0-100 pixels/frame
        """
        vx = flow[:, :, 0]
        vy = flow[:, :, 1]
        magnitude = np.sqrt(vx**2 + vy**2)
        return magnitude
    
    def get_flow_angle(self, flow: np.ndarray) -> np.ndarray:
        """
        Compute optical flow angle (direction) at each pixel.
        
        Args:
            flow: Optical flow field (height, width, 2)
        
        Returns:
            angle: Direction at each pixel (height, width)
                   Range: [-π, π] radians
        """
        vx = flow[:, :, 0]
        vy = flow[:, :, 1]
        angle = np.arctan2(vy, vx)
        return angle


# ============================================================================
# Unit Tests (Step 3 Verification)
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("STEP 3: OPTICAL FLOW COMPUTATION - VERIFICATION")
    print("="*70)
    
    # Test 1: Initialize optical flow computer
    print("\n[TEST 1] Initialize OpticalFlowComputer")
    try:
        flow_computer = OpticalFlowComputer(
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3
        )
        print(f"  ✓ OpticalFlowComputer created")
        print(f"    pyr_scale: {flow_computer.pyr_scale}")
        print(f"    levels: {flow_computer.levels}")
        print(f"    winsize: {flow_computer.winsize}\n")
    except Exception as e:
        print(f"  ❌ Failed: {e}\n")
        exit(1)
    
    # Test 2: Create static frames (zero flow expected)
    print("[TEST 2] Zero flow test (identical frames)")
    frame_static = np.ones((480, 640), dtype=np.float32) * 0.5
    
    flow = flow_computer.compute(frame_static, frame_static)
    magnitude = flow_computer.get_flow_magnitude(flow)
    
    print(f"  Input: Identical frames")
    print(f"  Flow shape: {flow.shape}")
    print(f"  Flow dtype: {flow.dtype}")
    print(f"  Magnitude range: [{magnitude.min():.6f}, {magnitude.max():.6f}]")
    
    assert flow.shape == (480, 640, 2), f"Flow shape mismatch: {flow.shape}"
    assert flow.dtype == np.float32, f"Flow dtype mismatch: {flow.dtype}"
    assert magnitude.max() < 0.1, f"Static frames should have near-zero flow, got {magnitude.max()}"
    print(f"  ✓ Zero flow for identical frames\n")
    
    # Test 3: Motion with gradient (more realistic)
    print("[TEST 3] Motion with gradient test")
    # Create frames with motion and gradient (more realistic for optical flow)
    frame1 = np.zeros((480, 640), dtype=np.float32)
    for x in range(100, 200):
        frame1[100:300, x] = 1.0 - (x - 100) / 100.0  # Gradient
    
    frame2 = np.zeros((480, 640), dtype=np.float32)
    for x in range(120, 220):
        frame2[100:300, x] = 1.0 - (x - 120) / 100.0  # Gradient, shifted
    
    flow = flow_computer.compute(frame1, frame2)
    magnitude = flow_computer.get_flow_magnitude(flow)
    
    print(f"  Input: Gradient pattern shifted right")
    print(f"  Magnitude shape: {magnitude.shape}")
    print(f"  Magnitude range: [{magnitude.min():.3f}, {magnitude.max():.3f}]")
    print(f"  Non-zero pixels: {(magnitude > 0).sum()}")
    
    # Optical flow should detect some motion
    assert (magnitude > 0).sum() > 1000, f"Expected motion in >1000 pixels, got {(magnitude > 0).sum()}"
    print(f"  ✓ Motion detected\n")
    
    # Test 4: Flow angle computation
    print("[TEST 4] Flow angle computation")
    angle = flow_computer.get_flow_angle(flow)
    
    print(f"  Angle shape: {angle.shape}")
    print(f"  Angle dtype: {angle.dtype}")
    print(f"  Angle range: [{angle.min():.3f}, {angle.max():.3f}] radians")
    assert angle.min() >= -np.pi and angle.max() <= np.pi, "Angle out of range"
    print(f"  ✓ Angles in [-π, π] range\n")
    
    # Test 5: Flow field magnitude statistics
    print("[TEST 5] Flow magnitude statistics")
    random_frame1 = np.random.rand(480, 640).astype(np.float32)
    random_frame2 = np.random.rand(480, 640).astype(np.float32)
    
    flow = flow_computer.compute(random_frame1, random_frame2)
    magnitude = flow_computer.get_flow_magnitude(flow)
    
    print(f"  Random frames flow magnitude:")
    print(f"    Mean: {magnitude.mean():.3f}")
    print(f"    Std:  {magnitude.std():.3f}")
    print(f"    Max:  {magnitude.max():.3f}")
    print(f"    Median: {np.median(magnitude):.3f}\n")
    
    # Test 6: Determinism test
    print("[TEST 6] Determinism test")
    frame1 = np.random.rand(480, 640).astype(np.float32)
    frame2 = np.random.rand(480, 640).astype(np.float32)
    
    flow1 = flow_computer.compute(frame1, frame2)
    flow2 = flow_computer.compute(frame1, frame2)
    
    is_identical = np.allclose(flow1, flow2)
    assert is_identical, "Optical flow computation is not deterministic!"
    print(f"  ✓ Same input → same output (deterministic)\n")
    
    # Test 7: Flow field properties
    print("[TEST 7] Flow field properties")
    frame1 = np.ones((480, 640), dtype=np.float32) * 0.3
    frame2 = np.ones((480, 640), dtype=np.float32) * 0.7
    
    flow = flow_computer.compute(frame1, frame2)
    vx = flow[:, :, 0]
    vy = flow[:, :, 1]
    
    print(f"  Horizontal velocity (vx):")
    print(f"    Range: [{vx.min():.2f}, {vx.max():.2f}]")
    print(f"  Vertical velocity (vy):")
    print(f"    Range: [{vy.min():.2f}, {vy.max():.2f}]")
    
    # For brightness change (no spatial motion), vx and vy should be near zero
    magnitude = flow_computer.get_flow_magnitude(flow)
    print(f"  Magnitude (brightness change): {magnitude.mean():.3f} ± {magnitude.std():.3f}\n")
    
    # Test 8: Different frame resolutions
    print("[TEST 8] Multiple resolutions")
    for h, w in [(240, 320), (480, 640), (720, 1280)]:
        f1 = np.random.rand(h, w).astype(np.float32)
        f2 = np.random.rand(h, w).astype(np.float32)
        flow = flow_computer.compute(f1, f2)
        assert flow.shape == (h, w, 2), f"Shape mismatch for {h}×{w}"
        print(f"  ✓ Resolution {h}×{w} works")
    print()
    
    print("="*70)
    print("✓ STEP 3 VERIFICATION PASSED")
    print("="*70)
    print("\nReady for Step 4: Crowd Motion Aggregation\n")
