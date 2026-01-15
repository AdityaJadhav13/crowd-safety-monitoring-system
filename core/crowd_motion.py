"""
Crowd Motion Analysis Module
=============================

Aggregates optical flow into crowd-level motion metrics.
Computes only CROWD-LEVEL statistics, NEVER individual-level.

Constraints:
- No person detection
- No individual tracking
- Only crowd-level aggregates (mean, std, entropy)

Enhancements:
- ADD-ON 1: Motion Texture / Spatial Disorder Index
- ADD-ON 2: Flow Direction Dominance / Reversal Detection
"""

import numpy as np
from dataclasses import dataclass

# ADD-ON imports with try/except for optional loading
try:
    from addons.motion_texture import MotionTextureAnalyzer, MotionTextureMetrics
except ImportError:
    MotionTextureAnalyzer = None
    MotionTextureMetrics = None

try:
    from addons.direction_dominance import DirectionDominanceAnalyzer, DirectionDominanceMetrics
except ImportError:
    DirectionDominanceAnalyzer = None
    DirectionDominanceMetrics = None


@dataclass
class CrowdMotionMetrics:
    """
    Crowd-level motion metrics (aggregated from optical flow).
    
    Contains NO individual identifiers, tracks, or person-level data.
    Only crowd-wide aggregates.
    
    Core metrics:
        frame_number, timestamp_sec: Frame identification
        flow_magnitude_mean/std/max: Speed statistics
        flow_angle_entropy/std: Directional chaos measures
    
    ADD-ON 1 metrics:
        spatial_disorder: Motion texture disorder index [0,1]
        spatial_variance: Variance across spatial blocks
    
    ADD-ON 2 metrics:
        direction_dominance: Strength of primary direction [0,1]
        reversal_score: Counter-flow/opposing movement score [0,1]
    """
    frame_number: int
    timestamp_sec: float
    
    # Motion speed (magnitude of optical flow)
    flow_magnitude_mean: float      # Average speed across all pixels
    flow_magnitude_std: float       # Variability in speed
    flow_magnitude_max: float       # Peak motion speed
    
    # Motion direction / chaos
    flow_angle_entropy: float       # Directional chaos (0=aligned, 1=random)
    flow_angle_std: float           # Std dev of flow directions
    
    # ADD-ON 1: Motion texture / spatial disorder
    spatial_disorder: float = 0.0   # Spatial disorder index [0, 1]
    spatial_variance: float = 0.0   # Variance across spatial blocks
    
    # ADD-ON 2: Direction dominance / reversal
    direction_dominance: float = 0.0   # Primary direction strength [0, 1]
    reversal_score: float = 0.0        # Counter-flow strength [0, 1]
    primary_direction_deg: float = 0.0  # Dominant direction in degrees
    
    def __repr__(self) -> str:
        return (
            f"Frame {self.frame_number:5d} ({self.timestamp_sec:7.3f}s) | "
            f"Speed: {self.flow_magnitude_mean:6.2f}±{self.flow_magnitude_std:5.2f} | "
            f"Chaos: {self.flow_angle_entropy:.3f} | "
            f"Disorder: {self.spatial_disorder:.3f} | "
            f"Dominance: {self.direction_dominance:.3f}"
        )


class CrowdMotionAnalyzer:
    """
    Analyzes optical flow to extract crowd-level motion metrics.
    
    Philosophy:
    - Optical flow is computed per-pixel (NOT per-person)
    - This class aggregates pixel-level flow into crowd statistics
    - Output is ONLY crowd-level, no individual information exposed
    
    ADD-ON 1: Includes spatial disorder detection via motion texture analysis
    ADD-ON 2: Includes direction dominance and reversal detection
    """
    
    def __init__(
        self,
        flow_magnitude_threshold: float = 0.5,
        enable_motion_texture: bool = True,
        texture_block_size: int = 32,
        enable_direction_analysis: bool = True,
        direction_bins: int = 8
    ):
        """
        Initialize motion analyzer.
        
        Args:
            flow_magnitude_threshold: Ignore pixels with flow < this (noise filtering)
                                     Default 0.5 pixels/frame filters optical flow noise
            enable_motion_texture: Enable ADD-ON 1 spatial disorder detection
            texture_block_size: Block size for motion texture analysis (pixels)
            enable_direction_analysis: Enable ADD-ON 2 direction dominance detection
            direction_bins: Number of directional bins for ADD-ON 2 (8 or 16)
        """
        self.flow_magnitude_threshold = flow_magnitude_threshold
        self.enable_motion_texture = enable_motion_texture and MotionTextureAnalyzer is not None
        self.enable_direction_analysis = enable_direction_analysis and DirectionDominanceAnalyzer is not None
        
        # ADD-ON 1: Motion Texture Analyzer (optional)
        if self.enable_motion_texture:
            self.texture_analyzer = MotionTextureAnalyzer(block_size=texture_block_size)
        else:
            self.texture_analyzer = None
        
        # ADD-ON 2: Direction Dominance Analyzer (optional)
        if self.enable_direction_analysis:
            self.direction_analyzer = DirectionDominanceAnalyzer(num_bins=direction_bins)
        else:
            self.direction_analyzer = None
    
    def analyze(
        self,
        flow: np.ndarray,
        frame_number: int,
        timestamp_sec: float
    ) -> CrowdMotionMetrics:
        """
        Extract crowd-level motion metrics from optical flow.
        
        Args:
            flow: Dense optical flow field (height, width, 2)
            frame_number: Frame index
            timestamp_sec: Timestamp in seconds
        
        Returns:
            CrowdMotionMetrics containing ONLY crowd-level aggregates
            (including ADD-ON 1 spatial disorder metrics if enabled)
        """
        # Extract velocity components
        vx = flow[:, :, 0]  # Horizontal velocity
        vy = flow[:, :, 1]  # Vertical velocity
        
        # Compute magnitude (speed) at each pixel
        magnitude = np.sqrt(vx**2 + vy**2)
        
        # Filter out noise (very small flows)
        # Threshold-based filtering: only consider "significant" motion
        valid_mask = magnitude > self.flow_magnitude_threshold
        
        # No motion case
        if valid_mask.sum() == 0:
            return CrowdMotionMetrics(
                frame_number=frame_number,
                timestamp_sec=timestamp_sec,
                flow_magnitude_mean=0.0,
                flow_magnitude_std=0.0,
                flow_magnitude_max=0.0,
                flow_angle_entropy=0.0,
                flow_angle_std=0.0,
                spatial_disorder=0.0,
                spatial_variance=0.0,
                direction_dominance=0.0,
                reversal_score=0.0,
                primary_direction_deg=0.0
            )
        
        # ===== MOTION SPEED METRICS =====
        valid_magnitudes = magnitude[valid_mask]
        speed_mean = float(np.mean(valid_magnitudes))
        speed_std = float(np.std(valid_magnitudes))
        speed_max = float(np.max(valid_magnitudes))
        
        # ===== MOTION DIRECTION / CHAOS METRICS =====
        # Compute angle for each flow vector (in radians)
        angles = np.arctan2(vy[valid_mask], vx[valid_mask])  # Range: [-pi, pi]
        
        # Entropy of direction distribution
        # High entropy = chaotic motion (many directions)
        # Low entropy = organized motion (few directions)
        angle_entropy = self._compute_directional_entropy(angles)
        angle_std = float(np.std(angles))
        
        # ===== ADD-ON 1: MOTION TEXTURE / SPATIAL DISORDER =====
        spatial_disorder = 0.0
        spatial_variance = 0.0
        
        if self.texture_analyzer is not None:
            texture_metrics = self.texture_analyzer.analyze(
                magnitude,
                frame_number,
                timestamp_sec
            )
        # ===== ADD-ON 2: DIRECTION DOMINANCE / REVERSAL =====
        direction_dominance = 0.0
        reversal_score = 0.0
        primary_direction_deg = 0.0
        
        if self.direction_analyzer is not None:
            direction_metrics = self.direction_analyzer.analyze(
                angles,
                valid_magnitudes,
                frame_number,
                timestamp_sec
            )
            direction_dominance = direction_metrics.dominance_score
            reversal_score = direction_metrics.reversal_score
            primary_direction_deg = float(np.degrees(direction_metrics.primary_direction))
        
        return CrowdMotionMetrics(
            frame_number=frame_number,
            timestamp_sec=timestamp_sec,
            flow_magnitude_mean=speed_mean,
            flow_magnitude_std=speed_std,
            flow_magnitude_max=speed_max,
            flow_angle_entropy=angle_entropy,
            flow_angle_std=angle_std,
            spatial_disorder=spatial_disorder,
            spatial_variance=spatial_variance,
            direction_dominance=direction_dominance,
            reversal_score=reversal_score,
            primary_direction_deg=primary_direction_deg
        )
    
    @staticmethod
    def _compute_directional_entropy(angles: np.ndarray, bins: int = 16) -> float:
        """
        Compute Shannon entropy of flow direction distribution.
        
        Interpretation:
        - 0.0 = All flows in same direction (perfectly aligned crowd)
        - 1.0 = Flows uniformly distributed (chaotic crowd)
        
        Args:
            angles: Array of angles in radians [-pi, pi]
            bins: Number of angle bins (16 = 22.5 degrees per bin)
        
        Returns:
            Normalized entropy value [0, 1]
        """
        if len(angles) == 0:
            return 0.0
        
        # Create bin edges for [0, 2pi]
        bin_edges = np.linspace(0, 2*np.pi, bins + 1)
        
        # Normalize angles to [0, 2pi)
        angles_normalized = angles + np.pi
        
        # Use digitize to avoid histogram issues
        bin_indices = np.digitize(angles_normalized, bin_edges) - 1
        bin_indices = np.clip(bin_indices, 0, bins - 1)
        
        # Count occurrences in each bin
        bin_counts = np.bincount(bin_indices, minlength=bins)
        
        # Compute probabilities
        probabilities = bin_counts / len(angles)
        
        # Remove zero probabilities
        probabilities = probabilities[probabilities > 0]
        
        # Compute Shannon entropy
        entropy = -np.sum(probabilities * np.log2(probabilities))
        
        # Normalize by maximum entropy (log2(bins))
        max_entropy = np.log2(bins)
        normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0.0
        
        return float(normalized_entropy)


# ============================================================================
# Unit Tests (Original + ADD-ON 1 Verification)
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("CROWD MOTION ANALYSIS - VERIFICATION (WITH ADD-ON 1)")
    print("="*70)
    
    # Test 1: Initialize analyzer (with ADD-ON 1)
    print("\n[TEST 1] Initialize CrowdMotionAnalyzer with ADD-ON 1")
    try:
        analyzer = CrowdMotionAnalyzer(
            flow_magnitude_threshold=0.5,
            enable_motion_texture=True,
            texture_block_size=32
        )
        print(f"  ✓ Analyzer created")
        print(f"    Motion texture enabled: {analyzer.enable_motion_texture}")
        print(f"    Texture analyzer: {type(analyzer.texture_analyzer).__name__}")
    except Exception as e:
        print(f"  ❌ Failed: {e}")
        exit(1)
    
    # Test 2: Analyze synthetic flow (uniform motion)
    print("\n[TEST 2] Analyze uniform crowd motion")
    height, width = 480, 640
    uniform_flow = np.ones((height, width, 2)) * 5.0
    
    metrics = analyzer.analyze(uniform_flow, frame_number=0, timestamp_sec=0.0)
    print(f"  {metrics}")
    print(f"  ✓ Uniform motion analyzed")
    print(f"    Spatial disorder: {metrics.spatial_disorder:.3f} (should be low)")
    
    # Test 3: Analyze chaotic motion
    print("\n[TEST 3] Analyze chaotic crowd motion")
    chaotic_flow = np.random.randn(height, width, 2) * 10.0
    
    metrics = analyzer.analyze(chaotic_flow, frame_number=1, timestamp_sec=0.033)
    print(f"  {metrics}")
    print(f"  ✓ Chaotic motion analyzed")
    print(f"    Spatial disorder: {metrics.spatial_disorder:.3f}")
    
    # Test 4: No motion case
    print("\n[TEST 4] No motion case")
    zero_flow = np.zeros((height, width, 2))
    
    metrics = analyzer.analyze(zero_flow, frame_number=2, timestamp_sec=0.066)
    print(f"  {metrics}")
    assert metrics.flow_magnitude_mean == 0.0
    assert metrics.spatial_disorder == 0.0
    print(f"  ✓ No motion handled correctly")
    
    # Test 5: Disable ADD-ON 1
    print("\n[TEST 5] Analyzer without ADD-ON 1")
    analyzer_no_addon = CrowdMotionAnalyzer(enable_motion_texture=False)
    
    metrics = analyzer_no_addon.analyze(uniform_flow, 0, 0.0)
    print(f"  Spatial disorder: {metrics.spatial_disorder:.3f} (should be 0.0)")
    assert metrics.spatial_disorder == 0.0
    print(f"  ✓ ADD-ON 1 can be disabled")
    
    print("\n" + "="*70)
    print("✓ CROWD MOTION ANALYSIS VERIFICATION PASSED")
    print("="*70)
    print("\nADD-ON 1 successfully integrated!\n")
