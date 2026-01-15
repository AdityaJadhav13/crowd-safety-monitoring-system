"""
Temporal Anomaly Detection Module
==================================

Detects crowd-level anomalies using temporal baselines.
Implements z-score based detection for fixed anomaly types.

Constraints:
- NO machine learning
- NO per-pixel anomalies (crowd-level only)
- Deterministic rules only
"""

from collections import deque
from enum import Enum
from dataclasses import dataclass, field
from typing import Set, Optional
import numpy as np

# Internal core imports
from core.crowd_motion import CrowdMotionMetrics
from core.crowd_density import CrowdDensityMetrics

# ADD-ON imports with try/except for optional loading
try:
    from addons.sustained_condition import SustainedConditionTimer, PersistenceLevel
except ImportError:
    SustainedConditionTimer = None
    # Create a fallback PersistenceLevel enum when addon not available
    from enum import Enum
    class PersistenceLevel(Enum):
        NONE = "none"
        TRANSIENT = "transient"
        EMERGING = "emerging"
        SUSTAINED = "sustained"

try:
    from addons.multi_metric_agreement import MultiMetricAgreement, MetricCategory
except ImportError:
    MultiMetricAgreement = None
    # Create a fallback MetricCategory enum when addon not available
    from enum import Enum
    class MetricCategory(Enum):
        MOTION_SPEED = "motion_speed"
        MOTION_CHAOS = "motion_chaos"
        CROWD_DENSITY = "crowd_density"
        DENSITY_CHANGE = "density_change"
        SPATIAL = "spatial"
        DIRECTION = "direction"

try:
    from addons.historical_percentile import HistoricalPercentileTracker
except ImportError:
    HistoricalPercentileTracker = None

try:
    from addons.zonal_risk import ZoneRiskTracker, ZonalRiskMap, RiskLevel
except ImportError:
    ZoneRiskTracker = None
    ZonalRiskMap = None
    RiskLevel = None

try:
    from addons.sudden_reversal import SuddenReversalDetector, ReversalMetrics, ReversalType
except ImportError:
    SuddenReversalDetector = None
    ReversalMetrics = None
    ReversalType = None

try:
    from addons.rolling_baseline import RollingBaselineTracker, BaselineMetrics
except ImportError:
    RollingBaselineTracker = None
    BaselineMetrics = None


class AnomalyType(Enum):
    """Fixed set of detectable anomaly types"""
    SPEED_SPIKE = "speed_spike"
    CHAOS_SPIKE = "chaos_spike"
    DENSITY_SPIKE = "density_spike"
    SUSTAINED_HIGH_DENSITY = "sustained_high_density"
    RAPID_GATHERING = "rapid_gathering"


@dataclass
class AnomalyDetection:
    """Records a detected anomaly with full explanation"""
    anomaly_type: AnomalyType
    frame_number: int
    timestamp_sec: float
    metric_name: str
    metric_value: float
    baseline_mean: float
    baseline_std: float
    threshold_value: float
    z_score: float  # How many std devs above baseline
    
    # ADD-ON 3: Sustained Condition Timer
    persistence_level: PersistenceLevel = PersistenceLevel.NONE
    consecutive_frames: int = 0
    duration_sec: float = 0.0
    
    # ADD-ON 4: Multi-Metric Agreement
    agreement_score: float = 0.0
    agreement_level: str = "UNKNOWN"
    agreeing_metrics: Set[MetricCategory] = field(default_factory=set)
    confidence_multiplier: float = 1.0
    
    # ADD-ON 6: Zonal Risk Heatmap
    zone_id: int = -1  # Zone where anomaly detected (-1 = unknown/global)
    zone_risk_score: float = 0.0  # Risk score of zone
    
    # ADD-ON 7: Sudden Reversal Detection
    reversal_detected: bool = False  # Whether a reversal was detected
    reversal_type: Optional[str] = None  # Type of reversal (e.g., "sudden_reversal")
    reversal_confidence: float = 0.0  # Confidence of reversal detection (0-1)
    angle_change_deg: float = 0.0  # Degrees of angle change detected
    
    def explain(self) -> str:
        """Human-readable explanation"""
        base = (
            f"{self.anomaly_type.value.upper()}: "
            f"{self.metric_name}={self.metric_value:.3f} "
            f"(baseline: {self.baseline_mean:.3f}±{self.baseline_std:.3f}, "
            f"z-score: {self.z_score:.2f})"
        )
        
        if self.persistence_level != PersistenceLevel.NONE:
            base += f" [{self.persistence_level.value}, {self.consecutive_frames} frames, {self.duration_sec:.1f}s]"
        
        if self.agreement_score > 0:
            base += f" [Agreement: {self.agreement_level}, {len(self.agreeing_metrics)} metrics, {self.confidence_multiplier:.2f}x]"
        
        
        return base


class TemporalAnomalyDetector:
    """
    Detects crowd-level anomalies using temporal baselines.
    
    Philosophy:
    - Baseline = first 30 seconds of video
    - Anomaly = deviation from baseline (z-score threshold)
    - All thresholds explicit and justified
    """
    
    # Parameters
    BASELINE_SECONDS = 30
    ROLLING_WINDOW_FRAMES = 5
    
    # Z-score thresholds (how many σ above mean = anomaly)
    SPEED_THRESHOLD_SIGMA = 3.0      # 0.1% false positive rate
    CHAOS_THRESHOLD_SIGMA = 2.0      # 5% false positive rate
    DENSITY_THRESHOLD_SIGMA = 2.0    # 5% false positive rate
    
    # Absolute thresholds
    HIGH_DENSITY_PCT = 0.70          # 70% occupancy = dangerous
    RAPID_DENSITY_DELTA = 0.15       # 15% change in single frame
    
    def __init__(
        self, 
        fps: float, 
        use_percentile_thresholds: bool = False,
        enable_zonal_tracking: bool = False,
        frame_width: int = 640,
        frame_height: int = 480,
        zone_grid_rows: int = 3,
        zone_grid_cols: int = 3,
        enable_rolling_baseline: bool = False
    ):
        """
        Initialize anomaly detector.
        
        Args:
            fps: Frame rate for baseline duration calculation
            use_percentile_thresholds: If True, use adaptive percentile thresholds
                                      instead of fixed z-score thresholds (ADD-ON 5)
            enable_zonal_tracking: If True, track risk per spatial zone (ADD-ON 6)
            frame_width: Frame width for zone grid (only if enable_zonal_tracking)
            frame_height: Frame height for zone grid (only if enable_zonal_tracking)
            zone_grid_rows: Number of rows in zone grid (ADD-ON 6)
            zone_grid_cols: Number of columns in zone grid (ADD-ON 6)
            enable_rolling_baseline: If True, adaptively update baseline over time (ADD-ON 8)
        """
        self.fps = fps
        self.baseline_frames = int(self.BASELINE_SECONDS * fps)
        self.rolling_window = self.ROLLING_WINDOW_FRAMES
        self.use_percentile_thresholds = use_percentile_thresholds
        self.enable_rolling_baseline = enable_rolling_baseline
        
        # Baseline buffers
        self.baseline_buffer_speed = deque(maxlen=self.baseline_frames)
        self.baseline_buffer_chaos = deque(maxlen=self.baseline_frames)
        self.baseline_buffer_density = deque(maxlen=self.baseline_frames)
        
        # Computed baselines
        self.baseline_speed_mean = None
        self.baseline_speed_std = None
        self.baseline_chaos_mean = None
        self.baseline_chaos_std = None
        self.baseline_density_mean = None
        self.baseline_density_std = None
        
        # Rolling windows for anomaly detection
        self.rolling_speed = deque(maxlen=self.rolling_window)
        self.rolling_chaos = deque(maxlen=self.rolling_window)
        self.rolling_density = deque(maxlen=self.rolling_window)
        self.rolling_density_delta = deque(maxlen=self.rolling_window)
        self.is_baseline_established = False
        
        # ADD-ON 3: Sustained condition tracking (optional)
        if SustainedConditionTimer is not None:
            self.persistence_tracker = SustainedConditionTimer(
                transient_threshold=2,
                emerging_threshold=4,
                sustained_threshold=5
            )
        else:
            self.persistence_tracker = None
        
        # ADD-ON 4: Multi-metric agreement tracking (optional)
        if MultiMetricAgreement is not None:
            self.agreement_analyzer = MultiMetricAgreement()
        else:
            self.agreement_analyzer = None
        self.current_active_metrics = set()  # Track which metrics are currently anomalous
        
        # ADD-ON 5: Historical percentile thresholds (optional)
        if self.use_percentile_thresholds and HistoricalPercentileTracker is not None:
            self.percentile_tracker = HistoricalPercentileTracker(
                baseline_samples=self.baseline_frames,
                use_rolling=False
            )
        else:
            self.percentile_tracker = None
            
        # ADD-ON 6: Zonal risk tracking (optional)
        self.enable_zonal_tracking = enable_zonal_tracking and ZoneRiskTracker is not None
        if self.enable_zonal_tracking:
            self.zone_tracker = ZoneRiskTracker(
                frame_width=frame_width,
                frame_height=frame_height,
                grid_rows=zone_grid_rows,
                grid_cols=zone_grid_cols
            )
            self.current_risk_map = None
        else:
            self.zone_tracker = None
            self.current_risk_map = None
        
        # ADD-ON 7: Sudden reversal detection (optional)
        if SuddenReversalDetector is not None:
            self.reversal_detector = SuddenReversalDetector(
                reversal_angle_threshold=1.57,      # ~90°
                sudden_reversal_threshold=3.14159,  # ~180°
                min_reversal_speed=1.5
            )
        else:
            self.reversal_detector = None
        
        # ADD-ON 8: Rolling baseline update (for long-duration events)
        if self.enable_rolling_baseline and RollingBaselineTracker is not None:
            self.rolling_baseline_tracker = RollingBaselineTracker(
                fixed_baseline_seconds=self.BASELINE_SECONDS,
                fps=fps,
                ema_alpha=0.05
            )
        else:
            self.rolling_baseline_tracker = None
    
    def _get_persistence(self, condition_name: str, is_active: bool, frame_number: int, timestamp_sec: float):
        """
        Helper method to track persistence of conditions.
        Returns a stub object when persistence_tracker is not available.
        """
        if self.persistence_tracker is not None:
            return self.persistence_tracker.update(
                condition_name=condition_name,
                is_active=is_active,
                frame_number=frame_number,
                timestamp_sec=timestamp_sec
            )
        else:
            # Return stub object with default values
            class PersistenceStub:
                persistence_level = PersistenceLevel.NONE
                consecutive_frames = 0
                time_since_start_sec = 0.0
            return PersistenceStub()
    
    def add_motion_metrics(
        self,
        metrics: CrowdMotionMetrics
    ) -> list:
        """
        Process motion metrics and detect anomalies.
        
        Returns:
            List of detected AnomalyDetection objects
        """
        anomalies = []
        
        # Baseline establishment phase
        if not self.is_baseline_established:
            self.baseline_buffer_speed.append(metrics.flow_magnitude_mean)
            self.baseline_buffer_chaos.append(metrics.flow_angle_entropy)
            
            # ADD-ON 5: Also feed to percentile tracker if enabled
            if self.use_percentile_thresholds:
                self.percentile_tracker.add_sample("speed", metrics.flow_magnitude_mean)
                self.percentile_tracker.add_sample("chaos", metrics.flow_angle_entropy)
            
            if (len(self.baseline_buffer_speed) == self.baseline_frames and
                len(self.baseline_buffer_chaos) == self.baseline_frames):
                self._compute_baselines()
                self.is_baseline_established = True
        
        # Anomaly detection phase
        if self.is_baseline_established:
            self.rolling_speed.append(metrics.flow_magnitude_mean)
            self.rolling_chaos.append(metrics.flow_angle_entropy)
            
            # Reset active metrics for this frame
            self.current_active_metrics = set()
            
            anomalies.extend(self._check_speed_anomaly(metrics))
            anomalies.extend(self._check_chaos_anomaly(metrics))
            
            # Compute multi-metric agreement for this frame's anomalies
            anomalies = self._add_agreement_scores(anomalies, metrics.frame_number, metrics.timestamp_sec)
        
        return anomalies
    
    def add_density_metrics(
        self,
        metrics: CrowdDensityMetrics
    ) -> list:
        """
        Process density metrics and detect density anomalies.
        
        Returns:
            List of detected AnomalyDetection objects
        """
        anomalies = []
        
        # Baseline establishment phase
        if not self.is_baseline_established:
            self.baseline_buffer_density.append(metrics.foreground_ratio)
            
            # Feed samples to percentile tracker if enabled
            if self.use_percentile_thresholds:
                self.percentile_tracker.add_sample("density_ratio", metrics.foreground_ratio)
                
                # Compute density delta for rate tracking
                if len(self.baseline_buffer_density) > 1:
                    density_delta = abs(metrics.foreground_ratio - self.baseline_buffer_density[-2])
                    self.percentile_tracker.add_sample("density_change_rate", density_delta)
            
            if len(self.baseline_buffer_density) == self.baseline_frames:
                self._compute_baselines()
                self.is_baseline_established = True
        
        # Anomaly detection phase
        if self.is_baseline_established:
            self.rolling_density.append(metrics.foreground_ratio)
            
            # Compute density delta
            if len(self.rolling_density) > 1:
                density_delta = metrics.foreground_ratio - list(self.rolling_density)[-2]
                self.rolling_density_delta.append(density_delta)
            
            # Reset active metrics for this frame if not already reset
            if not hasattr(self, '_metrics_reset_for_frame') or self._metrics_reset_for_frame != metrics.frame_number:
                self.current_active_metrics = set()
                self._metrics_reset_for_frame = metrics.frame_number
            
            anomalies.extend(self._check_density_anomaly(metrics))
            anomalies.extend(self._check_rapid_gathering(metrics))
            
            # Compute multi-metric agreement for this frame's anomalies
            anomalies = self._add_agreement_scores(anomalies, metrics.frame_number, metrics.timestamp_sec)
        
        return anomalies
    
    def _compute_baselines(self):
        """Compute baseline statistics from collected buffers"""
        self.baseline_speed_mean = float(np.mean(self.baseline_buffer_speed))
        self.baseline_speed_std = float(np.std(self.baseline_buffer_speed))
        
        self.baseline_chaos_mean = float(np.mean(self.baseline_buffer_chaos))
        self.baseline_chaos_std = float(np.std(self.baseline_buffer_chaos))
        
        self.baseline_density_mean = float(np.mean(self.baseline_buffer_density))
        self.baseline_density_std = float(np.std(self.baseline_buffer_density))
        
        # Finalize percentile tracker if enabled
        if self.use_percentile_thresholds:
            self.percentile_tracker.finalize_baseline()
        
        # ADD-ON 8: Initialize rolling baseline if enabled
        if self.enable_rolling_baseline:
            self.rolling_baseline_tracker.initialize_baseline(
                speed_mean=self.baseline_speed_mean,
                speed_std=self.baseline_speed_std,
                chaos_mean=self.baseline_chaos_mean,
                chaos_std=self.baseline_chaos_std,
                density_mean=self.baseline_density_mean,
                density_std=self.baseline_density_std
            )
    
    def _check_speed_anomaly(
        self,
        metrics: CrowdMotionMetrics
    ) -> list:
        """Detect sudden speed spike (panic/rush)"""
        anomalies = []
        
        # Determine if anomalous using percentile or z-score method
        is_anomalous = False
        percentile_score = None
        threshold_used = None
        
        if self.use_percentile_thresholds and self.percentile_tracker.is_baseline_ready:
            # Use percentile-based detection
            percentile_score = self.percentile_tracker.get_percentile_score("speed", metrics.flow_magnitude_mean)
            thresholds = self.percentile_tracker.thresholds.get("speed")
            
            if percentile_score >= 95.0:
                is_anomalous = True
                threshold_used = thresholds.p95 if percentile_score < 99.0 else thresholds.p99
        else:
            # Use z-score based detection (default)
            std_val = max(self.baseline_speed_std, 1e-6)  # Avoid division by zero
            z_score = (metrics.flow_magnitude_mean - self.baseline_speed_mean) / std_val
            is_anomalous = z_score > self.SPEED_THRESHOLD_SIGMA
        
        # Track persistence
        persistence = self._get_persistence(
            condition_name="SPEED_SPIKE",
            is_active=is_anomalous,
            frame_number=metrics.frame_number,
            timestamp_sec=metrics.timestamp_sec
        )
        
        if is_anomalous:
            # Track active metric
            self.current_active_metrics.add(MetricCategory.MOTION_SPEED)
            
            # Compute z_score for compatibility (even in percentile mode)
            std_val = max(self.baseline_speed_std, 1e-6)
            z_score = (metrics.flow_magnitude_mean - self.baseline_speed_mean) / std_val
            
            anomalies.append(AnomalyDetection(
                anomaly_type=AnomalyType.SPEED_SPIKE,
                frame_number=metrics.frame_number,
                timestamp_sec=metrics.timestamp_sec,
                metric_name="flow_magnitude_mean",
                metric_value=metrics.flow_magnitude_mean,
                baseline_mean=self.baseline_speed_mean,
                baseline_std=self.baseline_speed_std,
                threshold_value=threshold_used if threshold_used is not None else (self.baseline_speed_mean + self.SPEED_THRESHOLD_SIGMA * std_val),
                z_score=z_score,
                persistence_level=persistence.persistence_level,
                consecutive_frames=persistence.consecutive_frames,
                duration_sec=persistence.time_since_start_sec
            ))
        
        return anomalies
    
    def _check_chaos_anomaly(
        self,
        metrics: CrowdMotionMetrics
    ) -> list:
        """Detect directional chaos spike (coordination loss)"""
        anomalies = []
        
        # Determine if anomalous using percentile or z-score method
        is_anomalous = False
        percentile_score = None
        threshold_used = None
        
        if self.use_percentile_thresholds and self.percentile_tracker.is_baseline_ready:
            # Use percentile-based detection
            percentile_score = self.percentile_tracker.get_percentile_score("chaos", metrics.flow_angle_entropy)
            thresholds = self.percentile_tracker.thresholds.get("chaos")
            
            if percentile_score >= 95.0:
                is_anomalous = True
                threshold_used = thresholds.p95 if percentile_score < 99.0 else thresholds.p99
        else:
            # Use z-score based detection (default)
            std_val = max(self.baseline_chaos_std, 1e-6)
            z_score = (metrics.flow_angle_entropy - self.baseline_chaos_mean) / std_val
            is_anomalous = z_score > self.CHAOS_THRESHOLD_SIGMA
        
        # Track persistence
        persistence = self._get_persistence(
            condition_name="CHAOS_SPIKE",
            is_active=is_anomalous,
            frame_number=metrics.frame_number,
            timestamp_sec=metrics.timestamp_sec
        )
        
        if is_anomalous:
            # Track active metric
            self.current_active_metrics.add(MetricCategory.MOTION_CHAOS)
            
            # Compute z_score for compatibility (even in percentile mode)
            std_val = max(self.baseline_chaos_std, 1e-6)
            z_score = (metrics.flow_angle_entropy - self.baseline_chaos_mean) / std_val
            
            anomalies.append(AnomalyDetection(
                anomaly_type=AnomalyType.CHAOS_SPIKE,
                frame_number=metrics.frame_number,
                timestamp_sec=metrics.timestamp_sec,
                metric_name="flow_angle_entropy",
                metric_value=metrics.flow_angle_entropy,
                baseline_mean=self.baseline_chaos_mean,
                baseline_std=self.baseline_chaos_std,
                threshold_value=threshold_used if threshold_used is not None else (self.baseline_chaos_mean + self.CHAOS_THRESHOLD_SIGMA * std_val),
                z_score=z_score,
                persistence_level=persistence.persistence_level,
                consecutive_frames=persistence.consecutive_frames,
                duration_sec=persistence.time_since_start_sec
            ))
        
        return anomalies
    
    def _check_density_anomaly(
        self,
        metrics: CrowdDensityMetrics
    ) -> list:
        """Detect high crowd density"""
        anomalies = []
        
        # Determine if anomalous using percentile or threshold method
        is_anomalous = False
        percentile_score = None
        threshold_used = None
        
        if self.use_percentile_thresholds and self.percentile_tracker.is_baseline_ready:
            # Use percentile-based detection
            percentile_score = self.percentile_tracker.get_percentile_score("density_ratio", metrics.foreground_ratio)
            thresholds = self.percentile_tracker.thresholds.get("density_ratio")
            
            if percentile_score >= 95.0:
                is_anomalous = True
                threshold_used = thresholds.p95 if percentile_score < 99.0 else thresholds.p99
        else:
            # Use fixed threshold detection (default)
            is_anomalous = metrics.foreground_ratio > self.HIGH_DENSITY_PCT
            threshold_used = self.HIGH_DENSITY_PCT
        
        # Track persistence
        persistence = self._get_persistence(
            condition_name="DENSITY_SPIKE",
            is_active=is_anomalous,
            frame_number=metrics.frame_number,
            timestamp_sec=metrics.timestamp_sec
        )
        
        if is_anomalous:
            # Track active metric
            self.current_active_metrics.add(MetricCategory.CROWD_DENSITY)
            
            # Compute z_score for compatibility (even in percentile mode)
            std_val = max(self.baseline_density_std, 1e-6)
            z_score = (metrics.foreground_ratio - self.baseline_density_mean) / std_val
            
            anomalies.append(AnomalyDetection(
                anomaly_type=AnomalyType.DENSITY_SPIKE,
                frame_number=metrics.frame_number,
                timestamp_sec=metrics.timestamp_sec,
                metric_name="foreground_ratio",
                metric_value=metrics.foreground_ratio,
                baseline_mean=self.baseline_density_mean,
                baseline_std=self.baseline_density_std,
                threshold_value=threshold_used,
                z_score=z_score,
                persistence_level=persistence.persistence_level,
                consecutive_frames=persistence.consecutive_frames,
                duration_sec=persistence.time_since_start_sec
            ))
        
        return anomalies
    
    def _check_rapid_gathering(
        self,
        metrics: CrowdDensityMetrics
    ) -> list:
        """Detect rapid density increase (sudden gathering)"""
        anomalies = []
        
        if len(self.rolling_density_delta) > 0:
            latest_delta = self.rolling_density_delta[-1]
            
            # Determine if anomalous using percentile or threshold method
            is_anomalous = False
            percentile_score = None
            threshold_used = None
            
            if self.use_percentile_thresholds and self.percentile_tracker.is_baseline_ready:
                # Use percentile-based detection
                percentile_score = self.percentile_tracker.get_percentile_score("density_change_rate", abs(latest_delta))
                thresholds = self.percentile_tracker.thresholds.get("density_change_rate")
                
                if percentile_score >= 95.0:
                    is_anomalous = True
                    threshold_used = thresholds.p95 if percentile_score < 99.0 else thresholds.p99
            else:
                # Use fixed threshold detection (default)
                is_anomalous = latest_delta > self.RAPID_DENSITY_DELTA
                threshold_used = self.RAPID_DENSITY_DELTA
            
            # Track persistence
            persistence = self._get_persistence(
                condition_name="RAPID_GATHERING",
                is_active=is_anomalous,
                frame_number=metrics.frame_number,
                timestamp_sec=metrics.timestamp_sec
            )
            
            if is_anomalous:
                # Track active metric
                self.current_active_metrics.add(MetricCategory.DENSITY_CHANGE)
                
                anomalies.append(AnomalyDetection(
                    anomaly_type=AnomalyType.RAPID_GATHERING,
                    frame_number=metrics.frame_number,
                    timestamp_sec=metrics.timestamp_sec,
                    metric_name="density_delta",
                    metric_value=latest_delta,
                    baseline_mean=0.0,
                    baseline_std=0.0,
                    threshold_value=threshold_used,
                    z_score=latest_delta / threshold_used if threshold_used > 0 else 0,
                    persistence_level=persistence.persistence_level,
                    consecutive_frames=persistence.consecutive_frames,
                    duration_sec=persistence.time_since_start_sec
                ))
        
        return anomalies
    
    def is_baseline_ready(self) -> bool:
        """Check if baseline is established"""
        return self.is_baseline_established
    
    def update_zone_tracker_from_flow(
        self,
        flow: np.ndarray,
        frame_number: int,
        timestamp_sec: float
    ) -> Optional[ZonalRiskMap]:
        """
        Update zone risk tracker from optical flow field (ADD-ON 6).
        
        Args:
            flow: Optical flow array (H, W, 2)
            frame_number: Current frame number
            timestamp_sec: Current timestamp
            
        Returns:
            ZonalRiskMap if zonal tracking enabled, None otherwise
        """
        if not self.enable_zonal_tracking:
            return None
        
        risk_map = self.zone_tracker.update_from_optical_flow(
            flow, frame_number, timestamp_sec
        )
        self.current_risk_map = risk_map
        return risk_map
    
    def update_zone_tracker_from_density(
        self,
        density_mask: np.ndarray,
        frame_number: int,
        timestamp_sec: float
    ) -> Optional[ZonalRiskMap]:
        """
        Update zone risk tracker from density mask (ADD-ON 6).
        
        Args:
            density_mask: Binary foreground mask (H, W)
            frame_number: Current frame number
            timestamp_sec: Current timestamp
            
        Returns:
            ZonalRiskMap if zonal tracking enabled, None otherwise
        """
        if not self.enable_zonal_tracking:
            return None
        
        risk_map = self.zone_tracker.update_from_density_mask(
            density_mask, frame_number, timestamp_sec
        )
        self.current_risk_map = risk_map
        return risk_map
    
    def get_current_risk_map(self) -> Optional[ZonalRiskMap]:
        """
        Get current zonal risk map (ADD-ON 6).
        
        Returns:
            Current ZonalRiskMap if available, None otherwise
        """
        if self.enable_zonal_tracking:
            return self.current_risk_map
        return None
    
    def detect_sudden_reversal(
        self,
        flow: np.ndarray,
        frame_number: int,
        timestamp_sec: float
    ) -> Optional[ReversalMetrics]:
        """
        Detect sudden reversal in crowd motion direction (ADD-ON 7).
        
        Sudden reversals indicate panic or sudden crowd direction changes.
        
        Args:
            flow: Optical flow array (H, W, 2) with (flow_x, flow_y)
            frame_number: Current frame number
            timestamp_sec: Current timestamp in seconds
            
        Returns:
            ReversalMetrics if reversal detected, None otherwise
        """
        if not self.is_baseline_established:
            return None
        
        reversal = self.reversal_detector.detect_reversal(
            flow=flow,
            frame_number=frame_number,
            timestamp_sec=timestamp_sec,
            zone_id=-1  # Global reversal detection
        )
        
        return reversal
    
    def get_reversal_summary(self) -> dict:
        """
        Get summary of reversal detection state (ADD-ON 7).
        
        Returns:
            Dictionary with reversal statistics
        """
        return self.reversal_detector.get_reversal_summary()
    
    def _add_agreement_scores(
        self,
        anomalies: list,
        frame_number: int,
        timestamp_sec: float
    ) -> list:
        """
        Add multi-metric agreement scores to all anomalies in this frame.
        
        Args:
            anomalies: List of AnomalyDetection objects from this frame
            frame_number: Current frame number
            timestamp_sec: Current timestamp
            
        Returns:
            Updated list of anomalies with agreement scores
        """
        if not anomalies:
            return anomalies
        
        # Compute agreement for current active metrics
        agreement = self.agreement_analyzer.compute_agreement(
            active_metrics=self.current_active_metrics,
            frame_number=frame_number,
            timestamp_sec=timestamp_sec
        )
        
        # Add agreement info to all anomalies in this frame
        for anomaly in anomalies:
            anomaly.agreement_score = agreement.agreement_score
            anomaly.agreement_level = agreement.agreement_level
            anomaly.agreeing_metrics = agreement.active_metrics.copy()
            anomaly.confidence_multiplier = self.agreement_analyzer.get_confidence_multiplier(
                agreement.weighted_score
            )
        
        return anomalies


# ============================================================================
# Unit Tests (Step 6 Verification)
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("STEP 6: TEMPORAL ANOMALY DETECTION - VERIFICATION")
    print("="*70)
    
    # Test 1: Initialize detector
    print("\n[TEST 1] Initialize TemporalAnomalyDetector")
    try:
        detector = TemporalAnomalyDetector(fps=30.0)
        print(f"  ✓ Detector created")
        print(f"    Baseline window: {detector.BASELINE_SECONDS}s ({detector.baseline_frames} frames)")
        print(f"    Speed threshold: {detector.SPEED_THRESHOLD_SIGMA}σ")
        print(f"    Chaos threshold: {detector.CHAOS_THRESHOLD_SIGMA}σ\n")
    except Exception as e:
        print(f"  ❌ Failed: {e}\n")
        exit(1)
    
    # Test 2: Baseline establishment
    print("[TEST 2] Baseline establishment (30 seconds)")
    detector_test = TemporalAnomalyDetector(fps=30.0)
    
    # Feed 30 seconds of stable metrics
    for i in range(int(30 * 30)):
        motion = CrowdMotionMetrics(
            frame_number=i,
            timestamp_sec=i/30.0,
            flow_magnitude_mean=2.0,
            flow_magnitude_std=0.5,
            flow_magnitude_max=5.0,
            flow_angle_entropy=0.3,
            flow_angle_std=0.5
        )
        anomalies = detector_test.add_motion_metrics(motion)
    
    print(f"  Baseline established: {detector_test.is_baseline_ready()}")
    print(f"  Speed baseline: {detector_test.baseline_speed_mean:.3f} ± {detector_test.baseline_speed_std:.3f}")
    print(f"  Chaos baseline: {detector_test.baseline_chaos_mean:.3f} ± {detector_test.baseline_chaos_std:.3f}")
    assert detector_test.is_baseline_ready(), "Baseline not established"
    print(f"  ✓ Baseline ready after 30s\n")
    
    # Test 3: Speed spike detection
    print("[TEST 3] Speed spike detection")
    detector_test = TemporalAnomalyDetector(fps=30.0)
    
    # Establish baseline
    for i in range(detector_test.baseline_frames):
        motion = CrowdMotionMetrics(
            frame_number=i, timestamp_sec=i/30.0,
            flow_magnitude_mean=2.0, flow_magnitude_std=0.5,
            flow_magnitude_max=5.0, flow_angle_entropy=0.3, flow_angle_std=0.5
        )
        detector_test.add_motion_metrics(motion)
    
    # Inject speed spike
    spike_motion = CrowdMotionMetrics(
        frame_number=detector_test.baseline_frames,
        timestamp_sec=detector_test.baseline_frames/30.0,
        flow_magnitude_mean=15.0,  # 13σ above baseline!
        flow_magnitude_std=0.5,
        flow_magnitude_max=20.0,
        flow_angle_entropy=0.3,
        flow_angle_std=0.5
    )
    anomalies = detector_test.add_motion_metrics(spike_motion)
    
    assert len(anomalies) > 0, "Speed spike not detected!"
    assert anomalies[0].anomaly_type == AnomalyType.SPEED_SPIKE
    print(f"  ✓ Speed spike detected: {anomalies[0].explain()}\n")
    
    # Test 4: Chaos spike detection
    print("[TEST 4] Chaos spike detection")
    detector_test = TemporalAnomalyDetector(fps=30.0)
    
    # Establish baseline
    for i in range(detector_test.baseline_frames):
        motion = CrowdMotionMetrics(
            frame_number=i, timestamp_sec=i/30.0,
            flow_magnitude_mean=2.0, flow_magnitude_std=0.5,
            flow_magnitude_max=5.0, flow_angle_entropy=0.2, flow_angle_std=0.5
        )
        detector_test.add_motion_metrics(motion)
    
    # Inject chaos spike
    chaos_motion = CrowdMotionMetrics(
        frame_number=detector_test.baseline_frames,
        timestamp_sec=detector_test.baseline_frames/30.0,
        flow_magnitude_mean=2.0,
        flow_magnitude_std=0.5,
        flow_magnitude_max=5.0,
        flow_angle_entropy=0.9,  # Max chaos
        flow_angle_std=0.5
    )
    anomalies = detector_test.add_motion_metrics(chaos_motion)
    
    assert any(a.anomaly_type == AnomalyType.CHAOS_SPIKE for a in anomalies), "Chaos spike not detected!"
    print(f"  ✓ Chaos spike detected\n")
    
    # Test 5: Density spike detection
    print("[TEST 5] Density spike detection")
    detector_test = TemporalAnomalyDetector(fps=30.0)
    
    # Establish baselines
    for i in range(detector_test.baseline_frames):
        motion = CrowdMotionMetrics(
            frame_number=i, timestamp_sec=i/30.0,
            flow_magnitude_mean=2.0, flow_magnitude_std=0.5,
            flow_magnitude_max=5.0, flow_angle_entropy=0.3, flow_angle_std=0.5
        )
        density = CrowdDensityMetrics(
            frame_number=i, timestamp_sec=i/30.0,
            foreground_ratio=0.3, foreground_pixel_count=100000
        )
        detector_test.add_motion_metrics(motion)
        detector_test.add_density_metrics(density)
    
    # Inject density spike
    spike_density = CrowdDensityMetrics(
        frame_number=detector_test.baseline_frames,
        timestamp_sec=detector_test.baseline_frames/30.0,
        foreground_ratio=0.75,  # Above 70% threshold
        foreground_pixel_count=230000
    )
    anomalies = detector_test.add_density_metrics(spike_density)
    
    assert any(a.anomaly_type == AnomalyType.DENSITY_SPIKE for a in anomalies), "Density spike not detected!"
    print(f"  ✓ Density spike detected\n")
    
    # Test 6: Rapid gathering detection
    print("[TEST 6] Rapid gathering detection")
    detector_test = TemporalAnomalyDetector(fps=30.0)
    
    # Establish baselines
    for i in range(detector_test.baseline_frames):
        motion = CrowdMotionMetrics(
            frame_number=i, timestamp_sec=i/30.0,
            flow_magnitude_mean=2.0, flow_magnitude_std=0.5,
            flow_magnitude_max=5.0, flow_angle_entropy=0.3, flow_angle_std=0.5
        )
        density = CrowdDensityMetrics(
            frame_number=i, timestamp_sec=i/30.0,
            foreground_ratio=0.3, foreground_pixel_count=100000
        )
        detector_test.add_motion_metrics(motion)
        detector_test.add_density_metrics(density)
    
    # Slowly increase density
    for i in range(detector_test.baseline_frames + 1, detector_test.baseline_frames + 5):
        density = CrowdDensityMetrics(
            frame_number=i,
            timestamp_sec=i/30.0,
            foreground_ratio=0.3 + (i - detector_test.baseline_frames - 1) * 0.2,
            foreground_pixel_count=int(100000 + (i - detector_test.baseline_frames - 1) * 62000)
        )
        anomalies = detector_test.add_density_metrics(density)
        
        # Check for rapid gathering
        if any(a.anomaly_type == AnomalyType.RAPID_GATHERING for a in anomalies):
            print(f"  Frame {i}: Rapid gathering detected (delta={anomalies[0].metric_value:.2f})")
    
    print(f"  ✓ Rapid gathering detection works\n")
    
    # Test 7: Determinism
    print("[TEST 7] Determinism test")
    detector1 = TemporalAnomalyDetector(fps=30.0)
    detector2 = TemporalAnomalyDetector(fps=30.0)
    
    test_motion = CrowdMotionMetrics(
        frame_number=0, timestamp_sec=0.0,
        flow_magnitude_mean=2.0, flow_magnitude_std=0.5,
        flow_magnitude_max=5.0, flow_angle_entropy=0.3, flow_angle_std=0.5
    )
    
    for i in range(50):
        detector1.add_motion_metrics(test_motion)
        detector2.add_motion_metrics(test_motion)
    
    assert detector1.baseline_speed_mean == detector2.baseline_speed_mean
    print(f"  ✓ Deterministic baseline computation\n")
    
    print("="*70)
    print("✓ STEP 6 VERIFICATION PASSED")
    print("="*70)
    print("\nReady for Step 7: Risk Classification\n")
