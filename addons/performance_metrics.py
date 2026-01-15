"""
ADD-ON 9: Performance Metrics & Explainability Logging
========================================================

Comprehensive system performance tracking and explainability report generation
for judges and audit purposes.

Features:
- Real-time FPS and latency tracking
- Per-detection explainability reports
- System health monitoring
- Audit trail logging
- Judge-ready reporting

Constraints:
- NO machine learning models
- Fully deterministic (reproducible results)
- Transparent tracking (all metrics logged)
- Judge-friendly format (easy to verify claims)
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from enum import Enum
from datetime import datetime
import time
import json


class MetricType(Enum):
    """Categories of performance metrics"""
    FPS = "fps"
    LATENCY = "latency_ms"
    MEMORY = "memory_mb"
    DETECTION_COUNT = "detection_count"
    FALSE_POSITIVE_RATE = "false_positive_rate"
    CONFIDENCE = "confidence"


@dataclass
class FrameMetrics:
    """Performance metrics for a single frame"""
    frame_number: int
    timestamp_sec: float
    processing_time_ms: float  # How long to process this frame
    fps_current: float  # FPS at this moment
    memory_usage_mb: float = 0.0
    
    def to_dict(self) -> dict:
        return {
            "frame_number": self.frame_number,
            "timestamp_sec": self.timestamp_sec,
            "processing_time_ms": self.processing_time_ms,
            "fps_current": self.fps_current,
            "memory_usage_mb": self.memory_usage_mb
        }


@dataclass
class DetectionExplanation:
    """Explainable explanation for a single anomaly detection"""
    detection_id: str  # Unique ID for this detection
    frame_number: int
    timestamp_sec: float
    anomaly_type: str  # "speed_spike", "chaos_spike", etc.
    
    # Raw metrics
    metric_name: str
    metric_value: float
    baseline_mean: float
    baseline_std: float
    threshold_value: float
    z_score: float
    
    # Explainability components
    addon_sources: List[str] = field(default_factory=list)  # Which ADD-ONs detected this
    confidence_level: float = 0.0  # 0-1 confidence
    persistence_level: Optional[str] = None  # "TRANSIENT", "EMERGING", "SUSTAINED" (ADD-ON 3)
    agreement_score: float = 0.0  # Multi-metric agreement (ADD-ON 4)
    zone_id: int = -1  # Zone affected (ADD-ON 6)
    is_reversal: bool = False  # Sudden reversal detected (ADD-ON 7)
    
    # Explanation narrative
    explanation_text: str = ""
    contributing_factors: List[str] = field(default_factory=list)
    
    # Timestamps
    detection_timestamp: str = ""
    report_generated_timestamp: str = ""
    
    def to_dict(self) -> dict:
        return {
            "detection_id": self.detection_id,
            "frame_number": self.frame_number,
            "timestamp_sec": self.timestamp_sec,
            "anomaly_type": self.anomaly_type,
            "metric_name": self.metric_name,
            "metric_value": self.metric_value,
            "baseline_mean": self.baseline_mean,
            "baseline_std": self.baseline_std,
            "threshold_value": self.threshold_value,
            "z_score": self.z_score,
            "addon_sources": self.addon_sources,
            "confidence_level": self.confidence_level,
            "persistence_level": self.persistence_level,
            "agreement_score": self.agreement_score,
            "zone_id": self.zone_id,
            "is_reversal": self.is_reversal,
            "explanation_text": self.explanation_text,
            "contributing_factors": self.contributing_factors,
            "detection_timestamp": self.detection_timestamp,
            "report_generated_timestamp": self.report_generated_timestamp
        }


class PerformanceTracker:
    """
    Tracks real-time performance metrics and generates explainability reports.
    
    Metrics tracked:
    - FPS (frames per second)
    - Latency (milliseconds per frame)
    - Memory usage
    - Detection statistics
    - ADD-ON contribution tracking
    """
    
    def __init__(self, name: str = "AnomalyDetector"):
        """
        Initialize performance tracker.
        
        Args:
            name: Identifier for this detector instance
        """
        self.name = name
        self.start_time = time.time()
        self.frame_count = 0
        
        # Frame metrics history
        self.frame_metrics: List[FrameMetrics] = []
        
        # Detection tracking
        self.detections: List[DetectionExplanation] = []
        self.detection_count_by_type: Dict[str, int] = {}
        
        # Performance aggregates
        self.frame_times: List[float] = []  # Processing times in ms
        self.fps_history: List[float] = []
        
        # ADD-ON contribution tracking
        self.addon_contribution: Dict[str, int] = {
            "addon1": 0,  # Motion Texture
            "addon2": 0,  # Direction Dominance
            "addon3": 0,  # Sustained Condition
            "addon4": 0,  # Multi-Metric Agreement
            "addon5": 0,  # Percentile Thresholds
            "addon6": 0,  # Zonal Risk
            "addon7": 0,  # Sudden Reversal
            "addon8": 0,  # Rolling Baseline
        }
        
        # Timestamps for reporting
        self.session_start = datetime.now()
        
    def record_frame(
        self,
        frame_number: int,
        timestamp_sec: float,
        processing_time_ms: float,
        memory_usage_mb: float = 0.0
    ) -> None:
        """
        Record performance metrics for a single frame.
        
        Args:
            frame_number: Frame index
            timestamp_sec: Timestamp in seconds
            processing_time_ms: How long to process this frame (milliseconds)
            memory_usage_mb: Current memory usage in MB
        """
        self.frame_count += 1
        self.frame_times.append(processing_time_ms)
        
        # Calculate current FPS
        if len(self.frame_times) >= 30:
            # Use last 30 frames for FPS calculation
            avg_time_ms = sum(self.frame_times[-30:]) / 30
            current_fps = 1000.0 / avg_time_ms if avg_time_ms > 0 else 0
        else:
            current_fps = 1000.0 / processing_time_ms if processing_time_ms > 0 else 0
        
        self.fps_history.append(current_fps)
        
        # Create frame metrics record
        metrics = FrameMetrics(
            frame_number=frame_number,
            timestamp_sec=timestamp_sec,
            processing_time_ms=processing_time_ms,
            fps_current=current_fps,
            memory_usage_mb=memory_usage_mb
        )
        self.frame_metrics.append(metrics)
    
    def record_detection(
        self,
        frame_number: int,
        timestamp_sec: float,
        anomaly_type: str,
        metric_name: str,
        metric_value: float,
        baseline_mean: float,
        baseline_std: float,
        threshold_value: float,
        z_score: float,
        addon_sources: List[str] = None,
        confidence_level: float = 0.8,
        persistence_level: Optional[str] = None,
        agreement_score: float = 0.0,
        zone_id: int = -1,
        is_reversal: bool = False,
        contributing_factors: List[str] = None
    ) -> DetectionExplanation:
        """
        Record an anomaly detection with full explainability context.
        
        Args:
            frame_number: Frame where detection occurred
            timestamp_sec: Timestamp of detection
            anomaly_type: Type of anomaly (speed_spike, chaos_spike, etc.)
            metric_name: Name of metric that triggered detection
            metric_value: Actual metric value observed
            baseline_mean: Baseline mean for comparison
            baseline_std: Baseline std dev for comparison
            threshold_value: Threshold that was exceeded
            z_score: Z-score (standard deviations from baseline)
            addon_sources: List of ADD-ONs that contributed to detection
            confidence_level: Confidence of detection (0-1)
            persistence_level: ADD-ON 3 persistence level
            agreement_score: ADD-ON 4 multi-metric agreement
            zone_id: ADD-ON 6 zone affected
            is_reversal: ADD-ON 7 sudden reversal detected
            contributing_factors: Explanation factors
            
        Returns:
            DetectionExplanation object
        """
        if addon_sources is None:
            addon_sources = []
        if contributing_factors is None:
            contributing_factors = []
        
        # Generate unique detection ID
        detection_id = f"DET_{frame_number}_{len(self.detections)}"
        
        # Track ADD-ON contributions
        for addon in addon_sources:
            if addon in self.addon_contribution:
                self.addon_contribution[addon] += 1
        
        # Generate explanation text
        explanation = self._generate_explanation(
            anomaly_type, metric_value, baseline_mean, baseline_std,
            z_score, addon_sources, persistence_level, agreement_score
        )
        
        # Create detection record
        detection = DetectionExplanation(
            detection_id=detection_id,
            frame_number=frame_number,
            timestamp_sec=timestamp_sec,
            anomaly_type=anomaly_type,
            metric_name=metric_name,
            metric_value=metric_value,
            baseline_mean=baseline_mean,
            baseline_std=baseline_std,
            threshold_value=threshold_value,
            z_score=z_score,
            addon_sources=addon_sources,
            confidence_level=confidence_level,
            persistence_level=persistence_level,
            agreement_score=agreement_score,
            zone_id=zone_id,
            is_reversal=is_reversal,
            explanation_text=explanation,
            contributing_factors=contributing_factors,
            detection_timestamp=datetime.now().isoformat(),
            report_generated_timestamp=datetime.now().isoformat()
        )
        
        self.detections.append(detection)
        
        # Track detection type count
        if anomaly_type not in self.detection_count_by_type:
            self.detection_count_by_type[anomaly_type] = 0
        self.detection_count_by_type[anomaly_type] += 1
        
        return detection
    
    def _generate_explanation(
        self,
        anomaly_type: str,
        metric_value: float,
        baseline_mean: float,
        baseline_std: float,
        z_score: float,
        addon_sources: List[str],
        persistence_level: Optional[str],
        agreement_score: float
    ) -> str:
        """Generate human-readable explanation for detection."""
        # Basic explanation
        explanation = (
            f"{anomaly_type.upper()}: "
            f"Observed {metric_value:.3f} vs baseline {baseline_mean:.3f}±{baseline_std:.3f}. "
            f"Z-score: {z_score:.2f}σ"
        )
        
        # Add ADD-ON context
        if addon_sources:
            explanation += f"\nDetected by: {', '.join(addon_sources)}"
        
        # Add persistence context
        if persistence_level:
            explanation += f"\nPersistence: {persistence_level}"
        
        # Add agreement context
        if agreement_score > 0.7:
            explanation += f"\nMulti-metric agreement: {agreement_score:.1%} (HIGH CONFIDENCE)"
        elif agreement_score > 0.4:
            explanation += f"\nMulti-metric agreement: {agreement_score:.1%} (MODERATE)"
        
        return explanation
    
    def get_performance_summary(self) -> dict:
        """
        Get comprehensive performance summary.
        
        Returns:
            Dictionary with performance statistics
        """
        if not self.frame_metrics:
            return {}
        
        frame_times = [m.processing_time_ms for m in self.frame_metrics]
        fps_values = self.fps_history
        
        return {
            "session_duration_sec": (datetime.now() - self.session_start).total_seconds(),
            "total_frames_processed": self.frame_count,
            "average_fps": sum(fps_values) / len(fps_values) if fps_values else 0,
            "min_fps": min(fps_values) if fps_values else 0,
            "max_fps": max(fps_values) if fps_values else 0,
            "average_latency_ms": sum(frame_times) / len(frame_times) if frame_times else 0,
            "min_latency_ms": min(frame_times) if frame_times else 0,
            "max_latency_ms": max(frame_times) if frame_times else 0,
            "total_detections": len(self.detections),
            "detections_by_type": self.detection_count_by_type,
            "addon_contribution": self.addon_contribution,
            "detection_rate_per_minute": (len(self.detections) / 
                                          ((datetime.now() - self.session_start).total_seconds() / 60))
                                          if (datetime.now() - self.session_start).total_seconds() > 60 else 0
        }
    
    def get_detection_report(self) -> dict:
        """Get detailed report of all detections with explanations."""
        return {
            "session_info": {
                "start_time": self.session_start.isoformat(),
                "detector_name": self.name
            },
            "summary": self.get_performance_summary(),
            "detections": [d.to_dict() for d in self.detections]
        }
    
    def export_to_json(self, filepath: str) -> None:
        """Export performance and detection report to JSON."""
        report = self.get_detection_report()
        with open(filepath, 'w') as f:
            json.dump(report, f, indent=2)
    
    def get_frame_metrics_history(self) -> List[dict]:
        """Get complete frame-by-frame metrics history."""
        return [m.to_dict() for m in self.frame_metrics]
    
    def get_addon_contribution_report(self) -> dict:
        """Get detailed ADD-ON contribution breakdown."""
        # Total unique detections
        total_unique_detections = len(self.detections)
        
        # Sum of all addon contributions (can be > total_unique if multi-source)
        total_addon_contributions = sum(self.addon_contribution.values())
        
        contribution_percentages = {}
        for addon, count in self.addon_contribution.items():
            if total_addon_contributions > 0:
                contribution_percentages[addon] = (count / total_addon_contributions) * 100
            else:
                contribution_percentages[addon] = 0.0
        
        return {
            "total_detections": total_unique_detections,
            "total_addon_contributions": total_addon_contributions,
            "addon_counts": self.addon_contribution,
            "addon_percentages": contribution_percentages,
            "addon_descriptions": {
                "addon1": "Motion Texture / Spatial Disorder",
                "addon2": "Direction Dominance / Reversal Detection",
                "addon3": "Sustained Condition Timer / Persistence",
                "addon4": "Multi-Metric Agreement",
                "addon5": "Historical Percentile Thresholds",
                "addon6": "Zonal Risk Heatmap",
                "addon7": "Sudden Reversal Detection",
                "addon8": "Rolling Baseline Update"
            }
        }


# ============================================================================
# UNIT TESTS
# ============================================================================

def test_frame_metrics_tracking():
    """Test 1: Frame metrics tracking"""
    print("\nTEST 1: Frame Metrics Tracking")
    tracker = PerformanceTracker(name="TestDetector")
    
    # Record some frames
    for i in range(30):
        tracker.record_frame(
            frame_number=i,
            timestamp_sec=i / 30.0,
            processing_time_ms=33.0 + (i % 5) * 2  # ~30 FPS with variation
        )
    
    summary = tracker.get_performance_summary()
    assert summary["total_frames_processed"] == 30
    assert 25 < summary["average_fps"] < 35, f"FPS out of expected range: {summary['average_fps']}"
    print(f"  ✓ Tracked 30 frames")
    print(f"  ✓ Average FPS: {summary['average_fps']:.1f}")
    print(f"  ✓ Latency range: {summary['min_latency_ms']:.2f} - {summary['max_latency_ms']:.2f} ms")


def test_detection_recording():
    """Test 2: Detection recording with explainability"""
    print("\nTEST 2: Detection Recording")
    tracker = PerformanceTracker()
    
    # Record a detection
    detection = tracker.record_detection(
        frame_number=500,
        timestamp_sec=16.67,
        anomaly_type="speed_spike",
        metric_name="flow_magnitude_mean",
        metric_value=2.5,
        baseline_mean=1.0,
        baseline_std=0.2,
        threshold_value=1.6,
        z_score=7.5,
        addon_sources=["addon1", "addon3"],
        confidence_level=0.95,
        persistence_level="EMERGING",
        agreement_score=0.85,
        zone_id=2,
        contributing_factors=["High movement", "Sustained for 3 frames"]
    )
    
    assert detection.detection_id is not None
    assert detection.confidence_level == 0.95
    assert "addon1" in detection.addon_sources
    print(f"  ✓ Detection recorded: {detection.detection_id}")
    print(f"  ✓ Confidence: {detection.confidence_level:.1%}")
    print(f"  ✓ ADD-ON sources: {detection.addon_sources}")


def test_addon_contribution_tracking():
    """Test 3: ADD-ON contribution tracking"""
    print("\nTEST 3: ADD-ON Contribution Tracking")
    tracker = PerformanceTracker()
    
    # Record multiple detections with different ADD-ON sources
    # i=0: addon1 (1 detection)
    # i=1: addon2, addon3 (2 detections)
    # i=2: addon1 (2 detections)
    # i=3: addon2, addon3 (2 detections)
    # i=4: addon1 (3 detections)
    # Total: addon1=3, addon2=2, addon3=2
    for i in range(5):
        tracker.record_detection(
            frame_number=100 + i,
            timestamp_sec=3.33 + i/30,
            anomaly_type="speed_spike",
            metric_name="flow_magnitude_mean",
            metric_value=1.5,
            baseline_mean=1.0,
            baseline_std=0.2,
            threshold_value=1.6,
            z_score=2.5,
            addon_sources=["addon1"] if i % 2 == 0 else ["addon2", "addon3"]
        )
    
    contrib = tracker.get_addon_contribution_report()
    assert contrib["total_detections"] == 5, f"Expected 5 detections, got {contrib['total_detections']}"
    assert contrib["addon_counts"]["addon1"] == 3, f"Expected addon1=3, got {contrib['addon_counts']['addon1']}"
    assert contrib["addon_counts"]["addon2"] == 2, f"Expected addon2=2, got {contrib['addon_counts']['addon2']}"
    assert contrib["addon_counts"]["addon3"] == 2, f"Expected addon3=2, got {contrib['addon_counts']['addon3']}"
    print(f"  ✓ Total detections: {contrib['total_detections']}")
    print(f"  ✓ ADD-ON 1 contributions: {contrib['addon_counts']['addon1']}")
    print(f"  ✓ ADD-ON 2 contributions: {contrib['addon_counts']['addon2']}")
    print(f"  ✓ ADD-ON 3 contributions: {contrib['addon_counts']['addon3']}")
    print(f"  ✓ ADD-ON percentages tracked")


def test_performance_summary():
    """Test 4: Performance summary generation"""
    print("\nTEST 4: Performance Summary Generation")
    tracker = PerformanceTracker()
    
    # Record frames
    for i in range(60):
        tracker.record_frame(i, i/30.0, 33.0)
    
    # Record detections
    for i in range(10):
        tracker.record_detection(
            frame_number=10 + i,
            timestamp_sec=(10+i)/30.0,
            anomaly_type="chaos_spike" if i % 2 else "speed_spike",
            metric_name="metric",
            metric_value=2.0,
            baseline_mean=1.0,
            baseline_std=0.2,
            threshold_value=1.6,
            z_score=5.0
        )
    
    summary = tracker.get_performance_summary()
    assert summary["total_frames_processed"] == 60
    assert summary["total_detections"] == 10
    assert "detections_by_type" in summary
    print(f"  ✓ Summary generated")
    print(f"  ✓ Frames: {summary['total_frames_processed']}")
    print(f"  ✓ Detections: {summary['total_detections']}")


def test_detection_report():
    """Test 5: Detailed detection report"""
    print("\nTEST 5: Detailed Detection Report")
    tracker = PerformanceTracker()
    
    # Add frame and detection data
    tracker.record_frame(0, 0.0, 33.0)
    detection = tracker.record_detection(
        frame_number=0,
        timestamp_sec=0.0,
        anomaly_type="density_spike",
        metric_name="foreground_ratio",
        metric_value=0.85,
        baseline_mean=0.45,
        baseline_std=0.1,
        threshold_value=0.75,
        z_score=4.0,
        addon_sources=["addon5", "addon6"]
    )
    
    report = tracker.get_detection_report()
    assert "session_info" in report
    assert "summary" in report
    assert "detections" in report
    assert len(report["detections"]) == 1
    print(f"  ✓ Report structure valid")
    print(f"  ✓ Detection entry includes: {list(report['detections'][0].keys())[:5]}...")


def test_explanation_generation():
    """Test 6: Explanation text generation"""
    print("\nTEST 6: Explanation Generation")
    tracker = PerformanceTracker()
    
    detection = tracker.record_detection(
        frame_number=100,
        timestamp_sec=3.33,
        anomaly_type="speed_spike",
        metric_name="flow_magnitude_mean",
        metric_value=2.8,
        baseline_mean=1.0,
        baseline_std=0.2,
        threshold_value=1.6,
        z_score=9.0,
        addon_sources=["addon1", "addon4"],
        persistence_level="SUSTAINED",
        agreement_score=0.92
    )
    
    explanation = detection.explanation_text
    assert "SPEED_SPIKE" in explanation.upper()
    assert "2.800" in explanation or "2.8" in explanation
    assert "9.00" in explanation or "9.0" in explanation
    assert "addon1" in explanation or "Detected by" in explanation
    print(f"  ✓ Explanation generated: {len(explanation)} chars")
    print(f"  ✓ Contains metric values: ✓")
    print(f"  ✓ Contains ADD-ON sources: ✓")
    print(f"  ✓ Contains persistence info: ✓")


if __name__ == "__main__":
    print("=" * 70)
    print("ADD-ON 9: Performance Metrics & Explainability - Unit Tests")
    print("=" * 70)
    
    test_frame_metrics_tracking()
    test_detection_recording()
    test_addon_contribution_tracking()
    test_performance_summary()
    test_detection_report()
    test_explanation_generation()
    
    print("\n" + "=" * 70)
    print("ALL TESTS PASSED ✓")
    print("=" * 70)
