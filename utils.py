"""
Utility Functions for Crowd Safety Monitoring System
======================================================

Common helper functions used across modules.
"""

import cv2
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple
from pathlib import Path


@dataclass
class FrameMetadata:
    """Metadata for a video frame."""
    frame_number: int
    timestamp_sec: float
    width: int
    height: int


class VideoReader:
    """
    Video file reader for crowd monitoring.
    
    Handles video file or camera input with consistent interface.
    """
    
    def __init__(self, source: str, use_camera: bool = False):
        """
        Initialize video reader.
        
        Args:
            source: Path to video file OR camera index as string
            use_camera: If True, treat source as camera index
        """
        if use_camera:
            self.cap = cv2.VideoCapture(int(source))
            self.source_type = "camera"
        else:
            self.cap = cv2.VideoCapture(source)
            self.source_type = "file"
        
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video source: {source}")
        
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) if self.source_type == "file" else None
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.frame_count = 0
        self.source = source
    
    def get_info(self) -> dict:
        """Return video source information."""
        return {
            "source": self.source,
            "source_type": self.source_type,
            "fps": self.fps,
            "total_frames": self.total_frames,
            "width": self.width,
            "height": self.height
        }
    
    def read_next_frame(self) -> Tuple[Optional[np.ndarray], Optional[FrameMetadata]]:
        """
        Read next frame from video.
        
        Returns:
            Tuple of (frame_bgr, metadata) or (None, None) if end of video
        """
        ret, frame = self.cap.read()
        if not ret:
            return None, None
        
        metadata = FrameMetadata(
            frame_number=self.frame_count,
            timestamp_sec=self.frame_count / self.fps,
            width=frame.shape[1],
            height=frame.shape[0]
        )
        
        self.frame_count += 1
        return frame, metadata
    
    def release(self):
        """Release video capture."""
        self.cap.release()


class FramePreprocessor:
    """
    Frame preprocessing for optical flow computation.
    
    Converts to grayscale and applies Gaussian blur for noise reduction.
    """
    
    def __init__(self, blur_kernel: int = 5, target_width: int = None, fast_mode: bool = False):
        """
        Initialize preprocessor.
        
        Args:
            blur_kernel: Size of Gaussian blur kernel (odd number)
            target_width: Target width for resizing (None = no resize)
            fast_mode: If True, use reduced resolution (320px) for faster processing
        """
        self.blur_kernel = blur_kernel
        self.fast_mode = fast_mode
        # Fast mode uses 320px width, normal mode uses original or specified width
        self.target_width = 320 if fast_mode else target_width
    
    def preprocess(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        Preprocess frame for optical flow.
        
        Args:
            frame_bgr: BGR frame from OpenCV
        
        Returns:
            Grayscale frame as uint8 [0, 255] (required by Farneback optical flow)
        """
        # Resize first for faster processing (if target_width is set)
        if self.target_width is not None:
            h, w = frame_bgr.shape[:2]
            scale = self.target_width / w
            new_h = int(h * scale)
            frame_bgr = cv2.resize(frame_bgr, (self.target_width, new_h))
        
        # Convert to grayscale
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur
        if self.blur_kernel > 1:
            gray = cv2.GaussianBlur(gray, (self.blur_kernel, self.blur_kernel), 0)
        
        # Return as uint8 (Farneback optical flow requires uint8 input)
        return gray


@dataclass
class RiskAssessment:
    """
    Risk assessment result for a frame.
    
    Contains ONLY crowd-level information, NO individual data.
    """
    frame_number: int
    timestamp_sec: float
    risk_level: str  # LOW, MEDIUM, HIGH
    risk_score: float  # 0.0 to 1.0
    primary_factors: list  # List of contributing factors
    explanation: str  # Human-readable explanation
    anomalies_detected: list  # List of detected anomalies


class RiskClassifier:
    """
    Deterministic risk classifier.
    
    Classifies risk based on detected anomalies using explicit rules.
    NO machine learning, fully explainable.
    """
    
    # Risk thresholds
    HIGH_RISK_THRESHOLD = 0.7
    MEDIUM_RISK_THRESHOLD = 0.4
    
    def __init__(self):
        """Initialize risk classifier."""
        pass
    
    def classify(
        self,
        anomalies: list,
        motion_metrics,
        density_metrics,
        frame_number: int,
        timestamp_sec: float
    ) -> RiskAssessment:
        """
        Classify risk level based on anomalies and metrics.
        
        Args:
            anomalies: List of detected anomalies
            motion_metrics: Current motion metrics
            density_metrics: Current density metrics
            frame_number: Frame index
            timestamp_sec: Timestamp
        
        Returns:
            RiskAssessment with classification and explanation
        """
        # Compute risk score based on anomalies
        if not anomalies:
            risk_score = 0.0
            risk_level = "LOW"
            explanation = "No anomalies detected"
            factors = []
        else:
            # Weight anomalies by severity
            weights = {
                "speed_spike": 0.3,
                "chaos_spike": 0.25,
                "density_spike": 0.25,
                "sustained_high_density": 0.35,
                "rapid_gathering": 0.3
            }
            
            risk_score = 0.0
            factors = []
            
            for anomaly in anomalies:
                anomaly_type = anomaly.anomaly_type.value if hasattr(anomaly.anomaly_type, 'value') else str(anomaly.anomaly_type)
                weight = weights.get(anomaly_type, 0.2)
                
                # Adjust by z-score magnitude
                z_factor = min(anomaly.z_score / 3.0, 1.5) if hasattr(anomaly, 'z_score') else 1.0
                contribution = weight * z_factor
                risk_score += contribution
                factors.append(f"{anomaly_type}: z={anomaly.z_score:.2f}" if hasattr(anomaly, 'z_score') else anomaly_type)
            
            # Cap at 1.0
            risk_score = min(risk_score, 1.0)
            
            # Classify
            if risk_score >= self.HIGH_RISK_THRESHOLD:
                risk_level = "HIGH"
                explanation = f"High risk: {', '.join(factors)}"
            elif risk_score >= self.MEDIUM_RISK_THRESHOLD:
                risk_level = "MEDIUM"
                explanation = f"Medium risk: {', '.join(factors)}"
            else:
                risk_level = "LOW"
                explanation = f"Low risk: {', '.join(factors)}"
        
        return RiskAssessment(
            frame_number=frame_number,
            timestamp_sec=timestamp_sec,
            risk_level=risk_level,
            risk_score=risk_score,
            primary_factors=factors,
            explanation=explanation,
            anomalies_detected=anomalies
        )


class AlertLogger:
    """
    Alert logging for crowd monitoring.
    
    Logs ONLY crowd-level information. NO individual data.
    
    Day-1 Hackathon Format:
    - Each alert includes structured reasoning
    - Time, Risk Score, Risk Level, Primary Cause, Supporting Factors, Confidence
    """
    
    def __init__(self, log_file: str = "alerts.log", json_file: str = "alerts.json"):
        """
        Initialize alert logger.
        
        Args:
            log_file: Path to text log file
            json_file: Path to JSON output file
        """
        import os
        from datetime import datetime
        
        self.log_file = log_file
        self.json_file = json_file
        self.alerts = []
        self.alert_counts = {"LOW": 0, "MEDIUM": 0, "HIGH": 0}
        self._start_time = datetime.now().isoformat()
        self._decisions = []  # Store RiskDecision objects for structured output
        
        # Ensure output directory exists
        log_dir = os.path.dirname(log_file)
        if log_dir and not os.path.exists(log_dir):
            os.makedirs(log_dir, exist_ok=True)
        
        json_dir = os.path.dirname(json_file)
        if json_dir and not os.path.exists(json_dir):
            os.makedirs(json_dir, exist_ok=True)
        
        # Initialize log file with header
        with open(self.log_file, "w") as f:
            f.write("=" * 60 + "\n")
            f.write("CROWD SAFETY MONITORING SYSTEM — ALERT LOG\n")
            f.write("=" * 60 + "\n")
            f.write(f"Session started: {self._start_time}\n")
            f.write("-" * 60 + "\n")
    
    def log_assessment(self, assessment: RiskAssessment):
        """
        Log a risk assessment.
        
        Only logs MEDIUM and HIGH risk assessments to reduce noise.
        """
        self.alert_counts[assessment.risk_level] += 1
        
        if assessment.risk_level in ["MEDIUM", "HIGH"]:
            self.alerts.append({
                "frame": assessment.frame_number,
                "timestamp": assessment.timestamp_sec,
                "risk_level": assessment.risk_level,
                "risk_score": assessment.risk_score,
                "explanation": assessment.explanation,
                "factors": assessment.primary_factors
            })
            
            # Write to text log
            with open(self.log_file, "a") as f:
                f.write(f"[{assessment.timestamp_sec:.2f}s] Frame {assessment.frame_number}: "
                       f"{assessment.risk_level} - {assessment.explanation}\n")
    
    def log_decision(self, decision):
        """
        Log a RiskDecision from the Risk Reasoning Engine.
        
        Uses the new structured format per Day-1 hackathon requirements.
        Each alert includes: Time, Risk Score, Risk Level, Primary Cause,
        Supporting Factors, Confidence.
        """
        level_str = decision.risk_level.value if hasattr(decision.risk_level, 'value') else str(decision.risk_level)
        self.alert_counts[level_str] += 1
        
        if level_str in ["MEDIUM", "HIGH"]:
            # Store structured decision
            structured = decision.to_structured_output()
            self._decisions.append(structured)
            
            # Also store in legacy format for compatibility
            self.alerts.append({
                "frame": decision.frame_number,
                "timestamp": decision.timestamp_sec,
                "time_formatted": decision.time_formatted,
                "risk_level": level_str,
                "risk_score": decision.risk_score,
                "primary_cause": decision.primary_cause,
                "supporting_factors": decision.supporting_factors,
                "confidence": round(decision.confidence, 2),
                "stability_note": decision.stability_note,
                "suppression_applied": decision.suppression_applied,
                "suppression_reason": decision.suppression_reason
            })
            
            # Write structured output to text log
            with open(self.log_file, "a") as f:
                f.write("\n" + "=" * 60 + "\n")
                f.write(f"Time: {decision.time_formatted}\n")
                f.write(f"Risk Score: {decision.risk_score}\n")
                f.write(f"Risk Level: {level_str}\n")
                f.write(f"Primary Cause: {decision.primary_cause}\n")
                f.write("Supporting Factors:\n")
                for factor in decision.supporting_factors:
                    f.write(f"  - {factor}\n")
                f.write(f"Confidence: {decision.confidence:.2f}\n")
                if decision.suppression_applied:
                    f.write(f"Note: Suppression applied ({decision.suppression_reason})\n")
                f.write("=" * 60 + "\n")
    
    def summary(self) -> str:
        """Return summary of logged alerts."""
        return (f"\nAlert Summary:\n"
                f"  LOW: {self.alert_counts['LOW']}\n"
                f"  MEDIUM: {self.alert_counts['MEDIUM']}\n"
                f"  HIGH: {self.alert_counts['HIGH']}\n"
                f"  Total alerts logged: {len(self.alerts)}")
    
    def save_json(self):
        """Save alerts to JSON file with structured reasoning format."""
        import json
        from datetime import datetime
        
        output = {
            "session_start": self._start_time,
            "session_end": datetime.now().isoformat(),
            "summary": {
                "total_low": self.alert_counts["LOW"],
                "total_medium": self.alert_counts["MEDIUM"],
                "total_high": self.alert_counts["HIGH"],
                "alerts_logged": len(self.alerts)
            },
            "structured_decisions": self._decisions,  # New Day-1 format
            "alerts": self.alerts  # Legacy format for compatibility
        }
        
        with open(self.json_file, "w") as f:
            json.dump(output, f, indent=2)
    
    def finalize(self, total_frames: int, duration_sec: float):
        """
        Finalize logging at end of processing.
        
        Writes summary to text log and saves JSON.
        """
        from datetime import datetime
        
        # Write summary to text log
        with open(self.log_file, "a") as f:
            f.write("-" * 60 + "\n")
            f.write("SESSION COMPLETE\n")
            f.write("-" * 60 + "\n")
            f.write(f"Session ended: {datetime.now().isoformat()}\n")
            f.write(f"Duration: {duration_sec:.1f}s | Frames: {total_frames}\n")
            f.write(f"Alerts: {self.alert_counts['HIGH']} HIGH, "
                   f"{self.alert_counts['MEDIUM']} MEDIUM\n")
            f.write("=" * 60 + "\n")
        
        # Save JSON
        self.save_json()
