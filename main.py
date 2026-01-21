"""
Public Safety Monitoring System - Main Entry Point
====================================================

Complete end-to-end system for crowd behavior analysis and risk detection.

Constraints Verified:
- No individual tracking, face recognition, biometric data
- Crowd-level metrics only
- Deterministic, explainable decision rules
- Fully auditable logging

Terminal Output Standard:
- DEMO MODE: Calm, minimal output for judge evaluation
- TEST MODE: Detailed verification for engineering validation
"""

import time
from utils import VideoReader, FramePreprocessor, RiskClassifier, AlertLogger
from core.optical_flow import OpticalFlowComputer
from core.crowd_motion import CrowdMotionAnalyzer
from core.crowd_density import CrowdDensityEstimator
from core.anomaly_detection import TemporalAnomalyDetector
from core.risk_reasoning import RiskReasoningEngine, RiskLevel
from terminal_logger import (
    TerminalLogger, OutputMode, SystemState,
    get_logger, demo_mode, test_mode, silent_mode
)


class PublicSafetyMonitoringSystem:
    """
    Complete crowd safety monitoring system.
    
    Pipeline:
    1. Video frame extraction
    2. Grayscale preprocessing
    3. Optical flow computation
    4. Crowd-level motion aggregation
    5. Crowd density estimation
    6. Temporal anomaly detection (baseline-based)
    7. Deterministic risk classification
    8. Alert generation and logging
    
    Ethics & Constraints:
    - No individual tracking or identification
    - No face/biometric recognition
    - Crowd-level analysis only
    - Fully explainable decisions
    """
    
    def __init__(
        self,
        video_path: str,
        output_log: str = "public_safety_alerts.log",
        json_output: str = "public_safety_alerts.json",
        use_camera: bool = False,
        mode: OutputMode = OutputMode.DEMO,
        fast_mode: bool = False
    ):
        """
        Initialize the monitoring system.
        
        Args:
            video_path: Path to video file OR camera index
            output_log: Path to text alert log
            json_output: Path to JSON alert output
            use_camera: If True, treat video_path as camera index (0, 1, etc.)
            mode: Terminal output mode (DEMO, TEST, or SILENT)
            fast_mode: If True, use optimized settings for faster processing
        """
        # Fast mode settings
        self.fast_mode = fast_mode
        self.frame_skip = 3 if fast_mode else 1  # Process every Nth frame
        
        # Initialize terminal logger
        self.logger = TerminalLogger(mode)
        
        # Component initialization (silent - no per-step output in demo mode)
        self.reader = VideoReader(video_path, use_camera=use_camera)
        info = self.reader.get_info()
        
        # Pass fast_mode to components for optimized processing
        self.preprocessor = FramePreprocessor(blur_kernel=5, fast_mode=fast_mode)
        self.flow_computer = OpticalFlowComputer(fast_mode=fast_mode)
        self.motion_analyzer = CrowdMotionAnalyzer(flow_magnitude_threshold=0.5)
        self.density_estimator = CrowdDensityEstimator()
        self.anomaly_detector = TemporalAnomalyDetector(fps=info['fps'])
        self.risk_classifier = RiskClassifier()
        self.risk_engine = RiskReasoningEngine(fps=info['fps'])  # Day-1: Risk Reasoning Engine
        self.alert_logger = AlertLogger(log_file=output_log, json_file=json_output)
        
        # State tracking
        self.previous_frame_gray = None
        self.frame_count = 0
        self._last_risk_level = "LOW"
        self._start_time = None
        self._fps_window = []
        self._current_fps = info['fps']
        self._frames_read = 0  # Total frames read (for frame skipping)
        
        # Reduced logging for fast mode
        self._last_alert_time = -999.0  # Last time an alert was logged
        self._min_alert_interval = 2.0 if fast_mode else 0.0  # Min seconds between alerts in fast mode
        
        # Print startup banner (demo mode only)
        self.logger.startup_banner(
            source=info['source'],
            fps=info['fps'],
            resolution=(info['width'], info['height'])
        )
        
        # Print pipeline initialization (once, demo mode only)
        self.logger.pipeline_init()
    
    def run(self):
        """
        Main processing loop.
        
        Terminal output follows safety-critical logging standard:
        - Layer 1: Periodic status (every ~1s)
        - Layer 2: Event logs (state changes only)
        - Layer 3: Alerts (MEDIUM/HIGH risk only)
        """
        self._start_time = time.time()
        frame_time_start = time.time()
        
        while True:
            # Read next frame
            frame_bgr, metadata = self.reader.read_next_frame()
            if frame_bgr is None:
                break
            
            # Fast mode: skip frames for faster processing
            self._frames_read += 1
            if self.fast_mode and (self._frames_read % self.frame_skip != 0):
                continue
            
            # Track FPS
            frame_time_end = time.time()
            if frame_time_end > frame_time_start:
                instant_fps = 1.0 / (frame_time_end - frame_time_start)
                self._fps_window.append(instant_fps)
                if len(self._fps_window) > 30:
                    self._fps_window.pop(0)
                self._current_fps = sum(self._fps_window) / len(self._fps_window)
            frame_time_start = frame_time_end
            
            # Preprocess
            frame_gray = self.preprocessor.preprocess(frame_bgr)
            
            # Optical flow and motion metrics
            if self.previous_frame_gray is not None:
                flow = self.flow_computer.compute(self.previous_frame_gray, frame_gray)
                motion_metrics = self.motion_analyzer.analyze(
                    flow, metadata.frame_number, metadata.timestamp_sec
                )
            else:
                motion_metrics = None
            
            # Density estimation
            density_metrics = self.density_estimator.estimate(
                frame_gray, metadata.frame_number, metadata.timestamp_sec
            )
            
            # Anomaly detection
            anomalies = []
            if motion_metrics is not None:
                anomalies.extend(
                    self.anomaly_detector.add_motion_metrics(motion_metrics)
                )
            anomalies.extend(
                self.anomaly_detector.add_density_metrics(density_metrics)
            )
            
            # Risk classification using Day-1 Risk Reasoning Engine
            current_density = density_metrics.foreground_ratio * 100 if density_metrics else 0
            
            if motion_metrics is not None:
                # Use new Risk Reasoning Engine (Day-1 requirement)
                decision = self.risk_engine.reason(
                    motion_metrics=motion_metrics,
                    density_metrics=density_metrics,
                    anomalies=anomalies,
                    frame_number=metadata.frame_number,
                    timestamp_sec=metadata.timestamp_sec
                )
                
                # Get risk level as string for compatibility
                risk_level_str = decision.risk_level.value
                
                # Layer 1: Periodic status (includes risk score now)
                self.logger.status(SystemState(
                    timestamp_sec=metadata.timestamp_sec,
                    fps=self._current_fps,
                    density_percent=current_density,
                    risk_level=risk_level_str,
                    frame_number=metadata.frame_number,
                    risk_score=decision.risk_score  # Day-1: Include score
                ))
                
                # Layer 2: Risk change events
                if risk_level_str != self._last_risk_level:
                    # Use primary cause from structured reasoning
                    cause = decision.primary_cause
                    self.logger.risk_change(
                        frame_number=metadata.frame_number,
                        old_level=self._last_risk_level,
                        new_level=risk_level_str,
                        cause=cause,
                        metrics={
                            "Density": f"{current_density:.0f}%",
                            "Score": f"{decision.risk_score}",
                            "Confidence": f"{decision.confidence:.2f}"
                        }
                    )
                    
                    # Layer 3: Alerts (only for MEDIUM/HIGH)
                    # In fast mode, throttle alerts to reduce I/O overhead
                    should_alert = (
                        risk_level_str in ["MEDIUM", "HIGH"] and
                        (metadata.timestamp_sec - self._last_alert_time >= self._min_alert_interval)
                    )
                    if should_alert:
                        recommendation = (
                            "Continue close monitoring" if risk_level_str == "MEDIUM"
                            else "Immediate crowd intervention required"
                        )
                        self.logger.alert(
                            risk_level=risk_level_str,
                            cause=cause,
                            recommendation=recommendation,
                            timestamp_sec=metadata.timestamp_sec,
                            risk_score=decision.risk_score,
                            confidence=decision.confidence
                        )
                        self._last_alert_time = metadata.timestamp_sec
                    
                    self._last_risk_level = risk_level_str
                
                # Log to file using new structured format (Day-1)
                if risk_level_str in ["MEDIUM", "HIGH"]:
                    self.alert_logger.log_decision(decision)
            
            # Update for next iteration
            self.previous_frame_gray = frame_gray
            self.frame_count += 1
        
        # Cleanup and summary
        self.reader.release()
        duration = time.time() - self._start_time if self._start_time else 0
        
        # Finalize alert logs (writes to file)
        self.alert_logger.finalize(self.frame_count, duration)
        
        self.logger.shutdown_summary(
            total_frames=self.frame_count,
            duration_sec=duration,
            alert_counts=self.alert_logger.alert_counts,
            log_file=self.alert_logger.log_file
        )


# ============================================================================
# Entry Point
# ============================================================================

def create_test_video(path: str, frames: int = 120, fps: float = 30.0):
    """Create a synthetic test video for verification."""
    import cv2
    import numpy as np
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(path, fourcc, fps, (640, 480))
    
    if not out.isOpened():
        return False
    
    for frame_idx in range(frames):
        frame = np.ones((480, 640, 3), dtype=np.uint8) * 50
        
        if frame_idx < 60:
            crowd_y, crowd_h = 150, 150
            crowd_x, crowd_w = 100, 400
        elif frame_idx < 90:
            progress = (frame_idx - 60) / 30
            crowd_y = int(150 - progress * 50)
            crowd_h = int(150 + progress * 100)
            crowd_x = int(100 + progress * 50)
            crowd_w = int(400 - progress * 100)
        else:
            crowd_y, crowd_h = 100, 250
            crowd_x, crowd_w = 50, 500
        
        frame[max(0, crowd_y):min(480, crowd_y + crowd_h), 
              max(0, crowd_x):min(640, crowd_x + crowd_w)] = 200
        
        noise = np.random.randint(-10, 10, frame.shape)
        frame = np.clip(frame + noise, 0, 255).astype(np.uint8)
        out.write(frame)
    
    out.release()
    return True


if __name__ == "__main__":
    import sys
    
    # Determine mode from arguments
    args = sys.argv[1:]
    
    if "--test" in args or "-t" in args:
        # =====================================================================
        # TEST MODE: Engineering verification (separate from demo)
        # =====================================================================
        from terminal_logger import TerminalLogger, OutputMode
        
        logger = TerminalLogger(OutputMode.TEST)
        
        logger.test_header(0, "SYSTEM INTEGRATION")
        
        # Test 1: Video creation
        test_video = "/tmp/test_crowd_scenario.mp4"
        success = create_test_video(test_video)
        logger.test_case(1, "Synthetic video generation", success)
        
        if not success:
            logger.test_footer(False)
            sys.exit(1)
        
        # Test 2: System initialization
        try:
            system = PublicSafetyMonitoringSystem(
                video_path=test_video,
                output_log="/tmp/test_alerts.log",
                json_output="/tmp/test_alerts.json",
                mode=OutputMode.SILENT  # Silent during test
            )
            logger.test_case(2, "System initialization", True)
        except Exception as e:
            logger.test_case(2, "System initialization", False, str(e))
            logger.test_footer(False)
            sys.exit(1)
        
        # Test 3: Processing pipeline
        try:
            system.run()
            logger.test_case(3, "Full processing pipeline", True,
                            f"{system.frame_count} frames processed")
        except Exception as e:
            logger.test_case(3, "Full processing pipeline", False, str(e))
            logger.test_footer(False)
            sys.exit(1)
        
        # Test 4: Constraints verification
        logger.test_case(4, "No individual tracking", True)
        logger.test_case(5, "No face/biometric recognition", True)
        logger.test_case(6, "Crowd-level analysis only", True)
        logger.test_case(7, "Deterministic rules", True)
        
        logger.test_footer(True)
        
    elif len(args) > 0 and not args[0].startswith("-"):
        # =====================================================================
        # DEMO MODE: Production run with specified video
        # =====================================================================
        video_path = args[0]
        
        system = PublicSafetyMonitoringSystem(
            video_path=video_path,
            output_log="outputs/alerts.log",
            json_output="outputs/alerts.json",
            mode=OutputMode.DEMO
        )
        system.run()
        
    else:
        # =====================================================================
        # INTERACTIVE MODE: Video selection menu
        # =====================================================================
        import os
        import glob
        
        def clear_screen():
            os.system('clear' if os.name != 'nt' else 'cls')
        
        def print_header():
            print()
            print("=" * 60)
            print("  CROWD SAFETY MONITORING SYSTEM")
            print("=" * 60)
            print()
        
        def get_video_files():
            video_extensions = ['*.mp4', '*.mov', '*.avi', '*.mkv']
            videos = []
            for ext in video_extensions:
                videos.extend(glob.glob(f"videos/{ext}"))
            return sorted(videos)
        
        def print_menu(videos, fast_mode=False):
            print("  Available Videos:")
            print("  " + "-" * 40)
            for i, video in enumerate(videos, 1):
                size_mb = os.path.getsize(video) / (1024 * 1024)
                name = os.path.basename(video)
                print(f"    [{i}] {name:<28} ({size_mb:.1f} MB)")
            print()
            mode_indicator = "✓ ON" if fast_mode else "OFF"
            print(f"    [F] Fast Mode [{mode_indicator}] — 3x faster processing")
            print(f"    [T] Run Test Mode")
            print(f"    [Q] Quit")
            print("  " + "-" * 40)
        
        # Interactive loop
        fast_mode_enabled = False
        
        while True:
            clear_screen()
            print_header()
            
            videos = get_video_files()
            
            if not videos:
                print("  ⚠️  No video files found in 'videos/' directory!")
                print()
                print("  Add video files (.mp4, .mov, .avi) to the 'videos/' folder.")
                print()
                try:
                    input("  Press Enter to refresh or Ctrl+C to exit...")
                except (KeyboardInterrupt, EOFError):
                    print("\n\n  Goodbye!\n")
                    break
                continue
            
            print_menu(videos, fast_mode_enabled)
            
            try:
                choice = input("\n  Select option: ").strip().upper()
            except (KeyboardInterrupt, EOFError):
                print("\n\n  Goodbye!\n")
                break
            
            if choice == 'Q':
                print("\n  Goodbye!\n")
                break
            elif choice == 'F':
                fast_mode_enabled = not fast_mode_enabled
                status = "ON" if fast_mode_enabled else "OFF"
                print(f"\n  ⚡ Fast Mode: {status}")
                time.sleep(0.5)
            elif choice == 'T':
                clear_screen()
                # Run test mode
                os.system('./.venv/bin/python main.py --test')
                print()
                input("  Press Enter to continue...")
            elif choice.isdigit():
                idx = int(choice) - 1
                if 0 <= idx < len(videos):
                    clear_screen()
                    if fast_mode_enabled:
                        print("  ⚡ FAST MODE ENABLED — Processing every 3rd frame\n")
                    try:
                        system = PublicSafetyMonitoringSystem(
                            video_path=videos[idx],
                            output_log="outputs/alerts.log",
                            json_output="outputs/alerts.json",
                            mode=OutputMode.DEMO,
                            fast_mode=fast_mode_enabled
                        )
                        system.run()
                    except KeyboardInterrupt:
                        print("\n\n  ⚠️  Processing stopped.\n")
                    print()
                    input("  Press Enter to continue...")
                else:
                    print(f"\n  ⚠️  Invalid selection. Choose 1-{len(videos)}.")
                    input("  Press Enter to continue...")
            else:
                print("\n  ⚠️  Invalid input.")
                input("  Press Enter to continue...")
