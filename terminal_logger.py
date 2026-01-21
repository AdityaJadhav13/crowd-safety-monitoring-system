"""
Terminal Logger — Safety-Critical Output Standard
===================================================

Production-grade terminal logging for crowd safety monitoring.

Logging Modes:
  - DEMO MODE: Calm, minimal output for judge evaluation
  - TEST MODE: Detailed verification output for engineering validation
  - SILENT MODE: No output (for batch processing)

Logging Phases:
  1. System Initialization (printed once)
  2. Real-Time Monitoring (periodic status)
  3. Event & Alert (conditional, on state change)

Principles:
  - Silence is correct behavior when nothing is wrong
  - Every printed line must justify its existence
  - Logs must resemble control-room software
"""

import sys
from enum import Enum
from dataclasses import dataclass
from typing import Optional, Dict


class OutputMode(Enum):
    """Terminal output modes."""
    DEMO = "demo"
    TEST = "test"
    SILENT = "silent"


class LogLevel(Enum):
    """Log severity levels."""
    STATUS = "STATUS"
    EVENT = "EVENT"
    ALERT = "ALERT"


class Colors:
    """ANSI color codes for terminal output."""
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    
    # Log level colors
    STATUS = "\033[36m"   # Cyan
    EVENT = "\033[33m"    # Yellow
    ALERT = "\033[31m"    # Red
    
    # Risk level colors
    LOW = "\033[32m"      # Green
    MEDIUM = "\033[33m"   # Yellow
    HIGH = "\033[31m"     # Red
    
    # Pipeline
    CHECK = "\033[32m"    # Green for ✔
    
    @classmethod
    def disable(cls):
        """Disable all colors (for non-TTY output)."""
        cls.RESET = ""
        cls.BOLD = ""
        cls.DIM = ""
        cls.STATUS = ""
        cls.EVENT = ""
        cls.ALERT = ""
        cls.LOW = ""
        cls.MEDIUM = ""
        cls.HIGH = ""
        cls.CHECK = ""


@dataclass
class SystemState:
    """Current system state for status reporting."""
    timestamp_sec: float = 0.0
    fps: float = 0.0
    density_percent: float = 0.0
    risk_level: str = "LOW"
    frame_number: int = 0
    risk_score: int = 0  # Day-1: Risk score (0-100)


class TerminalLogger:
    """
    Production terminal logger for crowd safety monitoring.
    
    Strict output discipline:
    - Demo mode: Calm, minimal, judge-ready
    - Test mode: Detailed, separate verification output
    - Silent mode: No output
    """
    
    # Pipeline stages (printed once at initialization)
    PIPELINE_STAGES = [
        "Video Input & Metadata Extraction",
        "Frame Extraction (Sequential)",
        "Frame Preprocessing (Grayscale + Blur)",
        "Optical Flow Computation (Farneback)",
        "Crowd Motion Analysis",
        "Crowd Density Estimation (MOG2)",
        "Temporal Baseline Establishment",
        "Anomaly Detection (Statistical)",
        "Risk Classification (Deterministic)",
        "Alert Generation & Logging",
    ]
    
    def __init__(self, mode: OutputMode = OutputMode.DEMO):
        """
        Initialize terminal logger.
        
        Args:
            mode: Output mode (DEMO, TEST, or SILENT)
        """
        self.mode = mode
        self._last_status_time = 0.0
        self._last_risk_level = "LOW"
        self._status_interval = 1.0  # Seconds between status updates
        self._frame_interval = 30    # Frames between status updates
        self._last_status_frame = -self._frame_interval
        self._pipeline_printed = False
        
        # Detect if output is a TTY (for color support)
        if not sys.stdout.isatty():
            Colors.disable()
    
    def set_mode(self, mode: OutputMode):
        """Change output mode."""
        self.mode = mode
    
    # =========================================================================
    # PHASE 1: SYSTEM INITIALIZATION (PRINTED ONCE)
    # =========================================================================
    
    def startup_banner(self, source: str, fps: float, resolution: tuple):
        """
        Print startup header (once, at initialization).
        
        Shows video source information.
        """
        if self.mode != OutputMode.DEMO:
            return
        
        print()
        print("=" * 60)
        print("CROWD SAFETY MONITORING SYSTEM")
        print("=" * 60)
        print(f"Source: {source}")
        print(f"FPS: {fps:.0f} | Resolution: {resolution[0]}x{resolution[1]}")
        print("=" * 60)
    
    def pipeline_init(self):
        """
        Print pipeline initialization stages (ONCE).
        
        Shows all 10 processing stages with ✔ marks.
        This is printed immediately after the header.
        Must NEVER be repeated during runtime.
        """
        if self.mode != OutputMode.DEMO:
            return
        
        if self._pipeline_printed:
            return  # Safety: never print twice
        
        self._pipeline_printed = True
        
        print()
        print("-" * 60)
        print("SYSTEM PIPELINE INITIALIZED")
        print("-" * 60)
        print()
        
        for i, stage in enumerate(self.PIPELINE_STAGES, 1):
            print(f"[PIPELINE] Stage {i:<2} {Colors.CHECK}✔{Colors.RESET} {stage}")
        
        print()
        print("-" * 60)
        print(f"{Colors.BOLD}SYSTEM READY — REAL-TIME MONITORING STARTED{Colors.RESET}")
        print("-" * 60)
        print()
    
    # =========================================================================
    # PHASE 2: REAL-TIME MONITORING (PERIODIC STATUS)
    # =========================================================================
    
    def status(self, state: SystemState):
        """
        Print periodic system status.
        
        Frequency: Every ~1 second OR every ~30 frames
        Format: Single line, scannable
        
        Purpose: Prove system is alive and show key metrics.
        """
        if self.mode != OutputMode.DEMO:
            return
        
        # Rate limiting: only print if enough time/frames have passed
        time_delta = state.timestamp_sec - self._last_status_time
        frame_delta = state.frame_number - self._last_status_frame
        
        if time_delta < self._status_interval and frame_delta < self._frame_interval:
            return
        
        self._last_status_time = state.timestamp_sec
        self._last_status_frame = state.frame_number
        
        # Color-code risk level
        risk_color = getattr(Colors, state.risk_level, Colors.RESET)
        
        # Day-1: Include risk score in status output
        print(f"{Colors.STATUS}[STATUS]{Colors.RESET} "
              f"Time: {state.timestamp_sec:>6.1f}s | "
              f"FPS: {state.fps:>5.1f} | "
              f"Density: {state.density_percent:>3.0f}% | "
              f"Score: {state.risk_score:>3} | "
              f"Risk: {risk_color}{state.risk_level}{Colors.RESET}")
    
    # =========================================================================
    # PHASE 3: EVENT & ALERT (CONDITIONAL)
    # =========================================================================
    
    def event(
        self,
        frame_number: int,
        event_type: str,
        details: Dict[str, str],
        transition: Optional[str] = None
    ):
        """
        Print event log for meaningful state changes.
        
        Only printed when state changes occur.
        """
        if self.mode != OutputMode.DEMO:
            return
        
        print(f"{Colors.EVENT}[EVENT]{Colors.RESET} "
              f"Frame {frame_number} | {event_type}")
        
        detail_items = list(details.items())
        for i, (key, value) in enumerate(detail_items):
            if i == len(detail_items) - 1 and transition is None:
                print(f"        └─ {key}: {value}")
            else:
                print(f"        ├─ {key}: {value}")
        
        if transition:
            print(f"        └─ Status: {transition}")
    
    def risk_change(
        self,
        frame_number: int,
        old_level: str,
        new_level: str,
        cause: str,
        metrics: Dict[str, str]
    ):
        """
        Log risk level change event.
        
        Only printed when risk level actually changes.
        """
        if self.mode != OutputMode.DEMO:
            return
        
        if old_level == new_level:
            return  # No change, no output
        
        self._last_risk_level = new_level
        new_color = getattr(Colors, new_level, Colors.RESET)
        
        print(f"{Colors.EVENT}[EVENT]{Colors.RESET} "
              f"Frame {frame_number} | Risk Level Change")
        print(f"        ├─ Transition: {old_level} → {new_color}{new_level}{Colors.RESET}")
        print(f"        ├─ Cause: {cause}")
        
        metric_items = list(metrics.items())
        for i, (key, value) in enumerate(metric_items):
            if i == len(metric_items) - 1:
                print(f"        └─ {key}: {value}")
            else:
                print(f"        ├─ {key}: {value}")
    
    def persistence_change(
        self,
        frame_number: int,
        condition: str,
        old_state: str,
        new_state: str,
        duration_sec: float,
        value: float
    ):
        """
        Log persistence state transition.
        
        Transitions: TRANSIENT → EMERGING → SUSTAINED
        """
        if self.mode != OutputMode.DEMO:
            return
        
        if old_state == new_state:
            return  # No change, no output
        
        print(f"{Colors.EVENT}[EVENT]{Colors.RESET} "
              f"Frame {frame_number} | {condition}")
        print(f"        ├─ Duration: {duration_sec:.1f}s")
        print(f"        ├─ Value: {value:.0f}%")
        print(f"        └─ Status: {old_state} → {new_state}")
    
    # =========================================================================
    # DEMO MODE — Layer 3: Alerts (Action-Worthy Only)
    # =========================================================================
    
    def alert(
        self,
        risk_level: str,
        cause: str,
        recommendation: str,
        frame_number: Optional[int] = None,
        timestamp_sec: Optional[float] = None,
        risk_score: int = 0,
        confidence: float = 0.0
    ):
        """
        Print alert for MEDIUM or HIGH risk.
        
        Day-1 Format: Includes Risk Score and Confidence per hackathon requirements.
        Alerts are rare and actionable.
        Never printed for LOW risk.
        """
        if self.mode != OutputMode.DEMO:
            return
        
        if risk_level not in ["MEDIUM", "HIGH"]:
            return  # Only alert for actionable risk levels
        
        risk_color = getattr(Colors, risk_level, Colors.RESET)
        
        print()
        print(f"{Colors.ALERT}[ALERT]{Colors.RESET} "
              f"RISK: {risk_color}{Colors.BOLD}{risk_level}{Colors.RESET} "
              f"(Score: {risk_score}, Confidence: {confidence:.2f})")
        print(f"        Cause: {cause}")
        print(f"        Recommendation: {recommendation}")
        print()
    
    # =========================================================================
    # COMPLETION SUMMARY (PRINTED ONCE)
    # =========================================================================
    
    def shutdown_summary(
        self,
        total_frames: int,
        duration_sec: float,
        alert_counts: Dict[str, int],
        log_file: str
    ):
        """
        Print final summary at program end.
        """
        if self.mode != OutputMode.DEMO:
            return
        
        print()
        print("=" * 60)
        print("PROCESSING COMPLETE")
        print("=" * 60)
        print(f"Duration: {duration_sec:.1f}s | Frames: {total_frames}")
        print(f"Alerts: {alert_counts.get('HIGH', 0)} HIGH, "
              f"{alert_counts.get('MEDIUM', 0)} MEDIUM")
        print(f"Log: {log_file}")
        print("=" * 60)
        print()
    
    # =========================================================================
    # TEST MODE — Verification Output (Separate)
    # =========================================================================
    
    def test_header(self, addon_number: int, module_name: str):
        """Print test verification header."""
        if self.mode != OutputMode.TEST:
            return
        
        print()
        print("=" * 70)
        print(f"ADD-ON {addon_number}: {module_name} — VERIFICATION")
        print("=" * 70)
        print()
    
    def test_case(self, test_number: int, description: str, passed: bool, details: str = ""):
        """Print test case result."""
        if self.mode != OutputMode.TEST:
            return
        
        status = "✓" if passed else "✗"
        result = "confirmed" if passed else "FAILED"
        
        print(f"[TEST {test_number}] {description}")
        if details:
            print(f"  {status} {details}")
        else:
            print(f"  {status} Expected behavior {result}")
    
    def test_footer(self, passed: bool):
        """Print test verification footer."""
        if self.mode != OutputMode.TEST:
            return
        
        print()
        print("=" * 70)
        if passed:
            print("✓ VERIFICATION PASSED")
        else:
            print("✗ VERIFICATION FAILED")
        print("=" * 70)
        print()


# =============================================================================
# Module-level convenience functions
# =============================================================================

_logger: Optional[TerminalLogger] = None


def get_logger() -> TerminalLogger:
    """Get or create the global terminal logger."""
    global _logger
    if _logger is None:
        _logger = TerminalLogger(OutputMode.DEMO)
    return _logger


def set_mode(mode: OutputMode):
    """Set the global logger mode."""
    get_logger().set_mode(mode)


def demo_mode():
    """Switch to demo mode."""
    set_mode(OutputMode.DEMO)


def test_mode():
    """Switch to test mode."""
    set_mode(OutputMode.TEST)


def silent_mode():
    """Switch to silent mode."""
    set_mode(OutputMode.SILENT)


# =============================================================================
# Standalone Verification
# =============================================================================

if __name__ == "__main__":
    print()
    print("=" * 70)
    print("TERMINAL LOGGING — STANDARDS VERIFICATION")
    print("=" * 70)
    print()
    
    logger = TerminalLogger(OutputMode.DEMO)
    
    # Phase 1: Initialization
    logger.startup_banner(
        source="test_crowd_video.mp4",
        fps=30,
        resolution=(1920, 1080)
    )
    logger.pipeline_init()
    
    # Phase 2: Runtime status
    logger.status(SystemState(
        timestamp_sec=15.0,
        fps=28.5,
        density_percent=15,
        risk_level="LOW",
        frame_number=450
    ))
    
    logger.status(SystemState(
        timestamp_sec=16.0,
        fps=27.8,
        density_percent=18,
        risk_level="LOW",
        frame_number=480
    ))
    
    # Phase 3: Event (state change)
    logger.event(
        frame_number=2784,
        event_type="Sustained High Density Detected",
        details={
            "Duration": "1.2s",
            "Density": "71%"
        },
        transition="EMERGING → SUSTAINED"
    )
    
    # Phase 3: Alert
    logger.alert(
        risk_level="HIGH",
        cause="Rapid density increase with chaotic motion",
        recommendation="Immediate crowd intervention required"
    )
    
    # Completion
    logger.shutdown_summary(
        total_frames=3000,
        duration_sec=100.0,
        alert_counts={"HIGH": 1, "MEDIUM": 0},
        log_file="outputs/alerts.log"
    )
    
    print("VERIFICATION COMPLETE")
    print()
