"""
Configuration settings for Crowd Safety Monitoring System
==========================================================

All system parameters, thresholds, and constants are defined here.
Modify these values to adjust system behavior without changing code.
"""

# ============================================================================
# VIDEO PROCESSING CONFIGURATION
# ============================================================================

# Video input settings
VIDEO_FPS = 30  # Expected frames per second
RESIZE_WIDTH = 640  # Frame width for processing
RESIZE_HEIGHT = 480  # Frame height for processing
SKIP_FRAMES = 0  # Number of frames to skip (0 = process all)

# Optical flow parameters
FLOW_WINSIZE = 15  # Window size for Lucas-Kanade
FLOW_LEVELS = 3  # Pyramid levels for optical flow
FLOW_ITERATIONS = 10  # Max iterations for flow computation

# ============================================================================
# BASELINE COMPUTATION SETTINGS
# ============================================================================

# Initial baseline window
BASELINE_WINDOW_FRAMES = 90  # Frames used for initial baseline (3 seconds at 30fps)
MIN_BASELINE_FRAMES = 30  # Minimum frames required before detection starts

# Statistical parameters
BASELINE_PERCENTILE = 95  # Percentile for adaptive thresholds
Z_SCORE_THRESHOLD = 3.0  # Standard deviations for anomaly detection

# ============================================================================
# ANOMALY DETECTION THRESHOLDS
# ============================================================================

# Motion-based thresholds
MOTION_MAGNITUDE_THRESHOLD = 1.5  # Multiplier above baseline for motion spikes
MOTION_STD_THRESHOLD = 2.0  # Standard deviations for motion anomalies

# Density-based thresholds
DENSITY_THRESHOLD = 0.7  # Foreground ratio threshold (0-1)
DENSITY_STD_THRESHOLD = 2.5  # Standard deviations for density anomalies

# Chaos/entropy thresholds
ENTROPY_THRESHOLD = 1.8  # Multiplier above baseline for chaos detection
ENTROPY_STD_THRESHOLD = 2.5  # Standard deviations for entropy anomalies

# ============================================================================
# ADD-ON 1: MOTION TEXTURE SETTINGS
# ============================================================================

ENABLE_MOTION_TEXTURE = True
SPATIAL_DISORDER_THRESHOLD = 1.5  # Spatial disorder multiplier
TEXTURE_GRID_SIZE = 8  # Grid size for spatial analysis (8x8 = 64 cells)

# ============================================================================
# ADD-ON 2: DIRECTION DOMINANCE SETTINGS
# ============================================================================

ENABLE_DIRECTION_DOMINANCE = True
DIRECTION_DOMINANCE_THRESHOLD = 0.7  # Fraction in dominant direction
MIN_FLOW_MAGNITUDE = 0.5  # Minimum flow to consider for direction

# ============================================================================
# ADD-ON 3: SUSTAINED CONDITION SETTINGS
# ============================================================================

ENABLE_SUSTAINED_CONDITION = True
TRANSIENT_FRAMES = 2  # Frames for TRANSIENT classification
EMERGING_FRAMES = 5  # Frames for EMERGING classification
# SUSTAINED = anything above EMERGING_FRAMES

# ============================================================================
# ADD-ON 4: MULTI-METRIC AGREEMENT SETTINGS
# ============================================================================

ENABLE_MULTI_METRIC_AGREEMENT = True
AGREEMENT_THRESHOLD = 0.6  # Minimum fraction of metrics agreeing (60%)
REQUIRE_AGREEMENT_FOR_ALERT = False  # If True, requires agreement to trigger alert

# ============================================================================
# ADD-ON 5: HISTORICAL PERCENTILE SETTINGS
# ============================================================================

ENABLE_HISTORICAL_PERCENTILE = True
PERCENTILE_HISTORY_SIZE = 300  # Number of historical frames to maintain
PERCENTILE_THRESHOLD_LOW = 75  # Lower percentile threshold
PERCENTILE_THRESHOLD_HIGH = 95  # Upper percentile threshold

# ============================================================================
# ADD-ON 6: ZONAL RISK SETTINGS
# ============================================================================

ENABLE_ZONAL_RISK = True
ZONE_GRID_ROWS = 4  # Number of rows in zone grid
ZONE_GRID_COLS = 4  # Number of columns in zone grid
ZONE_RISK_LOW_THRESHOLD = 0.3  # Below this = LOW risk
ZONE_RISK_MEDIUM_THRESHOLD = 0.6  # Above this = MEDIUM risk
ZONE_RISK_HIGH_THRESHOLD = 0.8  # Above this = HIGH risk

# ============================================================================
# ADD-ON 7: SUDDEN REVERSAL SETTINGS
# ============================================================================

ENABLE_SUDDEN_REVERSAL = True
REVERSAL_ANGLE_THRESHOLD = 135  # Degrees (180 = complete reversal)
REVERSAL_MAGNITUDE_CHANGE = 2.0  # Multiplier for magnitude change detection
REVERSAL_LOOKBACK_FRAMES = 5  # Frames to look back for reversal detection

# ============================================================================
# ADD-ON 8: ROLLING BASELINE SETTINGS
# ============================================================================

ENABLE_ROLLING_BASELINE = True
BASELINE_ALPHA = 0.05  # EMA smoothing factor (0.05 = slow adaptation)
BASELINE_FREEZE_DURING_ANOMALY = True  # Don't update baseline during anomalies
BASELINE_UPDATE_INTERVAL = 1  # Update every N frames (1 = every frame)

# ============================================================================
# ADD-ON 9: PERFORMANCE METRICS SETTINGS
# ============================================================================

ENABLE_PERFORMANCE_TRACKING = True
EXPORT_PERFORMANCE_REPORTS = True  # Export JSON reports
PERFORMANCE_REPORT_PATH = "outputs/performance_metrics.json"
TRACK_MEMORY_USAGE = False  # Requires psutil (optional)

# ============================================================================
# RISK CLASSIFICATION SETTINGS
# ============================================================================

# Risk level thresholds
RISK_LOW_THRESHOLD = 0.3  # Below this = LOW risk
RISK_MEDIUM_THRESHOLD = 0.6  # Between LOW and HIGH = MEDIUM
RISK_HIGH_THRESHOLD = 0.8  # Above this = HIGH risk

# Risk score weights (must sum to 1.0)
RISK_WEIGHT_MOTION = 0.3
RISK_WEIGHT_DENSITY = 0.3
RISK_WEIGHT_ENTROPY = 0.2
RISK_WEIGHT_ADDONS = 0.2

# ============================================================================
# ALERT SYSTEM SETTINGS
# ============================================================================

# Alert verbosity
ALERT_LEVEL_VERBOSE = False  # If True, shows all detections including LOW
ALERT_SHOW_MEDIUM = True  # Show MEDIUM risk alerts
ALERT_SHOW_HIGH = True  # Show HIGH risk alerts

# Alert cooldown (prevent spam)
ALERT_COOLDOWN_SECONDS = 2.0  # Minimum time between alerts for same type

# Alert output
SAVE_ALERTS_TO_FILE = True
ALERT_LOG_PATH = "outputs/anomaly_detections.json"

# ============================================================================
# OUTPUT SETTINGS
# ============================================================================

# Status updates
STATUS_UPDATE_INTERVAL = 30  # Show status every N frames (30 = 1 sec at 30fps)
SHOW_FPS = True  # Display current FPS in status

# Output directories
OUTPUT_DIR = "outputs"
VIDEO_OUTPUT_DIR = "outputs/videos"
LOG_OUTPUT_DIR = "outputs/logs"

# ============================================================================
# DEBUG & TESTING SETTINGS
# ============================================================================

DEBUG_MODE = False  # Enable verbose debugging output
TEST_MODE = False  # Enable test-specific behavior
DEMO_MODE = True  # Clean, judge-ready output

# Visualization (for debugging only)
SHOW_VISUALIZATION = False  # Display live visualization (requires GUI)
SAVE_ANNOTATED_FRAMES = False  # Save frames with annotations

# ============================================================================
# ETHICS & PRIVACY SETTINGS
# ============================================================================

# Privacy guarantees
SAVE_RAW_FRAMES = False  # NEVER save original frames
SAVE_FACE_DATA = False  # NEVER detect or save face data
SAVE_PERSON_IDS = False  # NEVER track individuals
SAVE_BIOMETRICS = False  # NEVER infer biometric data

# What CAN be saved
SAVE_AGGREGATE_METRICS = True  # Crowd-level statistics only
SAVE_RISK_SCORES = True  # Risk assessments only
SAVE_TIMESTAMPS = True  # Frame numbers and timestamps only

# ============================================================================
# SYSTEM LIMITS (SAFETY)
# ============================================================================

MAX_FRAME_QUEUE_SIZE = 100  # Maximum buffered frames
MAX_MEMORY_MB = 2048  # Maximum memory usage (soft limit)
MAX_PROCESSING_TIME_MS = 50  # Target max time per frame (for 20fps)

# Emergency shutdown thresholds
EMERGENCY_MEMORY_LIMIT_MB = 4096  # Hard memory limit
EMERGENCY_FPS_THRESHOLD = 5  # Shutdown if FPS drops below this

# ============================================================================
# DEPLOYMENT MODES (OPTIONAL)
# ============================================================================

# Quick preset configurations
DEPLOYMENT_MODES = {
    "minimal": {
        # Core only, no add-ons
        "enable_addons": False,
        "alert_level_verbose": False,
    },
    "standard": {
        # All add-ons, standard thresholds
        "enable_addons": True,
        "alert_level_verbose": False,
    },
    "sensitive": {
        # Lower thresholds, more alerts
        "enable_addons": True,
        "z_score_threshold": 2.5,
        "alert_level_verbose": True,
    },
    "demo": {
        # Clean output for demonstrations
        "enable_addons": True,
        "demo_mode": True,
        "show_fps": True,
        "alert_level_verbose": False,
    }
}

# Active deployment mode
ACTIVE_MODE = "demo"  # Options: minimal, standard, sensitive, demo
