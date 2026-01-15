
import sys
sys.path.insert(0, '/Users/adityajadhav/Engineering/Development /My Projects/Crowd Safety Monitoring System')

from core.anomaly_detection import TemporalAnomalyDetector
from core.crowd_motion import CrowdMotionMetrics
import numpy as np

detector = TemporalAnomalyDetector(fps=30, enable_rolling_baseline=True)
for i in range(900):
    m = CrowdMotionMetrics(frame_number=i, timestamp_sec=i/30.0, flow_magnitude_mean=1.0, 
                          flow_magnitude_std=0.2, flow_magnitude_max=2.0,
                          flow_angle_entropy=0.3, flow_angle_std=0.5)
    detector.add_motion_metrics(m)
print('✓ TEST PASSED')
