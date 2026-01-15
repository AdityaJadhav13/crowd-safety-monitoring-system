#!/usr/bin/env python3
"""
Test alert formatting with scenarios that trigger HIGH, MEDIUM, and LOW risk alerts.
"""

import numpy as np
import cv2
from main import PublicSafetyMonitoringSystem


def create_alert_test_video(output_path: str, fps: int = 30):
    """Create a video that will trigger various alert levels"""
    width, height = 640, 480
    total_frames = 150  # 5 seconds
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print(f"Creating test video: {output_path}")
    print(f"  Frames: {total_frames} ({total_frames/fps:.1f}s @ {fps} FPS)")
    
    for frame_num in range(total_frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        if frame_num < 30:
            # Phase 1: Normal baseline (1 second)
            # Small static crowd in center
            cv2.rectangle(frame, (250, 200), (390, 280), (50, 50, 50), -1)
            
        elif frame_num < 60:
            # Phase 2: Gradual gathering (1 second) - should trigger LOW/MEDIUM
            crowd_size = 140 + (frame_num - 30) * 5
            cv2.rectangle(frame, (200, 150), (200 + crowd_size, 330), (80, 80, 80), -1)
            
        elif frame_num < 90:
            # Phase 3: RAPID gathering (1 second) - HIGH RISK
            # Sudden density spike
            crowd_density = 200 + (frame_num - 60) * 10
            cv2.rectangle(frame, (100, 100), (540, 380), (120, 120, 120), -1)
            # Add motion blur effect (simulating rush)
            noise = np.random.randint(-30, 30, (height, width, 3), dtype=np.int16)
            frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            
        elif frame_num < 120:
            # Phase 4: High density + chaotic motion (1 second) - HIGH RISK
            cv2.rectangle(frame, (50, 50), (590, 430), (150, 150, 150), -1)
            # Add random patterns (chaos)
            for _ in range(100):
                x, y = np.random.randint(0, width), np.random.randint(0, height)
                cv2.circle(frame, (x, y), 10, (180, 180, 180), -1)
            
        else:
            # Phase 5: Return to normal (1 second) - LOW RISK
            cv2.rectangle(frame, (260, 210), (380, 270), (60, 60, 60), -1)
        
        writer.write(frame)
    
    writer.release()
    print(f"✓ Video created successfully\n")


def main():
    print("\n" + "="*70)
    print("ALERT FORMAT TEST")
    print("="*70 + "\n")
    
    # Create test video
    test_video = "/tmp/alert_format_test.mp4"
    create_alert_test_video(test_video, fps=30)
    
    # Run monitoring system
    print("="*70)
    print("RUNNING MONITORING SYSTEM")
    print("="*70 + "\n")
    
    system = PublicSafetyMonitoringSystem(
        video_path=test_video,
        output_log="/tmp/alert_format_test.log",
        json_output="/tmp/alert_format_test.json"
    )
    
    system.run()
    
    print("\n" + "="*70)
    print("TEST COMPLETE")
    print("="*70)
    print(f"\nLog file: /tmp/alert_format_test.log")
    print(f"JSON file: /tmp/alert_format_test.json")
    print("\nView logs:")
    print("  cat /tmp/alert_format_test.log")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
