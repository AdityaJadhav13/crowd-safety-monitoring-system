#!/usr/bin/env python3
"""
Convenience script to process all videos in the input_videos/ folder.
Outputs alerts to output_alerts/ folder.

Usage:
    python run_monitoring.py
    
This will process all video files in input_videos/ and generate alerts.
"""

import os
import sys
from pathlib import Path
from main import PublicSafetyMonitoringSystem


def main():
    # Setup paths
    project_dir = Path(__file__).parent
    input_dir = project_dir / "input_videos"
    output_dir = project_dir / "output_alerts"
    
    # Ensure directories exist
    input_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)
    
    # Find all video files
    video_extensions = {'.mp4', '.avi', '.mov', '.MP4', '.AVI', '.MOV', '.mkv', '.MKV'}
    video_files = [f for f in input_dir.iterdir() if f.suffix in video_extensions]
    
    if not video_files:
        print("\n" + "="*70)
        print("NO VIDEO FILES FOUND")
        print("="*70)
        print(f"\nPlease copy video files to: {input_dir}")
        print("\nSupported formats: MP4, AVI, MOV, MKV")
        print("\nExample:")
        print(f"  cp ~/Desktop/my_video.mp4 \"{input_dir}/\"")
        print("\nThen run this script again.")
        print("="*70 + "\n")
        return
    
    print("\n" + "="*70)
    print("PUBLIC SAFETY MONITORING - BATCH PROCESSING")
    print("="*70)
    print(f"\nInput directory:  {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"\nFound {len(video_files)} video file(s):")
    for i, video in enumerate(video_files, 1):
        file_size = video.stat().st_size / (1024 * 1024)  # MB
        print(f"  {i}. {video.name} ({file_size:.1f} MB)")
    print("\n" + "="*70 + "\n")
    
    # Process each video
    for i, video_path in enumerate(video_files, 1):
        video_name = video_path.stem  # Filename without extension
        
        print(f"\n{'='*70}")
        print(f"PROCESSING VIDEO {i}/{len(video_files)}: {video_path.name}")
        print(f"{'='*70}\n")
        
        # Setup output files for this video
        log_file = output_dir / f"{video_name}_alerts.log"
        json_file = output_dir / f"{video_name}_alerts.json"
        
        try:
            # Initialize and run monitoring system
            system = PublicSafetyMonitoringSystem(
                video_path=str(video_path),
                output_log=str(log_file),
                json_output=str(json_file)
            )
            
            system.run()
            
            print(f"\n✓ Video processed successfully!")
            print(f"  Alerts saved to: {log_file}")
            print(f"  JSON data: {json_file}")
            
        except Exception as e:
            print(f"\n✗ ERROR processing {video_path.name}:")
            print(f"  {str(e)}")
            import traceback
            traceback.print_exc()
            continue
    
    print("\n" + "="*70)
    print("BATCH PROCESSING COMPLETE")
    print("="*70)
    print(f"\nAll alerts saved to: {output_dir}")
    print("\nTo view results:")
    print(f"  ls -lh \"{output_dir}\"")
    print(f"  cat \"{output_dir}\"/*_alerts.log")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
