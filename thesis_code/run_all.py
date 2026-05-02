#!/usr/bin/env python3
"""
Complete Experimental Pipeline Runner

This script runs the entire thesis experimental pipeline in the correct order:
1. All model training experiments (Random Forest, Logistic Regression, Linear SVM)
2. Business impact analysis (alerts analysis)
3. Publication plots generation

Author: Thesis Project - ML-based IDS Robustness Study
"""

import os
import sys
import subprocess
import time
from datetime import datetime

def run_script(script_path: str, description: str) -> bool:
    """
    Run a Python script and handle errors gracefully.
    
    Args:
        script_path: Path to the Python script
        description: Human-readable description for logging
        
    Returns:
        True if successful, False if failed
    """
    print(f"\n{'='*60}")
    print(f"RUNNING: {description}")
    print(f"Script: {script_path}")
    print(f"Start time: {datetime.now().strftime('%H:%M:%S')}")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    try:
        # Run the script
        result = subprocess.run([sys.executable, script_path], 
                              capture_output=False, 
                              text=True,
                              check=True)
        
        elapsed = time.time() - start_time
        print(f"\n✓ COMPLETED: {description}")
        print(f"Elapsed time: {elapsed:.1f} seconds")
        return True
        
    except subprocess.CalledProcessError as e:
        elapsed = time.time() - start_time
        print(f"\n✗ FAILED: {description}")
        print(f"Error code: {e.returncode}")
        print(f"Elapsed time: {elapsed:.1f} seconds")
        return False
    except Exception as e:
        elapsed = time.time() - start_time
        print(f"\n✗ ERROR: {description}")
        print(f"Exception: {str(e)}")
        print(f"Elapsed time: {elapsed:.1f} seconds")
        return False


def check_data_availability() -> bool:
    """
    Check if required data files are available.
    
    Returns:
        True if data files found, False otherwise
    """
    required_files = [
        "data/Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
        "data/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
    ]
    
    missing_files = []
    for file_path in required_files:
        if not os.path.exists(file_path):
            missing_files.append(file_path)
    
    if missing_files:
        print("❌ MISSING DATA FILES:")
        for file_path in missing_files:
            print(f"  - {file_path}")
        print("\nPlease ensure CIC-IDS2017 dataset files are in the data/ directory.")
        print("Required files:")
        for file_path in required_files:
            print(f"  - {file_path}")
        return False
    
    print("✓ Data files verified")
    return True


def check_dependencies() -> bool:
    """
    Check if required Python packages are installed.
    
    Returns:
        True if all dependencies available, False otherwise
    """
    required_packages = [
        'numpy', 'pandas', 'sklearn', 'matplotlib', 'seaborn', 'joblib'
    ]
    
    missing_packages = []
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            if package == 'sklearn':
                try:
                    __import__('scikit-learn')
                except ImportError:
                    missing_packages.append('scikit-learn')
            else:
                missing_packages.append(package)
    
    if missing_packages:
        print("❌ MISSING PYTHON PACKAGES:")
        for package in missing_packages:
            print(f"  - {package}")
        print("\nInstall missing packages with:")
        print("pip install -r requirements.txt")
        return False
    
    print("✓ Python dependencies verified")
    return True


def main():
    """
    Run the complete experimental pipeline.
    """
    pipeline_start = time.time()
    
    print("🚀 THESIS EXPERIMENTAL PIPELINE")
    print("ML-based IDS Robustness Study")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)
    
    # Pre-flight checks
    print("Running pre-flight checks...")
    
    if not check_dependencies():
        print("\n❌ Dependency check failed. Aborting pipeline.")
        sys.exit(1)
    
    if not check_data_availability():
        print("\n❌ Data availability check failed. Aborting pipeline.")
        sys.exit(1)
    
    # Create output directories
    os.makedirs("results", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    
    print("\n✓ Pre-flight checks passed")
    
    # Define experimental pipeline
    experiments = [
        ("src/run_lab_rf.py", "Random Forest Robustness Experiments"),
        ("src/run_lab_lr.py", "Logistic Regression Robustness Experiments"), 
        ("src/run_lab_svm.py", "Linear SVM Robustness Experiments"),
        ("src/alerts_analysis.py", "Business Impact Analysis (Missed Alerts)"),
        ("src/analysis.py", "Publication-Quality Plots Generation")
    ]
    
    # Track results
    results = []
    
    # Run experiments in sequence
    for script_path, description in experiments:
        if os.path.exists(script_path):
            success = run_script(script_path, description)
            results.append((description, success))
        else:
            print(f"\n❌ SCRIPT NOT FOUND: {script_path}")
            results.append((description, False))
    
    # Final summary
    total_elapsed = time.time() - pipeline_start
    
    print("\n" + "="*80)
    print("🏁 EXPERIMENTAL PIPELINE COMPLETE")
    print("="*80)
    
    print(f"Total execution time: {total_elapsed:.1f} seconds ({total_elapsed/60:.1f} minutes)")
    print(f"Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    print("\nEXECUTION SUMMARY:")
    success_count = 0
    for description, success in results:
        status = "✓ PASS" if success else "✗ FAIL"
        print(f"  {status}: {description}")
        if success:
            success_count += 1
    
    print(f"\nSuccess rate: {success_count}/{len(results)} experiments completed")
    
    if success_count == len(results):
        print("\n🎉 ALL EXPERIMENTS COMPLETED SUCCESSFULLY!")
        print("\nGenerated outputs:")
        print("  📊 Results: results/metrics_*.csv")
        print("  📈 Business analysis: results/alerts_offline_*.csv") 
        print("  📉 Visualizations: results/*.png")
        print("  🤖 Models: models/baseline_*.joblib")
        print("\nThe thesis experimental work is complete and ready for analysis.")
    else:
        failed_count = len(results) - success_count
        print(f"\n⚠️  {failed_count} EXPERIMENTS FAILED")
        print("Please check error messages above and resolve issues before proceeding.")
        sys.exit(1)


if __name__ == "__main__":
    main()
