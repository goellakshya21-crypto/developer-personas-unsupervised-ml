"""
═══════════════════════════════════════════════════════════════════════
 run_pipeline.py  -  Run the full analysis end-to-end
═══════════════════════════════════════════════════════════════════════
 Executes phases 1 through 5 of the pipeline in order:

   1. Preprocess     (6,350 file-rows -> 373 unique commits)
   2. Exploratory    (3 EDA plots)
   3. Clustering     (K-Means + PCA, 5 plots)
   4. Profiling      (cluster -> persona translation)

 Usage:
   python run_pipeline.py

 Pre-requisites:
   data/github_data_cleaned.csv must exist.
   Install dependencies via:  pip install -r requirements.txt
═══════════════════════════════════════════════════════════════════════
"""

import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"

STEPS = [
    ("Preprocess",            "1_preprocess.py"),
    ("Exploratory analysis",  "2_exploratory_analysis.py"),
    ("Clustering",            "3_clustering.py"),
    ("Persona profiling",     "4_persona_profiling.py"),
]


def run(name, script):
    """Run one phase script and forward its output to stdout."""
    print("\n" + "#" * 70)
    print(f"#  Phase: {name}")
    print(f"#  Script: {script}")
    print("#" * 70)
    result = subprocess.run([sys.executable, str(SRC / script)])
    if result.returncode != 0:
        sys.exit(f"\n[ERROR] {script} failed with code {result.returncode}")


def main():
    for name, script in STEPS:
        run(name, script)
    print("\n" + "=" * 70)
    print(" Pipeline complete. See data/ and plots/ for outputs.")
    print("=" * 70)


if __name__ == "__main__":
    main()
