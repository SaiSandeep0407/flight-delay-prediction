"""Run the full pipeline in order: prepare -> EDA -> models -> interpretation.

Usage (from the project root):
    python run_all.py
"""

import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
STEPS = [
    "src/01_prepare.py",
    "src/02_eda.py",
    "src/03_models.py",
    "src/04_interpret.py",
]


def main():
    os.chdir(ROOT)
    for step in STEPS:
        print(f"\n=== Running {step} ===", flush=True)
        t0 = time.time()
        code = subprocess.call([sys.executable, "-u", step])
        print(f"=== {step} finished with exit code {code} in {time.time() - t0:.0f}s ===",
              flush=True)
        if code != 0:
            sys.exit(code)
    print("\nAll steps finished.")


if __name__ == "__main__":
    main()
