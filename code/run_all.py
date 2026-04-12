from __future__ import annotations

import subprocess
import sys
from pathlib import Path


SCRIPTS = [
    "01_preprocess.py",
    "02_eda_si.py",
    "hypothesis_testing.py",
    "03_train_models.py",
    "04_gis_map.py",
    "05_uncertainty_scenario.py",
]


def main() -> None:
    root = Path(__file__).resolve().parent
    for script in SCRIPTS:
        script_path = root / script
        print(f"\n=== Running {script} ===")
        subprocess.run([sys.executable, str(script_path)], check=True)
    print("\nPipeline complete.")


if __name__ == "__main__":
    main()

