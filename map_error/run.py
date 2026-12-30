"""Run the analyses under map error and check them against the published tables (release v1.1.0).

    python map_error/run.py

Writes outputs/map_error/placement_robustness.csv and outputs/map_error/sensor_ladder.csv and compares their
SHA-256 with map_error/sha256.json, the tables of the CMA paper, version 4. Each script also checks itself first:
placement_robustness.py reproduces the published maximin set and the shifted-map record of reference/two_stage.csv,
and sensor_ladder.py reproduces the 486 dilated rows of placement_robustness.csv.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "outputs" / "map_error"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for script in ("placement_robustness.py", "sensor_ladder.py"):
        subprocess.run([sys.executable, str(HERE / script), "--output", str(OUT)], check=True)
    pins = json.loads((HERE / "sha256.json").read_text(encoding="utf-8"))
    bad = [name for name, expected in pins.items()
           if hashlib.sha256((OUT / name).read_bytes()).hexdigest() != expected]
    if bad:
        raise SystemExit("differs from the published table: " + ", ".join(bad))
    print("map_error: %d tables equal to the published ones" % len(pins))


if __name__ == "__main__":
    main()
