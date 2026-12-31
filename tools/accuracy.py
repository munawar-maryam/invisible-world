"""Compare the app with pulses you counted by hand.

Press L in the app to save readings to readings.csv, fill in the manual_bpm
column, then run:  python tools/accuracy.py readings.csv
"""

import csv
import sys
from statistics import mean


def errors(rows: list[dict], trusted: bool) -> list[float]:
    return [
        abs(float(row["app_bpm"]) - float(row["manual_bpm"]))
        for row in rows
        if row["app_bpm"] and row["manual_bpm"] and (row["verdict"] == "TRUSTED") == trusted
    ]


def summary(rows: list[dict]) -> str:
    lines = ["| Readings | Count | Average error (BPM) | Worst error (BPM) |", "|---|---|---|---|"]
    for name, trusted in (("Trusted", True), ("Not trusted", False)):
        found = errors(rows, trusted)
        if found:
            lines.append(f"| {name} | {len(found)} | {mean(found):.1f} | {max(found):.1f} |")
        else:
            lines.append(f"| {name} | 0 | - | - |")
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    with open(sys.argv[1], newline="") as file:
        print(summary(list(csv.DictReader(file))))
