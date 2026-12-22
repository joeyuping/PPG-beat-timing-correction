#!/usr/bin/env python3
"""Reset the board, collect the benchmark's JSON lines and save results/<name>.json.

    python read_results.py --port COM5 --name esp32s
"""
import argparse
import json
import statistics as st
import time
from pathlib import Path

import serial

p = argparse.ArgumentParser()
p.add_argument("--port", required=True)
p.add_argument("--name", default="esp32s")
p.add_argument("--timeout", type=float, default=300)
a = p.parse_args()

rows, end = [], time.time() + a.timeout
with serial.Serial(a.port, 115200, timeout=1) as s:
    s.dtr, s.rts = False, True      # EN low: reset
    time.sleep(0.2)
    s.reset_input_buffer()
    s.rts = False
    while time.time() < end:
        line = s.readline().decode("utf-8", "replace").strip()
        if line.startswith("{"):
            print(line)
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                raise SystemExit(f"corrupted line: {line}")
            if rows[-1]["type"] in ("done", "error"):
                break
if not rows or rows[-1]["type"] != "done":
    raise SystemExit("benchmark did not finish")
out = Path(__file__).resolve().parent / "results"
out.mkdir(exist_ok=True)
(out / f"{a.name}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
for m in ("calibrated", "cnn"):
    r = [x for x in rows if x["type"] == "latency" and x["model"] == m]
    print(f"{m}: median over windows {st.median(x['median_us'] for x in r) / 1000:.3f} ms, "
          f"max deviation from desktop {max(x['max_abs_err_ms'] for x in r):.6f} ms, errors {sum(x['rc'] != 0 for x in r)}")
