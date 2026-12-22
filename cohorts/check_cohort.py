"""Compare a rebuilt cohort folder with the list of windows used in the paper.

    python cohorts/check_cohort.py data/less_strict cohorts/less_strict_windows.txt
    python cohorts/check_cohort.py data/strict_clean427 cohorts/strict_windows.txt
"""
import sys
from pathlib import Path

folder, listing = Path(sys.argv[1]), Path(sys.argv[2])
want = set(listing.read_text(encoding="utf-8").split())
have = {p.name for p in folder.glob("*.npz")}
print(f"{len(want & have)} of {len(want)} windows of the paper present; "
      f"{len(want - have)} missing, {len(have - want)} extra")
for name in sorted(want - have)[:20]:
    print("  missing:", name)
for name in sorted(have - want)[:20]:
    print("  extra:  ", name)
sys.exit(0 if want <= have else 1)
