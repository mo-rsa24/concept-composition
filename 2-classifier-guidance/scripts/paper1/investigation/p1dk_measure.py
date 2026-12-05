#!/usr/bin/env python3
"""Paper 1, P1-dk's quality reads (supervisor page, 2026-12-05 07:14 UTC, entry 'P1-dj (autoguidance on steps 16 to 31) FAILS ...
revision 2, P1-dk, registered'; bar unchanged from P1-di and P1-dj). p1dj_measure.py's reads unchanged (qi_measure.screen_reads and
qi_measure.classify_guarded), written to p1dk-quality.json and p1dk-classifier-guarded.json in --run.

Sets (launch_p1dk.sh): P1-cz's screen rows (paper1-p1cz-screen/rows), P1-dk's rows, and P1-dj's rows
(paper1-p1dj-screen/rows-a-w1.5-s16-31) as references read again in this one job, all on the 384 tuning touching cases.

Usage (co3 python):
  python p1dk_measure.py quality --run paper1-p1dk-screen/quality --sets p1cz_screen=paper1-p1cz-screen/rows,p1dk=...
  python p1dk_measure.py classifier --run paper1-p1dk-screen/quality --sets ...
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1dj_measure as pdj  # noqa: E402

pdj.FILES.update({"quality": "p1dk-quality.json", "classifier": "p1dk-classifier-guarded.json"})

if __name__ == "__main__":
    pdj.main()
