@echo off
REM Salt sweep of the public 33.62 bundle on this PC. Safe to stop and rerun: finished runs are skipped.
REM Needs 64-bit Python 3.10-3.14 on PATH (kickmix has Windows wheels for all of them).
REM On Windows each verifier runs on ONE core (no fork), so salts run side by side with --jobs.
REM dqi is left out: one dqi process uses most of the RAM; run it on Kaggle (tools\kaggle_dqi_salts.py).
cd /d "%~dp0.."
python -m pip install --quiet numpy scipy kickmix
python tools\run_checks.py submission --tasks invsqrt,dfthcsos --salts 8 --label public_3362 --jobs 6
pause
