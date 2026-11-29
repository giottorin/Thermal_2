"""Run every manual-math selfcheck: manual implementations vs the library
calls they mirror. Output goes into the report as verification evidence.
Run: .venv/bin/python -m src.manual.check_all
"""
import importlib, sys, os
os.chdir("/Users/arina_1/PycharmProject/thermal2")

MODS = ["metrics", "probs", "cluster", "morphology", "optimize", "stats"]
ok = True
for name in MODS:
    try:
        m = importlib.import_module(f"src.manual.{name}")
        m.selfcheck()
    except Exception as e:
        ok = False
        print(f"selfcheck {name}: FAIL {type(e).__name__}: {e}")
print("ALL MANUAL CHECKS " + ("PASSED" if ok else "FAILED"))
sys.exit(0 if ok else 1)
