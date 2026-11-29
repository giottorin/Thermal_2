#!/bin/bash
cd /Users/arina_1/PycharmProject/thermal2
while ! grep -q "NIGHT3 DONE" runs/overnight3.log 2>/dev/null; do sleep 120; done
.venv/bin/python -m src.eval.aggregate >> runs/overnight4.log 2>&1
echo "NIGHT4 DONE" >> runs/overnight4.log
