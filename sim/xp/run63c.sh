#!/bin/bash
cd /home/claude/sim/xp
[ -f res/bch63_exp6.json ] || CODE=bch63 NT=1 python3 exp6.py > res/bch63_exp6.out 2>&1
echo FIN > res/bch63_FINc
