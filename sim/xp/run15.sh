#!/bin/bash
cd /home/claude/sim/xp
for s in exp5 exp3 eval exp6; do
  [ -f res/bch15_$s.json ] && continue
  f=$s.py; [ $s = eval ] && f=eval_train.py
  CODE=bch15 NT=1 python3 $f > res/bch15_$s.out 2>&1
done
echo FIN > res/bch15_FIN
