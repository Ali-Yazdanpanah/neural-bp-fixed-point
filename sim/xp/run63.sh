#!/bin/bash
cd /home/claude/sim/xp
grep -q "ALL DONE" res/bch63_train.log || CODE=bch63 NT=1 STEPS=3000 python3 train_all.py > res/bch63_train.out 2>&1
for s in eval exp5 exp3 exp6; do
  [ -f res/bch63_$s.json ] && continue
  f=$s.py; [ $s = eval ] && f=eval_train.py
  CODE=bch63 NT=1 python3 $f > res/bch63_$s.out 2>&1
done
echo FIN > res/bch63_FIN
