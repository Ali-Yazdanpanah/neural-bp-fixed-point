#!/bin/bash
cd /home/claude/sim/xp
for c in 63b 63c; do
  if [ ! -f res/bch${c/63/63_FIN} ] && ! pgrep -f "run$c.sh" >/dev/null; then (nohup ./run$c.sh >/dev/null 2>&1 &); echo "restarted run$c"; fi
done
date +%H:%M; for f in res/bch63_exp3.log res/bch63_exp6.log; do [ -f $f ] && echo "$f: $(tail -1 $f | cut -c1-160)"; done
