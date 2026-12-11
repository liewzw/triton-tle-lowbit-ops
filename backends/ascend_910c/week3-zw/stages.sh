#!/bin/bash
set -u
R=/workspace/quant_attention
W=/result/week3
cd /workspace
for i in 0 1 2; do
  for v in base s1 s2 s3 s4; do
    cp $R/attention_ascend.py.$v $R/attention_ascend.py
    echo "=== round $i $v $(date +%T) $(md5sum $R/attention_ascend.py | cut -d' ' -f1)"
    python3 $W/scalar_$v.py > $W/stage-$v-5$i.log 2>&1 || echo "FAIL $v round$i"
    mv $W/scalar-$v.json $W/scalar-$v-5$i.json 2>/dev/null || echo "NOJSON $v round$i"
  done
done
cp $R/attention_ascend.py.base $R/attention_ascend.py
echo "done $(date +%T) $(md5sum $R/attention_ascend.py | cut -d' ' -f1)"
