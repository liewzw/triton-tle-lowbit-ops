#!/bin/bash
set -u
R=/workspace/quant_attention
W=/result/week3
cd /workspace
for i in 0 1 2; do
  for v in base s6_16 s6_17 s6_18; do
    case $v in
      base) M=base ;;
      *)    M=s6_${v#s6_}p0 ;;
    esac
    cp $R/attention_ascend.py.$M $R/attention_ascend.py
    echo "=== round $i $v $(date +%T) $(md5sum $R/attention_ascend.py | cut -d' ' -f1)"
    python3 $W/scalar_$v.py > $W/stage-$v-7$i.log 2>&1 || echo "FAIL $v round$i"
    mv $W/scalar-$v.json $W/scalar-$v-7$i.json 2>/dev/null || echo "NOJSON $v round$i"
  done
done
cp $R/attention_ascend.py.base $R/attention_ascend.py
echo "done $(date +%T) $(md5sum $R/attention_ascend.py | cut -d' ' -f1)"
