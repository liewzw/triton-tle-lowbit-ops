#!/bin/bash
set -u
R=/workspace/quant_attention
W=/result/week3
cd /workspace
for i in 0 1 2; do
  for v in base s9_17 s11; do
    unset ZW_ANCHOR
    case $v in
      base) cp $R/attention_ascend.py.base $R/attention_ascend.py ;;
      s9_17) cp $R/attention_ascend.py.s9 $R/attention_ascend.py; export ZW_ANCHOR=17.0 ;;
      s11)  cp $R/attention_ascend.py.s11 $R/attention_ascend.py ;;
    esac
    echo "=== round $i $v $(date +%T) $(md5sum $R/attention_ascend.py | cut -d' ' -f1)"
    python3 $W/scalar_$v.py > $W/stage-$v-9$i.log 2>&1 || echo "FAIL $v round$i"
    mv $W/scalar-$v.json $W/scalar-$v-9$i.json 2>/dev/null || echo "NOJSON $v round$i"
  done
done
cp $R/attention_ascend.py.base $R/attention_ascend.py
echo "done $(date +%T) $(md5sum $R/attention_ascend.py | cut -d' ' -f1)"
