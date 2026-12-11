import json, sys
e = json.load(open(sys.argv[1]))
r = e["rows"]["64"]
c = {}
for i in (r.get("pipe") or {}).values():
    c = i["counters"]
print("variant", e["variant"], "md5", e["module_md5"][:8])
print("端到端 %.4f ms  Duration %.1f  aiv_vec %.1f" %
      (r["median_ms"]["low_bit"], c["Duration(us)"], c["aiv_vec_time(us)"]))
print("L2", r["relative_l2"])
