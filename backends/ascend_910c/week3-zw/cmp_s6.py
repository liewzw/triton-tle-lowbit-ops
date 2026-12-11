import glob, json, statistics as st
K = ["Duration(us)", "aiv_vec_time(us)", "aiv_scalar_time(us)",
     "aic_scalar_time(us)", "aic_mac_time(us)", "aic_fixpipe_time(us)"]
def load(tag):
    out = []
    for p in sorted(glob.glob("/result/week3/scalar-%s-7[012].json" % tag)):
        e = json.load(open(p)); r = e["rows"]["64"]; c = {}
        for i in (r.get("pipe") or {}).values():
            c = i["counters"]
        out.append((r["median_ms"]["low_bit"], r.get("relative_l2"), c, e["module_md5"][:8]))
    return out
rows = [(t, load(t)) for t in ("base", "s6_16", "s6_17", "s6_18")]
b = dict(zip(K, [st.median([x[2][k] for x in rows[0][1]]) for k in K]))
bm = st.median([x[0] for x in rows[0][1]])
print("%-8s%4s%11s%10s%11s%11s  %s" % ("变体", "n", "端到端ms", "Δms", "Duration", "ΔDur", "L2"))
for t, d in rows:
    if not d:
        print("缺", t); continue
    ms = st.median([x[0] for x in d])
    du = st.median([x[2]["Duration(us)"] for x in d])
    l2 = sorted({round(x[1], 10) for x in d})
    print("%-8s%4d%11.4f%10.4f%11.1f%11.1f  %s" % (t, len(d), ms, ms - bm, du, du - b["Duration(us)"], l2))
print()
for k in K:
    print("%-22s" % k, "  ".join("%9.1f" % st.median([x[2][k] for x in d]) for t, d in rows if d))
print("md5", [(t, sorted({x[3] for x in d})) for t, d in rows if d])
