import glob, json, statistics as st
K = ["Duration(us)", "aiv_vec_time(us)", "aiv_scalar_time(us)", "aiv_mte2_time(us)",
     "aiv_mte3_time(us)", "aic_scalar_time(us)", "aic_mac_time(us)", "aic_fixpipe_time(us)"]
LAD = [("vfloor", "4[012]"), ("s1", "5[012]"), ("s2", "5[012]"),
       ("s3", "5[012]"), ("s4", "5[012]"), ("base", "5[012]")]
def load(tag, pat):
    out = []
    for p in sorted(glob.glob("/result/week3/scalar-%s-%s.json" % (tag, pat))):
        e = json.load(open(p))
        r = e["rows"]["64"]
        c = {}
        for i in (r.get("pipe") or {}).values():
            c = i["counters"]
        out.append((r["median_ms"]["low_bit"], r.get("relative_l2"), c,
                    e.get("module_md5", "?")[:8], e.get("variant", "?")))
    return out
rows = []
for tag, pat in LAD:
    d = load(tag, pat)
    if not d:
        print("缺", tag); continue
    md = lambda f: st.median([f(x) for x in d])
    rows.append((tag, len(d), md(lambda x: x[0]),
                 {k: st.median([x[2][k] for x in d]) for k in K},
                 max(x[0] for x in d) - min(x[0] for x in d),
                 sorted({x[3] for x in d}), sorted({x[4] for x in d})))
print("%-8s%4s%11s%11s%9s  %s %s" % ("阶段", "n", "端到端ms", "Duration", "极差ms", "md5", "variant"))
for t, n, ms, c, g, m5, vr in rows:
    print("%-8s%4d%11.4f%11.1f%9.4f  %s %s" % (t, n, ms, c["Duration(us)"], g, m5, vr))
print()
print("%-10s%12s%12s%12s%12s" % ("相邻差分", "ΔDuration", "Δaiv_vec", "Δaiv_scalar", "Δ端到端ms"))
for a, b in zip(rows, rows[1:]):
    print("%-10s%12.1f%12.1f%12.1f%12.4f" % (
        a[0] + "→" + b[0],
        b[3]["Duration(us)"] - a[3]["Duration(us)"],
        b[3]["aiv_vec_time(us)"] - a[3]["aiv_vec_time(us)"],
        b[3]["aiv_scalar_time(us)"] - a[3]["aiv_scalar_time(us)"],
        b[2] - a[2]))
print()
for k in K:
    print("%-24s" % k, "  ".join("%9.1f" % r[3][k] for r in rows))
