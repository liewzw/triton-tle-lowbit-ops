import torch
per_head = torch.load("/result/week3/rowmax-layer2.pt", weights_only=True)
H = len(per_head)
g = torch.Generator().manual_seed(0)
pairs = []
print("%-8s%10s%10s%8s%8s" % ("head dui", "A_lo", "A_hi", "kuan", "hangshu"))
for p in range(H // 2):
    r = torch.cat([per_head[2 * p], per_head[2 * p + 1]])
    hi, lo = float(r.max()), float(r.min())
    pairs.append((r, hi - 15, lo + 14))
    print("%-8s%10.2f%10.2f%8.2f%8d" % ("%d,%d" % (2*p, 2*p+1), hi-15, lo+14, (lo+14)-(hi-15), r.numel()))
print("zuizhai %.2f" % min(h - l for _, l, h in pairs))
print("")
print("mei dui zai ziji de hang li cai N hang, 20 ci li ba dui quan anquan cai suan yi ci")
print("%-8s%10s%10s%10s" % ("N", "zhacha_hi", "zhacha_lo", "SAFE"))
for N in (64, 256, 1024, 2048, 4096, 8192):
    wh = wl = 0.0
    safe = 0
    for _ in range(20):
        ok = True
        for r, a_lo, a_hi in pairs:
            s = r if N >= r.numel() else r[torch.randint(0, r.numel(), (N,), generator=g)]
            shi, slo = float(s.max()), float(s.min())
            wh = max(wh, float(r.max()) - shi)
            wl = max(wl, slo - float(r.min()))
            if shi - 15 < a_lo or slo + 14 > a_hi:
                ok = False
        safe += ok
    print("%-8d%10.3f%10.3f%10s" % (N, wh, wl, "%d/20" % safe))
print("")
print("dengjiange kuabu")
print("%-8s%10s%8s" % ("meige", "quyang", "anquan"))
for st in (256, 64, 16, 4):
    ok, n = True, 0
    for r, a_lo, a_hi in pairs:
        s = r[::st]
        n = s.numel()
        if float(s.max()) - 15 < a_lo or float(s.min()) + 14 > a_hi:
            ok = False
    print("%-8d%10d%8s" % (st, n, "YES" if ok else "no"))
