import math, sys, torch, torch_npu  # noqa: F401
from pathlib import Path
from quant_attention.benchmark import packed_heads
from quant_attention.cache import quantize_token_heads

# 量两件事:
#   1. 16 个 head 各自的 A 可行区间差多少 -> 要不要 per-head A
#   2. 采样 N 行估出来的区间,相对全量真区间外扩多少 -> 标定要留多少余量
# 采样的危险方向:漏掉真 max 所在的行 -> hi 被低估 -> 区间上界 hi-15 偏小;
# 漏掉真 min -> lo 被高估 -> 下界 lo+14 偏大。两头都让估计区间比真区间宽,
# 落在宽出来那一截里的 A 会让 exp2 溢出 fp16,而且不报错。

QK = float(sys.argv[1]) if len(sys.argv) > 1 else math.log2(math.e) / math.sqrt(128)
DEV, BITS = "npu", 8
B, H, KVH, Q, K, D = 1, 16, 2, 8192, 32768, 128
d = torch.load(Path("/result/week2/rank0-layer2.pt"), map_location="cpu", weights_only=True)
q_fp = d["query"].permute(1, 0, 2).unsqueeze(0).to(DEV, torch.float16).contiguous()
k_fp = d["key"].permute(1, 0, 2).unsqueeze(0).to(DEV, torch.float16).contiguous()
pq = quantize_token_heads(packed_heads(q_fp), bits=BITS)
pk = quantize_token_heads(packed_heads(k_fp), bits=BITS)
qc = pq.codes.reshape(B, Q, H, D).permute(0, 2, 1, 3)[0]
qs = pq.scales.reshape(B, Q, H).permute(0, 2, 1)[0]
kc = pk.codes.reshape(B, K, KVH, D).permute(0, 2, 1, 3)[0]
ks = pk.scales.reshape(B, K, KVH).permute(0, 2, 1)[0]
print("QK_SCALE =", QK)

per_head = []
for h in range(H):
    kv = h // (H // KVH)
    kch, ksh = kc[kv].to(torch.float32), ks[kv].to(torch.float32)
    acc = []
    for lo in range(0, Q, 128):
        a = qc[h, lo:lo + 64].to(torch.float32)
        sc = qs[h, lo:lo + 64].to(torch.float32) * QK
        vis = min(lo + 64, K)
        m = (a @ kch[:vis].T) * sc[:, None] * ksh[None, :vis]
        acc.append(m.amax(dim=1).cpu())
    per_head.append(torch.cat(acc))

allrows = torch.cat(per_head)
G_HI, G_LO = float(allrows.max()), float(allrows.min())
G_A = (G_HI - 15, G_LO + 14)
print("全量 %d 行  逐行最大 %.3f .. %.3f  落差 %.3f" % (allrows.numel(), G_LO, G_HI, G_HI - G_LO))
print("全量 A 可行区间 [%.2f, %.2f]  宽 %.2f%s"
      % (G_A[0], G_A[1], G_A[1] - G_A[0], "" if G_A[0] <= G_A[1] else "  <-- 空"))

print("")
print("--- 每个 head 单独看 ---")
print("%-5s%10s%10s%10s%10s%8s" % ("head", "min", "max", "A_lo", "A_hi", "宽"))
his, los = [], []
for h in range(H):
    r = per_head[h]
    hi, lo = float(r.max()), float(r.min())
    his.append(hi); los.append(lo)
    print("%-5d%10.3f%10.3f%10.2f%10.2f%8.2f" % (h, lo, hi, hi - 15, lo + 14, (lo + 14) - (hi - 15)))
inter = (max(h - 15 for h in his), min(l + 14 for l in los))
print("各 head 区间交集 [%.2f, %.2f]  宽 %.2f%s"
      % (inter[0], inter[1], inter[1] - inter[0],
         "" if inter[0] <= inter[1] else "  <-- 空,这一层就得 per-head A"))
print("head 间 max 的极差 %.3f,min 的极差 %.3f" % (max(his) - min(his), max(los) - min(los)))

print("")
print("--- 采样 N 行能不能代表全量 ---")
print("%-8s%10s%10s%8s" % ("N", "hi低估", "lo高估", "SAFE"))
g = torch.Generator().manual_seed(0)
n_total = allrows.numel()
for N in (64, 256, 1024, 4096, 16384):
    dhi, dlo, safe = [], [], 0
    for _ in range(20):
        idx = torch.randint(0, n_total, (N,), generator=g)
        s = allrows[idx]
        shi, slo = float(s.max()), float(s.min())
        dhi.append(G_HI - shi)
        dlo.append(slo - G_LO)
        if shi - 15 >= G_A[0] and slo + 14 <= G_A[1]:
            safe += 1
    print("%-8d%10.3f%10.3f%8s"
          % (N, float(torch.tensor(dhi).max()), float(torch.tensor(dlo).max()), "%d/20" % safe))

print("")
print("--- 等间隔采样(建图时跨步取,比随机好实现) ---")
print("%-8s%10s%10s%8s" % ("每隔", "A_lo", "A_hi", "安全"))
for stride in (1024, 256, 64, 16):
    s = allrows[::stride]
    shi, slo = float(s.max()), float(s.min())
    ok = shi - 15 >= G_A[0] and slo + 14 <= G_A[1]
    print("%-8d%10.2f%10.2f%8s  (取 %d 行)" % (stride, shi - 15, slo + 14, "是" if ok else "否", s.numel()))
