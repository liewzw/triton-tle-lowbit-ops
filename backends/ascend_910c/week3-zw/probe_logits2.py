import math, sys, torch, torch_npu  # noqa: F401
from pathlib import Path
from quant_attention.benchmark import packed_heads
from quant_attention.cache import quantize_token_heads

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
rowmax = []
for h in range(H):
    kv = h // (H // KVH)
    kch, ksh = kc[kv].to(torch.float32), ks[kv].to(torch.float32)
    for lo in range(0, Q, 128):
        a = qc[h, lo:lo + 64].to(torch.float32)
        sc = qs[h, lo:lo + 64].to(torch.float32) * QK
        vis = min(lo + 64, K)
        m = (a @ kch[:vis].T) * sc[:, None] * ksh[None, :vis]
        rowmax += m.amax(dim=1).tolist()
rm = torch.tensor(rowmax)
lo_, hi_ = float(rm.min()), float(rm.max())
print("行数 %d  逐行最大: min %.3f  p1 %.3f  中位 %.3f  max %.3f" %
      (rm.numel(), lo_, float(rm.quantile(0.01)), float(rm.median()), hi_))
print("落差 %.3f" % (hi_ - lo_))
print("A 的可行区间 [%.2f, %.2f]%s" % (hi_ - 15, lo_ + 14, "" if hi_ - 15 <= lo_ + 14 else "  <-- 空,固定 A 不可行"))
