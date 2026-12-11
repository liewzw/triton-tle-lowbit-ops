import math, torch, torch_npu  # noqa: F401
from pathlib import Path
from quant_attention.benchmark import packed_heads
from quant_attention.cache import quantize_token_heads

QK = math.log2(math.e) / math.sqrt(128)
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
rowmax, scale = [], []
for h in range(H):
    kv = h // (H // KVH)
    kch, ksh = kc[kv].to(torch.float32), ks[kv].to(torch.float32)
    for lo in range(0, Q, 128):
        a = qc[h, lo:lo + 64].to(torch.float32)
        sc = qs[h, lo:lo + 64].to(torch.float32) * QK
        vis = min(lo + 64, K)
        m = (a @ kch[:vis].T) * sc[:, None] * ksh[None, :vis]
        rowmax += m.amax(dim=1).tolist()
        scale += sc.tolist()
rm, sc = torch.tensor(rowmax), torch.tensor(scale)
print("sc 范围 %.5f .. %.5f  (%.1fx)" % (float(sc.min()), float(sc.max()), float(sc.max() / sc.min())))
print("rowmax/sc 范围 %.1f .. %.1f  (%.2fx)" %
      (float((rm / sc).min()), float((rm / sc).max()), float((rm / sc).max() / (rm / sc).min())))
lo_R = float(((rm - 15) / sc).max())
hi_R = float(((rm + 14) / sc).min())
print("a_i = sc_i * R 的可行 R 区间 [%.1f, %.1f]%s" %
      (lo_R, hi_R, "  宽 %.1f" % (hi_R - lo_R) if lo_R <= hi_R else "  <-- 空"))
if lo_R <= hi_R:
    R = 0.5 * (lo_R + hi_R)
    err = rm - sc * R
    print("取 R=%.1f 时 rowmax - a 的范围 %.2f .. %.2f (要落在 -14 .. 15)" %
          (R, float(err.min()), float(err.max())))
