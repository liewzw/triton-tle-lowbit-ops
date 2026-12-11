import math, torch, torch_npu  # noqa: F401
from pathlib import Path
from quant_attention.benchmark import packed_heads
from quant_attention.cache import quantize_token_heads

QK = math.log2(math.e) / math.sqrt(128)
DEV, BITS, PAGE = "npu", 8, 128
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
e_page0, e_sub16 = [], []
for h in range(0, H, 4):
    kv = h // (H // KVH)
    kch, ksh = kc[kv].to(torch.float32), ks[kv].to(torch.float32)
    for lo in range(PAGE, Q, 512):
        a = qc[h, lo:lo + 64].to(torch.float32)
        sc = qs[h, lo:lo + 64].to(torch.float32) * QK
        vis = min(lo + 64, K)
        m = (a @ kch[:vis].T) * sc[:, None] * ksh[None, :vis]
        full = m.amax(dim=1)
        e_page0 += (full - m[:, :PAGE].amax(dim=1)).tolist()
        e_sub16 += (full - m[:, ::8].amax(dim=1)).tolist()
for name, v in (("全列max - 第一页max", e_page0), ("全列max - 每8列取样max", e_sub16)):
    t = torch.tensor(v)
    print("%-22s min %6.2f  中位 %6.2f  p99 %6.2f  max %6.2f" %
          (name, float(t.min()), float(t.median()), float(t.quantile(0.99)), float(t.max())))
print("预算:anchor 低估不能超过 15,高估不能超过 14")
