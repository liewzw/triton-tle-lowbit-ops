import torch, torch_npu  # noqa: F401
from pathlib import Path
from quant_attention.benchmark import packed_heads
from quant_attention.cache import quantize_token_heads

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
print("qs", float(qs.min()), float(qs.max()), "ks", float(ks.min()), float(ks.max()))
rowmax, gmax = [], -1e30
for h in range(H):
    kv = h // (H // KVH)
    kch, ksh = kc[kv].to(torch.float32), ks[kv].to(torch.float32)
    for lo in range(Q - 256, Q, 64):
        a = qc[h, lo:lo + 64].to(torch.float32)
        sc = qs[h, lo:lo + 64].to(torch.float32)
        m = (a @ kch.T) * sc[:, None] * ksh[None, :]
        hi = m.amax(dim=1)
        rowmax += hi.tolist()
        gmax = max(gmax, float(hi.max()))
rm = torch.tensor(rowmax)
print("rows", rm.numel())
print("全局最大 %.3f" % gmax)
print("逐行最大: min %.3f  p1 %.3f  中位 %.3f  max %.3f"
      % (float(rm.min()), float(rm.quantile(0.01)), float(rm.median()), float(rm.max())))
print("A=%.0f 时最差一行的落差 %.3f" % (gmax, gmax - float(rm.min())))
