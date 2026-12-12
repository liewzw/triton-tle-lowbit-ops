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
torch.save(per_head, "/result/week3/rowmax-layer2.pt")
print("rowmax saved", len(per_head), per_head[0].numel())
