from pathlib import Path

import torch
import torch_npu  # noqa: F401

from quant_attention.attention import low_bit_paged_attention
from quant_attention.benchmark import packed_heads
from quant_attention.cache import quantize_token_heads, view_reserved_kv_page, write_paged_kv

FIXTURE = Path("/result/week2/rank0-layer2.pt")
DEV = "npu"
BATCH, HEADS, KV_HEADS = 1, 16, 2
QUERIES, KEYS, DIM = 8192, 32768, 128
PAGE, BITS, POOL = 128, 8, 768

data = torch.load(FIXTURE, map_location="cpu", weights_only=True)
q_fp = data["query"].permute(1, 0, 2).unsqueeze(0).to(DEV, torch.float16).contiguous()
k_fp = data["key"].permute(1, 0, 2).unsqueeze(0).to(DEV, torch.float16).contiguous()
v_fp = data["value"].permute(1, 0, 2).unsqueeze(0).to(DEV, torch.float16).contiguous()
table = data["table"].to(DEV, torch.int32)

pos = torch.arange(KEYS, device=DEV)
slots = (table[:, pos // PAGE].long() * PAGE + pos % PAGE).reshape(-1)
lengths = torch.full((BATCH,), KEYS, device=DEV, dtype=torch.int32)
offsets = torch.arange(BATCH + 1, device=DEV, dtype=torch.int32) * QUERIES
prepared_q = quantize_token_heads(packed_heads(q_fp), bits=BITS)
page_shape = (POOL, PAGE, KV_HEADS, DIM)
scale_h = (v_fp.abs().amax(dim=(0, 2, 3)) / 127.0).float().contiguous()

native = torch.zeros((2, *page_shape), device=DEV, dtype=torch.float16)
kc, vc = (view_reserved_kv_page(p, BITS) for p in native)
write_paged_kv(packed_heads(k_fp), packed_heads(v_fp), slots, kc, vc,
               value_head_scales=scale_h)
out = torch.empty((BATCH * QUERIES, HEADS, DIM), dtype=torch.float16, device=DEV)

low_bit_paged_attention(prepared_q, kc, vc, table, lengths, offsets,
                        max_query_len=QUERIES, max_seq_len=KEYS,
                        pv_int8=False, value_head_scales=scale_h, out=out,
                        block_queries=64, block_keys=128)
torch.npu.synchronize()
print("ok", tuple(out.shape))
