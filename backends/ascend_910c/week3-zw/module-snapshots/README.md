三个实验用到的 attention_ascend.py 快照

这个模块不在仓库的版本控制里,只存在于实验机 /data/.../repo/quant_attention/ 下,
三个变体当时靠 .orig / .patched / .unroll 三个备份文件区分,没有版本标记,
事后无法确定某份 json 是哪个版本跑出来的。这里按 md5 固定下来,后续实验的
json 里带 module_md5 字段回指这三份之一。

| 文件 | md5 | 说明 |
| --- | --- | --- |
| `attention_ascend.base.py` | 0ba5b94841f539902b46fff579e0c884 | 基线,与当时的 .orig 相同 |
| `attention_ascend.carry-page.py` | 22d6083ed6fb2d757ea764db3d288e60 | 页号跨迭代带下来,省一次 _physical_page |
| `attention_ascend.unroll2.py` | fe8f06f3803cae0e2194afbb942b773a | 页循环 tl.range(loop_unroll_factor=2) |

carry-page 相对 base 改了 token_prefill 页循环里的四处(201、202、216-217、232 行附近),
unroll2 相对 base 只改了第 202 行一行。
