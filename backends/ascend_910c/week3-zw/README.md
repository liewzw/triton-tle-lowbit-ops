# Cube 标量是否压在关键路径上（zw）

leader 的判断是标量大概率是 bottleneck，给的验法是：选一项明确的 Cube 标量工作，
固定分块、搬运量和同步顺序做 A/B，同时看 `aic_scalar_time` 的绝对值和同边界的
图回放时延。标量时间降了而回放时延持平，就说明省下的标量没转化成关键路径收益。

做了两个方向相反的扰动。被测对象是源码编出的 `token_prefill`，C 配置（逐头 V scale、
FP16 PV、rows=64），真实模型第 2 层 rank 0 的 8K 新 query / 32K 总 KV。生产主核是
封存的 .o，host 侧的 `packed_page_indices` 和 `normalize_tokens` 都被
`attention_epilogue.py:723` 断言钉死，改不了，所以 A/B 只能在源码版上做。

两个扰动都不动分块、搬运量和同步信号的发出顺序，相对 L2 在所有运行中逐位相同
（2.1059546270407736e-04）。

一、减少标量：页表读的冗余

Cube 循环里第 i 轮读 `table[i]` 给 K，同一轮又读 `table[i-1]` 给 V，而后者上一轮刚读过。
把页号在寄存器里带过去就能去掉重复的那次，见 `page-carry.patch`。每次 launch 少 32768 次
标量读 GM（256 step × 128 query tile）。

base 和 carry 各跑三轮，结果见 `scalar-base-{1,2,3}.json` 和 `scalar-carry-{1,2,3}.json`。

| | base 中位 | carry 中位 | 差 | base 极差 |
| --- | ---: | ---: | ---: | ---: |
| 图回放时延 | 27.7478 ms | 27.7445 ms | −0.0033 | 0.0533 |
| 主核 Duration | 6654.0 us | 6646.1 us | −7.9 | 10.1 |
| aic_scalar | 5181.1 us | 5190.1 us | +9.0 | 24.0 |

每一项的差都比 base 自身三次之间的波动小，`aic_scalar` 还反而高了一点。结论是没有
可测效果。

不是编译器提前消掉了。两版编译出的 `token_prefill.npubin` 不同，base 21664 字节、
carry 21672 字节，carry 还大 8 字节——省下一条读，换来循环携带寄存器和一个 select。
所以代码确实变了，只是这点标量工作在那 5181 us 里占比低到测不出来。

二、增加标量：循环按 2 展开

反过来压一把。Cube 循环里 `slot = step & 1` 之后有两处运行时分支，分别选同步信号
4/5 和 8/11。按 2 展开后 `slot` 成为编译期常量，分支本该消失，所以原本预期标量会降。
改法是 `tl.range(pages + 1, loop_unroll_factor=2)`，见 `loop-unroll.patch`。

实测方向相反。base 和 unroll 各跑六轮（编号 4 到 9）。

| | base 中位 | unroll 中位 | 差 | base 极差 |
| --- | ---: | ---: | ---: | ---: |
| aic_scalar | 5197.1 us | 6140.2 us | +943.0 | 22.8 |
| 主核 Duration | 6749.9 us | 6837.4 us | +87.5 | 317.8 |
| aic_mte2 | 1633.3 us | 1525.0 us | −108.2 | 32.4 |
| aic_mac | 1226.3 us | 1226.4 us | 0.0 | 0.0 |
| 图回放时延 | 28.3256 ms | 28.7156 ms | +0.39 | 2.53 |

展开把标量推高了 943 us，也就是 18%，而 base 自身极差只有 22.8 us，这个变化是实的。
展开复制了循环体，两份地址计算加上序幕尾声，指令体积也变大。顺带 `aic_mte2` 降了
108.2 us，搬运调度确实改善了，这一项也在噪声之外。

关键在后面一行。多压上去的 943 us 标量，主核耗时只涨了 87.5 us，而且这 87.5 还落在
±318 的噪声带里。如果标量完全暴露在关键路径上，Duration 应该跟着涨将近 943 us。

结论

完全暴露被排除。暴露比例的点估计是 87.5/943 ≈ 9%，受噪声限制只能给上界约 40%
（318/943）。`aic_scalar_ratio` 0.987 是"一直在忙"，不是"一直在挡路"。

这比首周那个占用率交叠下界强：那个只能说标量覆盖了 MAC 几乎全部的空转时间，是相关；
这里是主动加扰动看响应，是因果方向上的证据。

实验一那条也顺带说明了同一件事的另一面——减少标量同样没有收益。两个方向都指向
标量不是当前的墙。

口径与限制

- 测的是源码编出的 `token_prefill`，不是封存的生产 s8 二进制。生产那套的标量结构
  未必相同。
- 第二轮和第三轮跑的时候宿主机负载 22 到 23，Duration 的极差从第一轮的 10.1 us
  涨到 317.8 us。943 远大于 317，所以"排除完全暴露"站得住，但暴露比例的点估计
  不精确。
- 展开同时改变了标量和 mte2 两项，Duration 的净变化混了两个效应。要把这两者分开，
  得再找一个只动标量的扰动。
- 只覆盖 `model.layers.2`、rank 0 一层。

文件

| 文件 | 说明 |
| --- | --- |
| `scalar_base.py` | 基线，C 配置真实输入，计时加 PipeUtilization |
| `scalar_carry.py` | 实验一的运行脚本，只改输出路径 |
| `scalar_unroll.py` | 实验二的运行脚本，只改输出路径 |
| `page-carry.patch` | 实验一对 `quant_attention/attention_ascend.py` 的改动 |
| `loop-unroll.patch` | 实验二的改动，一行 |
| `scalar-base-{1..9}.json` | 基线九轮原始计数器 |
| `scalar-carry-{1,2,3}.json` | 实验一三轮 |
| `scalar-unroll-{4..9}.json` | 实验二六轮 |

三、增加向量工作：强制全页掩码

前两个实验都在 Cube 侧,方向相反但结论一致——标量不是墙。那墙在哪,得去 Vector 侧
同样扰动一次才知道。

`npu_paged_prefill` 有个 host 侧关键字参数 `skip_full_prefix`,默认 True,作用是全前缀
页跳过掩码计算。翻成 False 后 `_page_needs_mask` 恒返回 True,每一页都走
`_page_logits` 里的掩码分支,多出来的全是向量算术:两次 `tl.where` 加几个比较。
搬运、分块、同步一点不动,而且全可见页上掩码是恒等,数值不受影响。这个翻法不用改
kernel,从外面 monkeypatch 就行,见 `scalar_mask.py`。

这轮搬到了卡 5 die 10 独占跑,base 和 mask 各三轮,编号 10 到 12。

| | base 中位 | mask 中位 | 差 | base 极差 |
| --- | ---: | ---: | ---: | ---: |
| aiv_vec | 5755.0 us | 7303.4 us | +1548.4 | 0.0 |
| 主核 Duration | 6655.2 us | 7879.8 us | +1224.5 | 18.0 |
| aic_scalar | 5201.7 us | 5239.1 us | +37.4 | 10.7 |
| aic_mte2 | 1634.6 us | 1673.5 us | +38.9 | 3.9 |
| aic_fixpipe | 2413.8 us | 2438.6 us | +24.7 | 8.4 |
| aic_mac | 1226.3 us | 1226.3 us | 0.0 | 0.0 |
| 图回放时延 | 27.7444 ms | 32.6083 ms | +4.86 | 0.0526 |

相对 L2 仍是 2.1059546270407736e-04,逐位不变,掩码恒等的前提站得住。

往 Vector 上加 1548 us,主核耗时跟着涨 1224 us,转化率 79%。Cube 那三项只动了几十 us,
都在噪声量级附近。

修订后的结论

同一套方法、同一个被测对象、同样的扰动响应读法,三个实验放在一起:

| 扰动 | 目标流水 | 该流水的变化 | 主核 Duration 变化 | 转化率 |
| --- | --- | ---: | ---: | ---: |
| 页表读去冗余 | Cube 标量 | +9.0 us（噪声内） | −7.9 us | 测不出 |
| 循环按 2 展开 | Cube 标量 | +943.0 us | +87.5 us | 9% |
| 强制全页掩码 | Vector | +1548.4 us | +1224.5 us | 79% |

墙在 Vector,不在 Cube 标量。首周量到的 `aiv_vec` 占 87.3% 从"占比最大"变成了"确实是
瓶颈";`aic_scalar_ratio` 0.987 则确认是"一直在忙"而不是"一直在挡路"。

下一步该压的是在线 Softmax 和 P 重量化本身,首周差分出来的 P 重量化那 3690.5 us
是第一个候选。

补充口径

- 实验二那六轮是和别人的一个 flagos_compressor quantize 任务共用卡 4 die 8 时测的,
  所以 Duration 极差 317.8 us。实验一(11:03–11:30)和实验三(卡 5 die 10 独占)都没有
  共租,极差分别是 10.1 us 和 18.0 us。实验二的 base 和 mask 是交替跑的,共租条件对
  两边一样,结论不受影响,但精度受限。
- 实验三之后旧容器已停,die 8 完整让回给那个任务;新容器 flagos-910c-zw-week3 在
  卡 5 die 10。

新增文件

| 文件 | 说明 |
| --- | --- |
| `scalar_mask.py` | 实验三的运行脚本,monkeypatch 翻 `skip_full_prefix=False` |
| `scalar-base-{10,11,12}.json` | 实验三的基线三轮,卡 5 独占 |
| `scalar-mask-{10,11,12}.json` | 实验三三轮 |

核内指令流水:这个环境里做不到

本来想拿 token_prefill_mix_aic 的指令级时间线,把 Vector 那 5755us 拆成 exp 和
P 重量化两份。结论是 msopprof 的 TimelineDetail 在 910C 上拿不到,原因在环境不在
用法。

现象是采集成功、解析失败。日志里 "Profiling running finished. All task success"
紧跟着 "Failed to get any available dump file to parse"。DeviceProf1~10.bin 十个
文件都落盘了,非零字节 24477 到 35605,PMU 数据是真的;BasicInfo 也完整,Duration
5954.7us、Block Dim 256、Mix Block Dim 512。唯一缺的就是指令流水那个 dump。

排掉的三条。容器建的时候就是 ASCEND_VISIBLE_DEVICES=10 配
ASCEND_RT_VISIBLE_DEVICES=0,目标 die 在容器里本来就是 device 0,msopprof 自己也打
Device Id: 0,所以不是仿真器那个 0 卡前提没满足。加 --dump=on --warm-up=0 没变化。
换成只跑一次 attention、不 import torch_npu.profiler、不跑 vendor baseline 的最小
入口,再加 --kill=on 抓完就杀,报错一字不差。

根因是 libcamodel.so 没随包发。TimelineDetail 的指令流水由 CA 模型产出,CANN 9.0.0
这个镜像里 libcamodel.so 只存在 Ascend610、dav_2002、dav_2102 三处。simulator 目录
下 Ascend910_9391、Ascend910_9382、dav_3510 都有目录,但只带 libnpu_drv_camodel.so
和 libruntime_camodel.so。--core-id 的 help 也写明只在仿真产品上生效,是一致的。

后续如果 CANN 升级,复查一句 find /usr/local/Ascend -name libcamodel.so 就能知道
这条路通没通,不用重跑整套。

下一步:用消融代替指令流水

扰动法的精度够当仪器用(独占时 Duration 极差 18us),所以不等指令流水,直接把它
从"注入测余量"改成"消融测成本"。两个变体:一个去掉在线 Softmax 的 rescale,
每块按独立 max 算、不做跨块校正;一个把 P 的重量化换成固定 scale,省掉逐块
求 max 和算 scale。各跑三次取中位,Duration 掉多少就是这一段的真实成本。

两个变体数值上都是错的,仅用于计时,L2 不校验。

两段加起来跟 Vector 那 1548us 对不上的话,差额就是第三段,大概在 PV 的 FP16
转换上,这个结论本身也有用。

独占条件下对两个 Cube 变体的复测

实验二那轮是共租,Duration 极差 317.8us,而展开带来的 Duration 变化只有 87.5us,整个落在
噪声带里,所以当时只能排除"完全暴露",点估计 9% 不可用。后来在卡 5 die 10 独占重测了同
一个展开变体,极差降到 18us,这次结果能分辨:

| 变体 | aic_scalar_time | Duration | aiv_vec_time |
| --- | --- | --- | --- |
| base | 5201.7 | 6655.2 | 5755.0 |
| 页循环展开 2 倍 | 6129.87 (+928.2) | 6856.9 (+201.7) | 5754.95 |
| 页号跨迭代带下来 | 5191.0 (−10.7) | 6653.9 (−1.3) | 5755.18 |

201.7 远在 18us 噪声之外,所以暴露比例第一次有了可用的点估计:201.7 / 928.2 = 21.7%。
和 Vector 侧那 79% 差约 3.6 倍,方向和实验二的结论一致,只是倍数从"近九倍"收到三点六倍。
前面表里 9% 那行保留,但它是共租条件下的数,不该再当结论引用。

这两个变体本来都是优化尝试,结果都是负的。展开 2 倍净亏 201.7us,loop_unroll_factor=2
在这个 kernel 上不能用。页号跨迭代带下来只省 10.7us,Duration 没动。

两条连起来有个副产品:patched 说明整个 kernel 里那一次 _physical_page 查表加索引运算总共
只值 10.7us。展开复制了一份循环体,如果那 928us 来自重复查表,按这个标尺该落在 10us 档,
不可能差两个数量级。所以更可能是展开后活跃变量翻倍带来的寄存器压力或者溢出。这条是推测,
要证实得看编译出来的 scalar 指令数。

aiv_vec_time 在三份里是 5755.0 / 5754.95 / 5755.18,Cube 侧的改动完全没有渗到 Vector,
作为对照是干净的。

running_max 消融:第一个有效的优化,以及转化率的方向不对称

running_max=True 让 _consume 省掉两次 exp_weight 和两次 [rows,128] 宽的缩放乘加,
换成两次 tl.fma,代价是 _probability 里多一次 tl.maximum 和一次 [rows] 宽的 tl.exp2。
卡 5 die 10 独占,base 与 runmax 交替各跑三轮:

| 量 | base | runmax | 差 | base 极差 |
| --- | --- | --- | --- | --- |
| 端到端时延 (ms) | 27.7349 | 27.0863 | −0.6486 | 0.0418 |
| Duration(us) | 6657.1 | 6519.1 | −138.0 | 0.4 |
| aiv_vec_time(us) | 5755.0 | 5408.5 | −346.4 | 0.0 |
| aic_scalar_time(us) | 5200.7 | 5249.7 | +49.0 | 19.1 |
| aic_mte2_time(us) | 1635.4 | 1674.7 | +39.3 | 5.1 |
| aic_fixpipe_time(us) | 2410.2 | 2444.8 | +34.6 | 17.5 |
| aiv_scalar_time(us) | 2510.6 | 2594.7 | +84.1 | 6.9 |
| aiv_mte2_time(us) | 1361.2 | 1415.2 | +54.0 | 10.8 |

端到端降 2.34%,这是目前唯一一个真省下时间的改动。L2 从 0.000210595463 变成
0.000211158156,只在第六位之后分叉,是重基化顺序不同带来的,两边都远低于 1%,
所以这不是只能用来计时的变体,是可以留下的优化。

比省下的时间更重要的是转化率。省活儿方向 138.0 / 346.4 = 39.8%,而加活儿方向
那次是 79%,差了一倍。Vector 让出来的时间有一多半被别的流水填回去了,上面那六个
涨上去的计数器就是去处。所以前面"Vector 上省下的时间按 0.8 折算端到端收益"
这句要改成按 0.4 折算,注入法测出来的暴露比例只是上界,不能直接当收益系数。

剩下的 5408.5us Vector 时间仍然是墙,这次只削掉 6%。继续拆它的消融还得做。

一个教训:第一次跑 running_max 时注入完全没生效,aiv_vec_time 和 L2 都和 base
一字不差。原因是用了 partial(npu_paged_prefill, running_max=True),而
_launch_attention 在第 417 行显式传 running_max=running_max,调用时的关键字
盖掉了 partial 里的,不报错也不生效。low_bit_paged_attention 本身就有
running_max 参数,直接在调用点传才对。凡是靠 partial 注入带默认值的关键字,
都要先确认调用链上没人显式转发同名参数。skip_full_prefix 和 probability_rows
没有被显式转发,所以之前那两组实验是真生效的。

Vector 地板:短路 _probability 测出来的下限

在 _probability 开头插一个提前 return,只保留握手和一次常数 P 的 store,Vector
那边几乎不干活。Triton 追踪 Python,提前 return 之后下面整段不会被追踪,等于真删掉。
卡 5 die 10 独占,base 与 vfloor 交替各跑三轮:

| 量 | base | vfloor | 差 | base 极差 |
| --- | --- | --- | --- | --- |
| 端到端时延 (ms) | 27.7070 | 16.2569 | −11.4501 | 0.0345 |
| Duration(us) | 6653.6 | 3778.7 | −2874.9 | 12.9 |
| aiv_vec_time(us) | 5755.0 | 2179.3 | −3575.6 | 0.0 |
| aiv_scalar_time(us) | 2512.1 | 1358.3 | −1153.8 | 10.3 |
| aiv_mte2_time(us) | 1367.4 | 923.2 | −444.1 | 31.0 |
| aiv_mte3_time(us) | 507.0 | 720.8 | +213.8 | 9.5 |
| aic_scalar_time(us) | 5192.7 | 3725.1 | −1467.6 | 34.5 |
| aic_mac_time(us) | 1226.3 | 1226.4 | +0.1 | 0.0 |
| aic_fixpipe_time(us) | 2410.4 | 2639.8 | +229.4 | 27.2 |

地板是 3779us,比当前的 6654 低 2875us,占 kernel 时间的 43%,端到端 27.7ms 里
有 11.45ms。所以 Vector 不只是墙,余量还很大,running_max 只吃掉了其中 138us。

口径:地板里仍含握手和那次常数宽 store(aiv_mte3 涨 214us),纯 Cube 会再低一点;
aiv_mte2 降 444us 是因为短路后 Vector 不再读 qk,但 Cube 照样算 QK 照样存,所以
地板包含 QK 的计算,这是对的;aic_fixpipe 涨 229.4us 是 Vector 变快后 Cube 跑得
更密、占用率上升。vfloor 三轮 16.2569 / 16.1999 / 16.2940ms,极差 0.0941ms。

转化率:0.8,前面那个 0.4 作废

三次扰动放在一起:

| 扰动 | aiv_vec 变化 | Duration 变化 | 转化率 |
| --- | --- | --- | --- |
| 强制全页掩码(加) | +1548.4 | +1224.5 | 79.1% |
| _probability 短路(减) | −3575.6 | −2874.9 | 80.4% |
| running_max(减) | −346.4 | −138.0 | 39.8% |

两次大幅度的干净扰动,一加一减,都落在 80%。不存在加活儿和省活儿方向不对称这回事,
折算系数用 0.8。前面那节写的"要改成按 0.4 折算"是从单个样本过拟合出来的,作废。

running_max 那次只有 39.8%,是因为它不是纯减法。它同时在 _probability 里加了一次
tl.maximum 和一次 [rows] 宽的 tl.exp2,还改了 _consume,净减 346us 是几个更大的
增减相抵之后的残差,这些增减在依赖链上的位置不同,所以对关键路径的净影响小于对
总忙时的净影响。结论本身不变:running_max 省 2.34% 端到端,值得留。

aic_scalar_time 不是忙,是等

aic_scalar_time 从 5192.7 掉到 3725.1,降了 1467.6us,可是 Cube 的指令流一个字没改,
两个 tl.dot 照做,aic_mac_time 1226.3 在所有变体里位位相同。Cube 的活儿没变而它的
标量时间掉了 1467.6us,只能说明这个计数器里混着 sync_block_wait 的等待时间。所以
基线那 5192.7us 不是"Cube 标量很忙",是它在等 Vector,前面写的"占 Duration 的
78%,它是忙的"那句是错的。

连带地,unroll 那次 +928us 落在 aic_scalar 上的归因也不可靠了。展开确实加了真实的
地址运算,Duration 涨 201.7us 是证据,但那 928us 里有多少是真工作、多少是等待的
重新分布,现在分不出来。unroll 那条只保留"净亏 201.7us,loop_unroll_factor=2
不能用"这个结论,928 那个数不再用于归因。

这条也解释了为什么 token_prefill 里 Cube 和 Vector 是锁死的。那是一条带显式握手的
两级流水:Cube 算 QK、存 qk_base、sync_block_set 通知 Vector;Vector 等到信号才算
_probability,算完回信号,Cube 才能做 PV。两边谁也跑不出一个 slot,所以计数器里的
"忙"和"等"混在一起,单看 ratio 会把等待读成忙。

一个失败的探针

想测 tl.exp2 的成本,把它换成 tl.maximum(logits - anchor[:, None], -30.0),结果
反了:aiv_vec_time 涨 375.5us、aiv_scalar_time 涨 533.9us、Duration 涨 1050.1us、
端到端慢 4.26ms。替代品比被替掉的更贵,所以这次测量对 exp2 的成本什么都没说。
aiv_scalar 涨得比 aiv_vec 还多,像是这个后端把对标量常数取 max 降级成了先把常数
铺满 [64,128] 再逐元素比。

教训:别用"换一个更便宜的算子"去测成本。对这个后端每个算子的真实代价没有可靠
先验,猜一次错一次,只做整段删除。

下一步:三段递进短路

那 2875us 要拆开,按删除而不是替换来做。三个变体依次放开 _probability:只保留
qk load 加 store;再加上 product_scale 和掩码;再加上 max、exp2、sum。相邻两个的
Duration 差分就是中间那段的成本,每一段都是删掉而不是替换。

前面"下一步:用消融代替指令流水"那节的两个变体作废。其中一个要"把 P 的重量化换成
固定 scale",但 pv_int8=False 下 _probability 走的是
tl.store(output + offsets, weights.to(tl.float16)),直接存 FP16,没有重量化这一步,
没有对象可换。

新增文件

| 文件 | 说明 |
| --- | --- |
| `scalar_noexp.py` | 失败探针的运行脚本,exp2 换 maximum |
| `scalar_vfloor.py` | 地板实验的运行脚本,_probability 短路 |
| `scalar-base-3{0,1,2}.json` | noexp 那轮的基线 |
| `scalar-noexp-3{0,1,2}.json` | noexp 三轮 |
| `scalar-base-4{0,1,2}.json` | vfloor 那轮的基线 |
| `scalar-vfloor-4{0,1,2}.json` | vfloor 三轮 |

两个变体对应的模块 md5:noexp 是 74796f8ed56bd401f15b460f3c793eee,vfloor 是
7be885287f775670b473ab2eefdc6434,base 仍是 0ba5b94841f539902b46fff579e0c884。
每份 json 里的 module_md5 字段指向其中之一,这是这类数值上错的变体唯一的生效证明。

五段递进短路:exp2 不是大头,两个归约才是

把 _probability 按前缀切成四级,每级只保留前面的部分、砍掉后面整段,store 一律是
同样大小的 [64,128] FP16,所以 mte3 不变,相邻差分就是中间那段的净成本。s1 只有
qk load 加 store;s2 加上 _page_logits 全套,也就是 product_scale 和掩码;s3 加上
tl.max 和 anchor;s4 加上 exp2;base 再加上 tl.sum 和真 scale。卡 5 die 10 独占,
base 与四个变体交替各跑三轮:

| 段 | 内容 | ΔDuration | Δaiv_vec | Δ端到端(ms) |
| --- | --- | --- | --- | --- |
| vfloor→s1 | qk load | +614.5 | +271.3 | +2.583 |
| s1→s2 | product_scale + 掩码 | +289.2 | +620.3 | +1.172 |
| s2→s3 | tl.max + anchor | +988.3 | +1316.3 | +3.778 |
| s3→s4 | exp2 | +187.0 | +588.5 | +0.764 |
| s4→base | tl.sum + 真 scale | +800.9 | +779.3 | +3.179 |

五段的 ΔDuration 加起来 2879.9,跟 vfloor 到 base 的 6658.6 − 3778.7 一位不差,
所以这条阶梯是可加的,中间没有哪一段被编译器整块重排掉。三轮之间也很稳:aiv_vec
的中位数跟第一轮逐位相同,Duration 极差最大的一级是 s3 的 0.0776ms。

exp2 只值 187us。两个 axis=1 的归约,tl.max 988 加 tl.sum 801,一共 1789us,占这
2880 的 62%。这跟之前的猜测正好相反。回头看 noexp 为什么会测反也清楚了:被换掉的
exp2 本来就只有 187us,是这条路径上倒数第二便宜的一段,而换上去的 tl.maximum 更贵,
所以净涨 1050us——拿一个一百多微秒的算子当大头去替,方向一开始就错了。

aiv_scalar 在这条阶梯上不单调:s2→s3 掉了 898us,s4→base 又掉 142us,可这两步都是
在加活儿,Duration 都在涨。这是"aic_scalar 含等待"那条结论的 Vector 侧版本,
aiv_scalar 同样混着等待时间,不能单独拿它归因,只认 Duration 和 aiv_vec。

下一步:把分母搬到 Cube

tl.sum 那 801us 是纯 Vector 负担,而 aic_mac_time 在六个阶段里都是 1226.3,一位没
变过,Cube 的矩阵单元一直空着在等 Vector。分母就是 P 与全 1 向量的内积,Cube 本来
就要做 PV,再多一次 tl.dot 或者给 V 拼一列 1 就能顺带出来。数值语义不变,L2 应该
几乎不动,这是第一个值得做成真改动的方向。

tl.max 那 988us 更大,但要改语义。int8 的 QK 乘积配上已知的 qs/ks 范围,logits 有
静态上界,用固定 anchor 就不必逐行求最大值,也不必重基化。代价是 exp2 的动态范围
变窄,精度得先量;当前 L2 是 0.00021,离 1% 还远,有余量。这个排在分母之后。

新增文件

| 文件 | 说明 |
| --- | --- |
| `module-snapshots/attention_ascend.s{1,2,3,4}.py` | 四级短路的模块快照 |
| `scalar_s{1,2,3,4}.py` | 四级的运行脚本,与 base 只差 OUT、PROFILE_DIR、variant |
| `scalar-s{1,2,3,4}-5{0,1,2}.json` | 四级各三轮 |
| `scalar-base-5{0,1,2}.json` | 同批次的基线三轮 |
| `stages.sh` | 交替驱动,每轮前换模块、跑完改名,结束还原 base |
| `cmp_stages.py` | 阶梯比对,按相邻差分打印 |

四级的模块 md5:s1 是 7070a85c1fb53c9c77f1c0d956d1069d,s2 是
a0f18b447b5f2130719a4e5e7ce892aa,s3 是 058980e8671986837c8afac65ba81357,s4 是
cf49018cbd762dab64bf6cd2fd722032。每份 json 的 module_md5 和 variant 两个字段都对
得上,跑完 base 本体仍是 0ba5b94841f539902b46fff579e0c884。

固定 anchor:端到端省 16%,L2 只涨 9%

把逐行最大值换成一个常数 A,`maximum` 和 `anchor` 都是 A,两行改动:

    maximum = tl.full((r.shape[0],), A, tl.float32)
    weights = tl.exp2(logits - A)

softmax 对平移不变,所以这在数学上不是近似,和 base 算的是同一个 softmax。
误差只来自一处:P 存出去是 fp16,平移量变了之后每行 P 落在 fp16 里的位置也变了。
`_consume` 不用动,非 RUNNING_MAX 那条路上 `history_max` 和 `m` 都是 A,
`past_weight` 和 `page_weight` 自动变成 1,在线累加的算术照样对。

卡 5 die 10 独占,base 与三个 A 交替各三轮:

| 变体 | 端到端(ms) | Δms | Duration | ΔDuration | L2 |
| --- | --- | --- | --- | --- | --- |
| base | 27.7233 | — | 6649.3 | — | 2.106e-4 |
| A=16 | 23.3215 | −4.402 | 5534.5 | −1114.9 | 2.299e-4 |
| A=17 | 23.3691 | −4.354 | 5557.8 | −1091.6 | 2.301e-4 |
| A=18 | 23.3177 | −4.406 | 5541.8 | −1107.6 | 2.314e-4 |

端到端 −15.9%,L2 从 2.106e-4 涨到 2.30e-4,涨幅 9%,离 1% 的红线还差两个数量级。
`aiv_vec` 三个 A 分别是 4907.9 / 4906.7 / 4906.5,`aic_mac` 四个变体全是 1226.4,
省下来的就是 `tl.max` 本身。

三个 A 的 L2 几乎一样,2.299 / 2.301 / 2.314,这比"算出来区间非空"要强:说明窗口
不是贴着边擦过去的,误差由 P 落 fp16 这件事本身决定,不是某几行被压到下溢。A 在
[16, 18] 里怎么取都行,不用调。

0.8 那个折算系数对这类扰动不成立

Duration 降了 1100,`aiv_vec` 只降了 848,转化率 1.30。`aiv_scalar` 另外降了 190,
848 加 190 才凑够 1038,和 1100 对得上。`tl.max` 是跨 lane 的归约,卡在 qk load
和后面每一步之间,删掉它缩短的是依赖链本身,不只是减少忙时,所以净收益大于忙时
的减少量。前面那节的 0.8 只适用于已经量过的两次大幅扰动(加掩码、整段短路),
不能外推到"删掉一个归约",这里补一条限定。

窗口是 fp16 的 P 瓦片定的,只有 2.75 宽

A 不能随便取。P 存成 fp16,规格化区间 2^-14 到 2^15,所以 `logits - A` 必须落在
大约 [-24, +15] 里,超上界成 inf、超下界整行归零。按 fixture 实测(全部 65536 行,
按因果可见范围截断,qs 乘上 QK_SCALE = log2(e)/sqrt(128)),逐行最大值从 4.753
到 31.001,落差 26.2,于是 A 的可行区间是 [16.00, 18.75],只有 2.75 宽。

A=0 的那次(s5)就是因此炸成 nan:Duration 确实降了 1172.8,但 logits 最大 31,
exp2(31) 是 2e9,fp16 存不下。这也顺手说明了 `tl.max` 的第二个作用——它不只是防
exp2 溢出,它是 P 能以 fp16 存下来的前提,重归一化之后 P 落在 (0, 1]。

所以这个常数只能当过渡

2.75 的窗口是这个 fixture、这一层的数,换层换数据就可能出界,而且出界的方式是静默
的:L2 一跳或者直接 nan。要上生产得把常数换成逐行的上界,从 `qs` 和 `ks` 的范围推
一个不需要读 logits 的 per-row anchor,代价是比真最大值松,窗口要留够。这条还没做。

下一个瓶颈在往 Cube 挪

`aic_scalar` 从 5202.6 涨到 5272.6,`aic_fixpipe` 从 2413.6 涨到 2523.1,一共涨了
180us。Vector 让出来的时间有一部分被 Cube 吃回去了,这和 s5 那次一致(当时
`aic_scalar` 一动不动,`aic_fixpipe` 涨 177)。Vector 从 5755 降到 4907 之后,
Cube 不再是纯等待,剩下的 `tl.sum` 那 801us 搬到 Cube 的收益会比现在算出来的低,
搬之前先量一次 Cube 侧的余量。

新增文件

| 文件 | 说明 |
| --- | --- |
| `module-snapshots/attention_ascend.s5.py` | anchor 取 0,nan,负结果 |
| `module-snapshots/attention_ascend.s6_1{6,7,8}.py` | 固定 anchor 的三个常数 |
| `scalar_s6_1{6,7,8}.py` | 三个 A 的运行脚本 |
| `scalar-s6_1{6,7,8}-7{0,1,2}.json` | 三个 A 各三轮 |
| `scalar-base-7{0,1,2}.json` | 同批次基线三轮 |
| `probe_logits2.py` | 逐行最大值和 A 可行区间的离线探针 |
| `stages6.sh` / `cmp_s6.py` | 驱动与比对 |

模块 md5:s5 是 ef2ce1ccad18339851faa2f71ef692b5,A=16 是
fb99d4084f0963b18e3d1cbc7d1b1721,A=17 是 ccd88cb1818ec402a962eba13d677c53,
A=18 是 28e772e7c819b5b86022a92706b9c9bf,base 仍是 0ba5b94841f539902b46fff579e0c884。

第一页的 max 当 anchor:数值够用,实现方式吃掉了收益

固定常数要逐层标定,换成逐行的更稳。离线量过两个候选,余量都很大(预算 15):全列
最大值比第一页最大值最多高 7.96,比每 8 列取样的最大值最多高 5.29,中位数都是 0,
说明大多数行的最大值本来就落在第一页里。从 qs 推 anchor 这条反而不行,rowmax/qs 跨
9.71 倍而 qs 只跨 4.7 倍,离散主要来自 K 侧,a_i = qs_i * R 的可行区间是空的。

s7 按第一页复用实现:`_probability` 加 STICKY 常量参数,第 0 页算 tl.max,之后的页
直接用上一页传下来的 anchor,分支写在 token_prefill 的 vector 段里。编得过,数值也
对,L2 是 2.308e-4,跟固定常数的 2.301e-4 持平,都只比 base 高 9%。但 Duration 从
6649.3 涨到 6848.4,端到端 27.72 变 28.50ms,`aiv_vec` 倒是降了 631us。

归约确实省掉了,差额全在那个 `if step == 0` 上:它让 _probability 在循环里实例化两
份,每轮多一次标量分支。这个后端上循环内的标量控制流比一次 128 宽的归约还贵,跟
loop_unroll_factor=2 那次(净亏 201.7us)是同一个毛病。

要拿到这 631us 得把第 0 页从循环里剥出来,两段循环体各自无分支,代价是 vector 段
要重排、两处 sync_block_set/wait 的配对跟着拆。这是下一步,比今天做的任何改动都重。

anchor 改成运行期标量:端到端 −17.2%,比写死常数还快

固定 anchor 的问题不是常数不准,是常数写死在 kernel 里,窗口只有 2.75 宽、换层出界
还是静默的。把它改成 token_prefill 的一个 float32 入参就没这个问题:每层各自标定,
标定本身在宿主机上只要对少量行采样。kernel 侧零控制流:

    if anchor_value is None:
        maximum = tl.max(logits, axis=1)
    else:
        maximum = anchor_value + tl.zeros((r.shape[0],), tl.float32)

`anchor_value is None` 是追踪期的 Python 判断,所以两条路各自编一份,循环里没有分支。
实验里 A 从环境变量 ZW_ANCHOR 读,三个 A 共用同一个模块(md5 74fcf8f4),一次编译
扫三个值。

| 变体 | 端到端(ms) | Duration | aiv_vec | L2 |
| --- | --- | --- | --- | --- |
| base | 27.72 | 6655.8 | 5755.0 | 2.106e-4 |
| s6 A=17(constexpr 常数) | 23.37 | 5557.8 | 4906.7 | 2.301e-4 |
| s9 A=17(运行期标量) | 22.95 | 5450.0 | 4720.0 | 2.301e-4 |

三个 A 的 L2 和 s6 逐位相同(2.2991 / 2.3011 / 2.3142e-4),数值路径完全一致;但
aiv_vec 比 s6 低 187us,Duration 低 108us。`anchor_value + tl.zeros(...)` 的广播比
`tl.full(常数)` 便宜,后者大概被实打实铺成了一个 [rows] 瓦片。传参不但没有代价,
反而更快,这条值得记住:这个后端上"编译期常数更快"的直觉不成立。

剥第 0 页出循环:受阻,记三条测量两条排除

s7 把 tl.max 只在第 0 页算、后续页复用,分支写在循环里,数值对(L2 2.308e-4)但
Duration 从 6649 涨到 6848,aiv_vec 倒是降了 631us——归约省下来了,循环内的标量分支
全吃回去还倒亏。所以把第 0 页整段剥到循环外,循环从 step=1 起,两段各自无分支。

剥完之后性能确实到位了:Duration 5662.7,aiv_vec 5018.6。但 L2 = 8.73,错了。拆了
两步定位:

| 变体 | 结构 | anchor | Duration | L2 |
| --- | --- | --- | --- | --- |
| s7 | 页 0 在循环内 | 复用 | 6848.4 | 2.308e-4 |
| s8 | 页 0 剥出循环 | 复用 | 5737.4 | 8.731 |
| s8a | 页 0 剥出循环 | 每页各自算 | 6433.8 | 5.217 |
| s8b | 同 s8,range 不带起点 | 复用 | 5662.7 | 8.731 |

s8a 把 anchor 共享这个变量去掉之后 L2 还是错的,所以错在剥循环的结构,不在 anchor
复用。s8b 和 s8 的 L2 逐位相同,所以 `range(1, pages + 2)` 这种带起点的写法没问题。

排除掉的还有两条:`_page_needs_mask` 在 step 传 Python 字面量 0 时判断正确(`step * 128
+ 127 > base + q0` 恒假,页 0 本来就不需要掩码);`_probability` 的位置参数顺序逐个
核过无误。stash 与 consume 的奇偶关系也核过:原版 step s 消费页 s−2,`(s−2) & 1 == s & 1`,
读的正是 s−2 那轮写进的槽,消费在底部 stash 之前;剥完之后页 0 由循环外写入 max_even,
s=2 消费它,覆盖范围仍是页 0..pages−1。事件 9/10 的配对和 pv_base 的四槽轮转都没动。

剩下最可能的是 `if pages > 0:` 这个运行期分支里赋的值没有正确 join 出分支,但那只会
丢掉页 0 一页的贡献,L2 不该到 5。也就是说还有没看见的东西。这条留着,s9 已经把同等
量级的收益用更简单的方式拿到了,再查性价比不高。另外 s8 系列没处理 SPLIT_VECTOR_ROWS
那条路,不能拿去跑 split 模式。

还没做的:host 侧按层标定

A 现在从环境变量读,只是实验接法。要上生产是把 probe_logits2.py 的逻辑挪到建图时跑
一次:对若干行采样算出逐行最大值的上下界,A 取 [max − 15, min + 14] 的中点,作为
npu_paged_prefill 的入参传进去。采样多少行、多久标定一次,还没量。

新增文件

| 文件 | 说明 |
| --- | --- |
| `module-snapshots/attention_ascend.s8.py` | 剥第 0 页,anchor 复用 |
| `module-snapshots/attention_ascend.s8a.py` | 剥第 0 页,anchor 各页各算 |
| `module-snapshots/attention_ascend.s8b.py` | 同 s8,range 不带起点 |
| `module-snapshots/attention_ascend.s9.py` | anchor 作为运行期入参 |
| `scalar_s8{,a,b}.py` / `scalar_s9_1{6,7,8}.py` | 对应运行脚本 |
| `scalar-s9_17-8{0,1,2}.json` / `scalar-base-8{0,1,2}.json` | s9 与基线各三轮 |
| `probe_anchor2.py` / `probe_anchor3.py` | anchor 候选的离线探针 |
| `stages9.sh` | s9 的交替驱动,base 不设 ZW_ANCHOR |

模块 md5:s8 是 1e509529eb08a968f8611b334a9a980e,s8a 是 ffdca85d,s8b 是 e33238db,
s9 是 74fcf8f4f786562f28aca0d5a9971436,base 仍是 0ba5b94841f539902b46fff579e0c884。

采样标定全局 A 行不通,但 per-head 窗口宽四倍

上一节把 A 变成运行期入参之后,剩下的问题是 A 从哪来。原打算建图时采样若干行、
按 [max − 15, min + 14] 取中点,probe_sample.py 量下来这条路是死的。

全量 65536 行,逐行最大值 4.753 .. 31.001,全局 A 可行区间 [16.00, 18.75],宽 2.75。
随机采样估这个区间:

| 采样行数 | max 被低估 | min 被高估 | 20 次里安全几次 |
| --- | --- | --- | --- |
| 64 | 6.907 | 5.070 | 0/20 |
| 256 | 6.188 | 4.051 | 0/20 |
| 1024 | 4.413 | 3.111 | 0/20 |
| 4096 | 3.002 | 2.954 | 0/20 |
| 16384 | 1.851 | 2.296 | 1/20 |

采样只会漏掉极值,不会凭空造出极值,所以估出来的区间总比真区间宽,宽出来那一截
里的 A 会让 exp2 溢出 fp16 而且不报错。取到全量四分之一(16384 行)时两头的偏差
加起来还有 4.15,比整个窗口 2.75 还宽。等间隔跨步采样(每隔 1024/256/64/16)四档
全不安全。极值行太稀疏,这条路可以划掉了。

但按 head 分开看,情况完全不同:

| head | min | max | A 区间 | 宽 |
| --- | --- | --- | --- | --- |
| 0 | 14.835 | 28.303 | [13.30, 28.84] | 15.53 |
| 1 | 12.241 | 27.001 | [12.00, 26.24] | 14.24 |
| 2 | 14.741 | 29.887 | [14.89, 28.74] | 13.85 |
| 3 | 9.455 | 21.287 | [6.29, 23.46] | 17.17 |
| 4 | 11.294 | 27.424 | [12.42, 25.29] | 12.87 |
| 5 | 5.121 | 19.293 | [4.29, 19.12] | 14.83 |
| 6 | 12.994 | 31.001 | [16.00, 26.99] | 10.99 |
| 7 | 8.424 | 23.692 | [8.69, 22.42] | 13.73 |
| 8 | 15.776 | 24.204 | [9.20, 29.78] | 20.57 |
| 9 | 14.961 | 25.500 | [10.50, 28.96] | 18.46 |
| 10 | 6.571 | 13.056 | [-1.94, 20.57] | 22.52 |
| 11 | 12.658 | 29.742 | [14.74, 26.66] | 11.92 |
| 12 | 4.753 | 18.627 | [3.63, 18.75] | 15.13 |
| 13 | 5.938 | 21.332 | [6.33, 19.94] | 13.61 |
| 14 | 7.255 | 16.533 | [1.53, 21.25] | 19.72 |
| 15 | 10.214 | 17.678 | [2.68, 24.21] | 21.54 |

全局那个 2.75 是被两个不同的 head 夹出来的:head 6 的 max 31.0 顶住下界,head 12 的
min 4.75 压住上界。单看每个 head,窗口是 11 到 22.5 宽,最窄的 head 6 也有 10.99,
比全局宽四倍。head 间 max 的极差 17.9,这种离散本来就不该让一个 A 去吃。

窗口一宽,采样就重新可行了:N=1024 时偏差约 7.5,小于最窄的 10.99。


anchor 换成 per-head 之后:向量操作数每页要付 215us

per-head A 怎么接:一个 program 管一对 head(kernel 里 groups = HEADS // 2,
group % groups 是 head 对序号),两个 head 按行奇偶交错,所以 head 号就是
(group % groups) * 2 + rows % 2。循环外取两个值、按奇偶选:

    _a_pair = anchor_table + (group % groups) * 2
    anchor_row = tl.where(rows % 2 == 0, tl.load(_a_pair), tl.load(_a_pair + 1))

这两个 load 和 where 都在循环外只算一次,本以为可以忽略,实测 aiv_vec 涨了 215us。
钱不花在这儿,花在循环里面:s9 的 anchor 是标量 kernel 参数,logits - anchor[:, None]
是向量-标量运算;改成 per-head 之后 anchor 是真向量,同一句变成向量-向量广播,
每页 64x128 个元素都要多走一遍。

为了把这个归因坐实,又做了 s11:A 仍按 head 对取两个 head 窗口的交集,这样一个
program 内部 A 还是标量,只是值从表里 load 而不是从 kernel 参数来。结果 aiv_vec
4683.2,不但没涨,还比 s9 的 4718.2 低了一点。所以结论是干净的:

anchor 按什么粒度变都行,只要它在一个 program 内部仍是标量就不要钱;一旦按行变,
每页付 215us。从内存 load 的标量和 kernel 参数的标量在这个后端上待遇一样。

head 对取交集之后最窄的一对是 (10,11) 的 5.83,仍是全局 2.75 的两倍多:

| head 对 | 交集区间 | 宽 | 取的 A |
| --- | --- | --- | --- |
| 0,1 | [13.30, 26.24] | 12.94 | 19.77 |
| 2,3 | [14.89, 23.46] | 8.57 | 19.17 |
| 4,5 | [12.42, 19.12] | 6.70 | 15.77 |
| 6,7 | [16.00, 22.42] | 6.42 | 19.21 |
| 8,9 | [10.50, 28.96] | 18.46 | 19.73 |
| 10,11 | [14.74, 20.57] | 5.83 | 17.66 |
| 12,13 | [6.33, 18.75] | 12.42 | 12.54 |
| 14,15 | [2.68, 21.26] | 18.58 | 11.97 |


三个粒度怎么选

base / s9 / s11 三方交替各三轮取中位数(s10 是单次,aiv_vec 这个计数器在三轮里
稳到小数点后一位都不动,所以它的 +215 可信,Duration 和端到端只能当参考):

| 变体 | A 的粒度 | 端到端(ms) | Duration | aiv_vec | aic_scalar | L2 | 最窄窗口 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base | 逐行 tl.max | 27.7361 | 6653.3 | 5755.0 | 5197.6 | 2.106e-4 | — |
| s9 | 全局一个标量 | 23.0093 | 5487.5 | 4718.2 | 5226.9 | 2.301e-4 | 2.75 |
| s10 | 每 head,向量 | 23.4269 | 5554.9 | 4935.4 | — | 2.297e-4 | 10.99 |
| s11 | 每 head 对,标量 | 23.1918 | 5530.5 | 4683.2 | 5293.2 | 2.484e-4 | 5.83 |

s9 比 base 快 17.0%,s11 快 16.4%。

s11 比 s9 多出来的 43us 不是算出来的。它的两个 Vector busy 计数器都更低
(aiv_vec −35,aiv_scalar −59),Duration 却高 43,同时 Cube 侧的 aic_scalar 高 66.3。
aic_scalar 混着 sync_block_wait 的等待时间,Vector 活干得更少而 Cube 等得更久,
只能是 Vector 卡在那次全局 load 上:表是从内存读的,读在循环之前、第一页之前,
program 一上来就得等它回来,而停顿不进任何 busy 计数器,只会把对面的等待顶上去。
要修的话可以让 Cube 段先把表预取进来,不过 43us 不值当,先记着。

速度上三者差在 2% 以内,L2 都在 2.3 到 2.5e-4 之间(base 2.106e-4),真正拉开差距
的是窗口宽度。出窗口不是精度渐变而是直接坏掉(s5 那次 anchor=0 的 L2 是 nan,s8
的结构错是 8.73),所以窗口是这里唯一值得多花钱买的东西。

s11 是该交付的那个:比 s9 慢 0.8%,窗口宽一倍。s10 的 L2 最好,但好的那 0.16%
不值 215us,而且它的窗口优势要到换层出界时才用得上,这一层用不着。

s11 的 L2 比 s9 退了 8%,原因是交集中点被两个 head 拉扯,离各自最优都远——比如
(12,13) 这一对 A 取 12.54,而 head 12 自己的最优是 11.19、head 13 是 13.14。A 取
中点只保证不出界,不保证精度最好;窗口内哪个 A 的 L2 最低还没量,这是个独立的小问题。

剩下的缺口两条:s10 和 s11 都没处理 SPLIT_VECTOR_ROWS=True 那条路的 upper 行;
标定本身还是硬编码在模块里的常数表,要上生产得挪到建图时按 head 算一次,
顺带加一道保护——算出来的区间要是空的就回退到 anchor_value=None 走原来的
tl.max 路径,最坏是没有加速而不是静默算错。


新增文件

| 文件 | 说明 |
| --- | --- |
| `probe_sample.py` | 逐 head 的 A 区间,以及采样能不能代表全量 |
| `module-snapshots/attention_ascend.s10.py` | A 按 head 走,anchor 是向量 |
| `module-snapshots/attention_ascend.s11.py` | A 按 head 对走,anchor 仍是标量 |
| `scalar_s10.py` / `scalar_s11.py` | 对应运行脚本 |
| `stages11.sh` | base / s9 / s11 三方交替 |

模块 md5:s10 是 2352c8e2a582ba56409595eedb82dddb,s11 是 461238232614d9e007a7f7e9174d1c77。

采样标定在任何粒度都不安全,所以 A 改成调用方必须显式提供

上一节说 per-head 窗口宽四倍、采样"看着可行",那是拿全局池的偏差去比 per-head 的窗口,
不严谨。probe_pair.py 在每对自己的 8192 行里重做了一遍,结论是否定的:

| 每对采 N 行 | max 被低估 | min 被高估 | 20 次里八对全安全 |
| --- | --- | --- | --- |
| 64 | 8.291 | 6.173 | 0/20 |
| 256 | 6.504 | 5.035 | 0/20 |
| 1024 | 5.118 | 4.177 | 0/20 |
| 2048 | 4.910 | 3.516 | 0/20 |
| 4096 | 3.957 | 3.452 | 0/20 |
| 8192 | 0.000 | 0.000 | 20/20 |

8192 那行 20/20 是因为每对总共就 8192 行,等于没采样。真正采样的五档全是 0/20,
等间隔跨步(每隔 256/64/16/4)也全不安全。最好的一档偏差 7.41,而最窄的一对窗口
只有 5.83,差着一截。

把两次测量并起来:

| A 的粒度 | 最窄窗口 | 采样偏差最好的一档 | 够不够 |
| --- | --- | --- | --- |
| 全局一个 | 2.75 | 4.15(N=16384) | 不够 |
| 每 head 对 | 5.83 | 7.41(N=4096) | 不够 |

极值行太稀疏是数据本身的性质,换采样策略没用。安全的 A 只能来自全量扫一遍逐行
最大值,而算逐行最大值就要做一遍完整 QK,正是这一节删掉的那个归约。建图时做一次、
摊到后面所有推理上是划算的,但得有代表性的 Q/K,这一层的 dump 代表不了线上流量。

所以没有按原计划把算好的常数表塞进模块,那等于把一个站不住的假设写进生产路径。
s14 把 A 变成调用方必须显式提供的入参:

    def npu_paged_prefill(..., anchor_table=None):
        # None -> kernel 走原来的 tl.max 路径,慢但永远对
        # 给了表 -> 走快路径,正确性由调用方的标定负责

入参校验照 value_head_scales 的样子写,形状、dtype、设备、连续性都查,注释里写明
每个值必须满足 rowmax - 15 <= A <= rowmin + 14。模块里没有常数表、没有环境变量。

两条等价性断言都对上了:

| 变体 | anchor_table | 端到端(ms) | Duration | aiv_vec | L2 |
| --- | --- | --- | --- | --- | --- |
| base | 不存在这个参数 | 27.69 | 6655.8 | 5755.0 | 0.00021059546270407736 |
| s14 | None | 27.69 | 6655.8 | 5755.0 | 0.00021059546270407736 |
| s11 | 写死的常数表 | 23.19 | 5530.5 | 4683.2 | 0.000248363969149068 |
| s14t | 同一张表 | 23.79 | 5491.3 | 4683.2 | 0.000248363969149068 |

不传表时 L2 和 aiv_vec 与 base 逐位相同,说明新加的追踪期分支完全没碰原路径;传表时
与已验证过的 s11 逐位相同,说明表路径的数值等价。s14t 只是测试用的壳,多三行从
ZW_ANCHOR_PAIRS 读表,生产那份 s14 里没有。


Python None 不能跨进嵌套的 triton.jit 调用

原本想用 anchor_value=None 当"没有 anchor"的信号,和 kernel 里 probability_words
is not None 一个路子。编译直接失败:

    AttributeError("'NoneType' object has no attribute 'type'")

出错节点是 ast.With,也就是 with cv.scope(...) 那个块。错误被测试脚本的
repr(exc)[:400] 截掉了尾巴,前 400 字全是 kernel 源码,所以一开始只看到个
CompilationError、看不到原因;把截断改成取后 900 字才拿到这句。

base 里 probability_words=None 之所以没事,是因为它只在 kernel 顶层做 is not None
判断、从不往下传;_probability 签名里的 previous_max=None 这个默认值从来没被真正
走到过。也就是说"把 None 传进嵌套 jit 函数"在这个文件里本来就没有先例。

试过把 anchor_table 从位置参数挪到签名末尾当带默认值的关键字参数(s13),照
probability_words 的样子写,没用,报一模一样的错——所以跟声明方式无关,就是 None
这个值本身过不去。

能用的写法是不传 None:给 _probability 加一个 USE_ANCHOR: tl.constexpr 开关,不用表
的时候 anchor 传 0.0(Python float,有类型),开关置 False。两条路各自编一份,
None 根本不进函数,不传表那一路编出来和 base 的 L2 逐位相同。


新增文件

| 文件 | 说明 |
| --- | --- |
| `probe_pair.py` | 算逐行最大值并存成 rowmax-layer2.pt,占卡约一分钟 |
| `anal_pair.py` | 纯 CPU,读那个 pt 做每对的窗口和采样分析 |
| `module-snapshots/attention_ascend.s14.py` | 可交付形状,anchor_table 由调用方提供 |
| `module-snapshots/attention_ascend.s14t.py` | 仅测试用,多三行从环境变量读表 |
| `module-snapshots/attention_ascend.s12.py` | None 当信号,编译失败,留作记录 |
| `module-snapshots/attention_ascend.s13.py` | 同上,改成关键字默认值,仍失败 |
| `scalar_s12.py` / `scalar_s13.py` / `scalar_s14.py` / `scalar_s14t.py` | 对应运行脚本 |

模块 md5:s14 是 e912aef8,s14t 是 d4b37a86,s12 是 fae83a93,s13 是 4728df57。
