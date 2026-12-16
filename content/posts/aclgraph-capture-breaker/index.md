---
title: "22 轮实验抓一个 capture breaker：aclgraph 集成实录"
date: 2026-12-16
slug: aclgraph-capture-breaker
draft: false
description: "FA 内核让 graph capture 必炸。22 轮实验（a7→a27 + e19→e27）的定位链：per-op probe → 判别式锁定 → kernel 表只剩 1 个 FlashAttentionScore → 四组合矩阵证明是 bishengir 管线自身的 pattern rewrite。绕开 = 3D reshape + FA 分区外，replay 4.0x。"
tags: ["NPU", "Ascend", "graph capture", "torch.compile", "编译器调试"]
categories: ["排查实录"]
summary: "想让整图 capture 进 aclgraph 换 launch 开销，capture 却在 107025 错误上必炸。22 轮实验的完整定位链：先 per-op probe 划定唯一 FAIL 组（sdpa/FA），再发现大形状 PASS 是融合差异的假象，判别式收敛到『4D softmax 末维 + 4D bmm 同时存在』，kernel 表显示 FAIL 变体整链只剩 1 个 FlashAttentionScore 内核，最后四组合矩阵（fp32/fp16 × sdpa_fusion ON/OFF）证明 TE FX 图里根本没有 FA 节点——FlashAttentionScore 是 bishengir 编译管线自身的 pattern rewrite，py 层关不掉。绕开 = attention 改 3D reshape 走 BatchMatMulV3（无 FA 内核）→ capture PASS + replay 4.0x；集成四件套配方。反直觉数据：nanogpt 13 分区后反而慢于整图——cudagraph 的价值在少分区场景。"
---

> **TL;DR**：部署配方缺最后一块——把整图 capture 进 aclgraph，省掉 launch 开销。capture 却必炸：`107025 substream-join`。**22 轮实验**（a7→a27 + e19→e27）的定位链：
>
> 1. **per-op probe**（eager 逐算子）：唯一 FAIL 组 = sdpa/FA——LN/softmax/maskfill/bmm/transpose 全 PASS；
> 2. **假象排除**：大形状（T1024）4D softmax+bmm compiled PASS——由融合差异造成，小形状 FAIL 才是真信号；判别式收敛：**4D softmax（末维）+ 4D bmm 同时存在**；
> 3. **kernel 表一锤**：FAIL 变体整链只剩 **1 个 FlashAttentionScore 内核**（替换了全部 bmm+softmax）；
> 4. **四组合矩阵定案**（fp32/fp16 × TE SdpaFusionPass ON/OFF）：**FA 全部出现**——TE FX 图里根本没有 FA 节点，`FlashAttentionScore` 是 **bishengir 编译管线自身的 pattern rewrite**，py 层任何开关都关不掉（rule_mask 已被后端接管）。
>
> **绕开**（a27）：attention 改 3D reshape（`qkv.view(B*T,H,D).transpose(0,1)` → BatchMatMulV3 路径，无 FA 内核）→ **capture PASS + numeric_match + replay 0.714ms vs compile 2.84ms = 4.0×**（123M 参数 nanogpt 六层整模型）。
>
> 集成四件套配方 + 一个反直觉数据：nanogpt 13 分区后反而慢于整图（每段 copy-in 吃掉收益）——**cudagraph 的价值在少分区场景，分区数是价值开关**。

## 案发：capture 必炸

部署配方（[HF32](https://mol9026.github.io/tech-blog/posts/hf32-precision-lever/) + stack knobs）之外，最后的杠杆是 aclgraph：launch-bound 的图整图 capture，replay 时省掉全部 launch 开销。机制侧条件都已具备（`TORCHINDUCTOR_CUDAGRAPHS=1` 激活 graph_partition、`cudagraphify` 已被 patch 成 npugraphify）——一跑，capture 在 `107025 substream-join` 必炸。

这个错误的语义：capture 期间出现了**副流尾任务没有 event-record 收尾**——图里某个内核跨了双流，且流的汇合方式不符合 capture 协议。NPU 的 FA（FlashAttention）内核正是 vec+cube 双流执行——第一嫌疑立刻锁定。但**第一嫌疑 ≠ 可提交的判据**，接下来的 22 轮是把「FA 嫌疑」变成「FA 判据」。

## 定位链：四步收敛

### 第 1 步：per-op probe 划定 FAIL 组

eager 模式下逐算子单独 capture（a11）：LN、softmax、mask fill、embedding、bmm、transpose、arange——**全部 PASS**；唯一 FAIL 组 = sdpa/FA 三个变体。范围从「整图」缩到「FA 族」。

### 第 2 步：排除大形状 PASS 的假象

a13/a15（compiled 算子 probe）出现困惑：真实尺寸的 4D softmax+bmm（T1024）**居然 PASS**——与「FA 嫌疑」矛盾？a17-d/a18 收窄形状后发现：**小形状的 4D bmm + 4D bmm（softmax 夹心）FAIL 可复现**——大形状 PASS 是**融合差异**的假象（不同形状走不同融合路径，FA 内核只在小形状链上被生成）。判据必须按「内核是否出现」判，不能按「算子是什么」判。a19-a22 确定性分离后，判别式收敛：**softmax（4D 末维）与 4D bmm 同时存在 → FAIL**。

### 第 3 步：kernel 表一锤定音

a24 抓 FAIL 变体的完整 kernel 表：整链**只剩 1 个 FlashAttentionScore 内核**——全部 bmm + softmax 被 it 替换。到此证据链完整：FA 内核在链上 ⇔ capture 必炸。

### 第 4 步：四组合矩阵证明「关不掉」

按理 TE 的 SdpaFusionPass（FX 层把 sdpa 换成 FA 调用）关掉就没了——a26 的四组合矩阵（fp32/fp16 × TE pass ON/OFF）：**FA 全部出现**。TE FX 图里根本没有 FA 节点——`FlashAttentionScore` 是 **bishengir 编译管线（闭源后端）自身的 pattern rewrite**：它把 4D softmax+bmm 组合无条件重写为 FA。py 层 `enable_graph_optimize=False` 无效，rule_mask 已被后端接管，**py 层无任何开关可关**。

这一步把问题从「我们代码的 bug」永久划到「vendor 管线行为」——[双层根因](https://mol9026.github.io/tech-blog/posts/dual-root-cause-vendor-bug/)的分界法在这里再次生效：四组合矩阵就是那次说的「检查点」，把 TE 层和 bishengir 层干净分开。

## 绕开：换一条没有 FA 的路

vendor 管线关不掉，那就**不喂给它重写的素材**（a27）：attention 改 3D 形态——

```python
qkv.view(B*T, H, D).transpose(0, 1)   # 3D → 走 BatchMatMulV3 路径
```

BatchMatMulV3 不触发 bishengir 的 FA rewrite → 链上无 FA 内核 → **RELAXED capture PASS + numeric_match=True**。收益实测：nanogpt 六层整模型（123M 参数）**replay 0.714ms vs compile 2.84ms = 4.0×**——launch-bound 图的 launch 开销被 capture 整段吃掉。

## 集成四件套（部署配方）

```text
① TORCHINDUCTOR_CUDAGRAPHS=1                 激活 graph_partition（唯一闸门）
② FA same-schema unsafe 代理分区              FA 段隔离到分区外（capture-safe）
   —— 代理 op 必须 same-schema 多输出 + Tag.cudagraph_unsafe
③ 模型侧 CPU 常量移 NPU                      freqs_cis 类 attr → .to(device)
   —— 否则图内 prims.device_put 触发 107030（capture 中 H2D）
④ slow_path_cudagraph_asserts=False          池断言兜底
```

②的细节值得展开：FA 不能进 capture，但要让它**前后的段**能 capture——TE 的 graph_partition 把 FA 圈进独立分区（same-schema 代理 op + `cudagraph_unsafe` tag，代理必须保持多输出 schema——**单输出代理会让下游 getitem 落进分区，Tensor 索引 [0] 变首行 → shape 错**，这是五坑里最阴的一个）。其余三坑：op 名必须带命名空间（`npu::npu_fusion_attention.default`，裸名不生效）；CPU 常量 attr 不随 `.to(device)` 搬（入图即 107030）；池断言在 FA 分区外的 warmup 可能误报。

## 反直觉：cudagraph 不是越多越好

集成实验里最意外的数字：nanogpt 用 FA 代理分区拆成 **13 个分区**后，replay **3.18ms——反而慢于无 cudagraph 的整图 2.50ms**。

机理：每个分区边界都有 copy-in/copy-out（池管理的输入拷贝），13 个分区 = 13 段拷贝开销；而 nanogpt 的图 launch 占比不高，省下的 launch 费不回拷贝。对照：**speech_transformer launch-bound（每步大量小 kernel）→ 1.75× 正收益**；t5 device-bound → capture PASS 但 wall 无变化。

**结论把 cudagraph 从「开了就好」变成「有适用判据的开关」**：

```text
适用：launch-bound + 少分区（FA 隔离后 ≤2 分区）
不适用：分区数爆炸（copy-in 吃掉收益）/ device-bound 图（无 launch 可省）
```

顺带的方向校准：llama train 缺口的根因之一是 `freqs_cis` 类 CPU 常量入图——模型侧一行 `.to("npu")` 绕开，这类「模型侧一行」的修复在部署配方里的性价比远高于编译器侧改造。

## 方法论沉淀

1. **嫌疑 → 判据的距离 = probe 实验的距离**——「FA 是嫌疑」不值钱，「softmax(4D 末维)+4D bmm 同时存在 → FAIL」这个判据才值钱；中间隔着 per-op probe、形状收窄、kernel 表三步。
2. **kernel 表是归因的终审**——算子层怎么说都可以是假象（融合差异），内核级表格一锤定音。
3. **「py 层关不掉」要靠矩阵证明**——ON/OFF × 参数组合的矩阵把「我们的开关坏了」和「后端管线行为」干净分开（vendor 分界的又一次应用）。
4. **关不掉就绕开**——vendor pattern rewrite 不可配置时，换一条不触发它的等价路径（3D reshape），比等待 vendor 修复快得多；但要把「性能未必差」的假设留给 benchmark 验证，别当结论。
5. **capture-safe 判据可枚举**——vec+cube 双流内核（FA 族）是唯一的 capture breaker，其余 TE 生成内核全部 safe；判据枚举让 capture 从玄学变成 checklist。
6. **cudagraph 有适用判据**——launch-bound + 少分区才正收益；分区数是价值开关，不是配置常数。

---

*系列关联：[641× 歼灭战](https://mol9026.github.io/tech-blog/posts/a5-culprit-kernel-641x/)（dispatch 形态考古的姊妹篇）、[双层根因](https://mol9026.github.io/tech-blog/posts/dual-root-cause-vendor-bug/)（vendor 分界法）、[同窗 A/B](https://mol9026.github.io/tech-blog/posts/within-run-ab/)（本篇全部数字的测量底座）。部署配方终版见[下一篇](https://mol9026.github.io/tech-blog/posts/five-model-deployment-recipe/)。*
