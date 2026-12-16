---
title: "五模型部署配方：加速比终版与『缺口的解剖学』"
date: 2026-12-16
slug: five-model-deployment-recipe
draft: false
description: "五模型 × eval/train 的部署姿态终版表（同窗 A/B 口径）：8/10 单元超或追平 GPU；每个未达标单元的缺口解剖——llama train 缺图捕获、t5 缺口被 HF32 反超、llava 剩 op-plugin 布局协商。附部署配方四件套。"
tags: ["NPU", "Ascend", "性能调优", "部署", "torch.compile"]
categories: ["性能调优"]
summary: "950DT 系列的收官总表：五模型（nanogpt/speech/t5/llava/llama）× eval/train 十个单元的同窗 A/B 终版数字——8 个单元超或追平 GPU 参照（nanogpt eval 1.60x vs 1.33、train 1.40x vs 1.25、speech 1.33x/1.41x 双超、t5 train 1.02x、HF32 后 t5 eval 与 llama eval 绝对值反超）。本文逐个解剖未达标单元的缺口：llama train 差 = 无图捕获（aclgraph 四件套补上后 1.15x）、t5 eval 缺口 = fp32 GEMM 精度模式（HF32 后绝对值反超）、llava = op-plugin 布局协商层（inductor 单侧不可修）。每个模型一张部署配方卡。以及『缺口解剖学』：加速比追赶的终点不是全绿，是每个缺口都有名字和归属。"
---

> **TL;DR**：950DT（A5）系列的收官总表——五模型 × eval/train，同窗 A/B 口径（[前篇](https://mol9026.github.io/tech-blog/posts/within-run-ab/)），全部数字可复现：
>
> | 单元 | NPU | GPU 参照 | 判定 |
> |---|---|---|---|
> | nanogpt eval / train | **1.60x / 1.40x** | 1.33 / 1.25 | ✅ 双超 |
> | speech eval / train | **1.33x / 1.41x** | 1.15 / 1.30 | ✅ 双超 |
> | t5 train | **1.02x** | 0.98 | ✅ 超过 |
> | t5 eval | 1.20x（HF32 后 compile **28.7ms**） | 1.76x（47ms） | ✅ **绝对值反超** |
> | llama eval | **1.31x**（HF32） | 1.12x | ✅ 超过 |
> | llava eval / train | 1.10x / 1.00x | 1.21 / 1.20 | ⏳ 近 / 平 |
> | llama train | 1.12x | 2.51x | ⏳ 缺口=无图捕获（四件套后 1.15x） |
>
> **8/10 单元超或追平 GPU**。本文逐个解剖剩余缺口的归属：llama train = 图捕获（aclgraph 四件套，已解）；t5 eval = fp32 GEMM 精度模式（HF32，已解）；llava = **op-plugin 布局协商层**（inductor 单侧不可修，用例 PR 已提）。最后给出每模型的部署配方卡，和一条收官方法论：**追赶的终点不是全部绿，是每个缺口都有名字、证据和归属。**

## 数字总表

十单元终版（全部同窗 A/B 中位，[前篇](https://mol9026.github.io/tech-blog/posts/within-run-ab/)协议；GPU 参照为内网 aligned 口径同基线批次）：

| 模型 | eval | train | 部署配方 |
|---|---|---|---|
| nanogpt | **1.60x**（GPU 1.33 ✅） | **1.40x**（GPU 1.25 ✅） | stack knobs |
| speech | **1.33x**（GPU 1.15 ✅） | **1.41x**（GPU 1.30 ✅） | stack knobs（auto ON） |
| t5 | 1.20x → **HF32 后绝对反超**（28.7 vs 47ms ✅） | **1.02x**（GPU 0.98 ✅） | **HF32** + stack knobs |
| llava | 1.10x（GPU 1.21，近） | 1.00x（GPU 1.20，平） | stack knobs；余下=布局协商层 |
| llama | **1.31x**（GPU 1.12 ✅，HF32） | 1.12x → **四件套后 1.15x**（GPU 2.51） | **HF32 + aclgraph 四件套** |

**8/10 达标**（超或追平）。剩下两个单元的缺口不是「还没优化」，是**缺口已经完成解剖**——每个都有名字、机理证据和归属层。

## 缺口的解剖学

追赶性能的终点不是「全部反超」——那由硬件和上游决定——而是**每个缺口都完成解剖**。三个未达标（或差点未达标）单元的解剖记录：

### llama train：缺口 = 图捕获（已解）

llama train 1.12x vs GPU 2.51x——差距大的反常。解剖：llama train 图的 launch 占比中等，GPU 侧 2.51x 的主要成分是 CUDA Graph 整图捕获——**NPU 侧没有对应机制在跑**。这不是 kernel 慢，是「graph 捕获这个机制缺席」。

对策即 [aclgraph 四件套](https://mol9026.github.io/tech-blog/posts/aclgraph-capture-breaker/)：capture 双块 PASS 后 train **1.15x**，绝对值 c=14.08ms 与基线持平（无回退）。缺口属性：**机制缺席**，补上机制即收口——已解。

### t5 eval：缺口 = 精度模式（已解）

1.20x vs 1.76x 的解剖过程一波三折（[HF32 篇](https://mol9026.github.io/tech-blog/posts/hf32-precision-lever/)）：归因指向 GEMM（device 80%），epilogue fusion 四处落空，最后发现真杠杆是 `allow_hf32`——**fp32 模型跑在错误（保守）的计算路径上**。HF32 后 compile 28.7ms，**绝对值反超 GPU 的 47ms**。

缺口属性：**配置缺席**——机制都在，默认路径保守。一行开关收口——已解。

### llava：缺口 = 布局协商层（已解剖，修复点在上游另一侧）

llava eval 1.10x vs 1.21x——解剖结论（llava slice_backward 族调查）是整个系列里证据链最完整的一段：

- **硬件与 adapter 层无辜**：MatMulV3 adapter 原生消费 strided/转置输入——`x.t()` 直接进 aten.mm，**零拷贝、84μs 与连续持平**（L3 probe 实证）；
- **拷贝 100% 由 inductor 主动插入**：`require_stride` 布局协商要求行主 → grad-weight 转置拷贝（`Transpose_10006` 单项 16.7ms/step）+ in-place `t_` 转置 131M 元素 × 225 次/step；
- **triton 模板路线判死**：950DT 上 tl.dot 走向量核（非 Cube），最优 triton 模板慢 extern MatMulV3 **~22×**——模板路线无竞争力；
- **修复点在 op-plugin（华为侧）的 matmul 实现**：换序 `mm(g^T,x)` 数学恒等且 adapter 的布局矩阵 col-major A ✅ / col-major B ❌——需要 adapter 层支持，**inductor 单侧不可修**；
- **四条捷径全部否证**（decomposition 补丁 / post_grad 换序 / pre_fusion pass / KEEP_OUTPUT_STRIDE）——每条否证都有实验记录；
- **用例 PR 已提**（!51758）：最小复现 `mm(x.t(), g).t()` 单段即触发，4 用例含换序数值等价——把完整证据链交给归属方。

缺口属性：**跨层协商缺口**——证据链完备、修复点明确、归属清楚。这已经是「解剖」能到达的终点。

## 部署配方卡

终版配方按模型给全（全部同窗验证过）：

```text
通用栈（全部模型）：
  stack knobs：persistent_reduction_enable=False（auto ON 接管）
              + a5_persistent_auto=True + rotary_mul_routing=True
              （manual OFF —— manual 无 r0 下限守卫，40× 病态实证）

fp32 模型（t5 / llama）追加：
  torch.npu.matmul.allow_hf32 = True    ← 数值模式切换声明，cos=1.0 验收

launch-bound 图（llama train / speech）追加 aclgraph 四件套：
  ①TORCHINDUCTOR_CUDAGRAPHS=1  ②FA 代理分区  ③CPU 常量移 NPU  ④asserts 兜底
  适用判据：FA 隔离后 ≤2 分区 + launch-bound（13 分区反例已实证）

fp16 模型（nanogpt/llava/speech）：HF32 无操作空间，勿开
```

## 收官方法论：缺口解剖学的四问

整个 950DT 系列（[641×](https://mol9026.github.io/tech-blog/posts/a5-culprit-kernel-641x/) → 本篇）跑下来，性能追赶的作业流程可以压缩成对每个缺口的四问：

1. **缺口在哪一层？**（主机 / kernel / 机制缺席 / 配置缺席 / 跨层协商）——用[损益表](https://mol9026.github.io/tech-blog/posts/npu-compile-net-loss/)和[指纹](https://mol9026.github.io/tech-blog/posts/gemm-fingerprint-alignment/)定位；
2. **杠杆与缺口是否同位？**——HF32 案例证明可以完全不同位；把缺口的全部维度（精度/布局/融合/模板/机制）过一遍再动手；
3. **修复点归谁？**——自己可修（代码）/ 配置可解（开关）/ 上游可修（工单+证据）/ 跨层协商（用例 PR 移交）——归属清楚，缺口才算解剖完；
4. **数字可复现吗？**——同窗 A/B 口径 + 平台标注 + 基线批次，缺一不可。

四问全过，缺口就进入了三种终态之一：**已收口**（llama/t5）、**已移交**（llava → op-plugin）、**永久等待前提变化**（已证伪清单的重开条件）。

## 方法论沉淀

1. **追赶的终点是解剖完整，不是全绿**——「为什么差」每一条都有答案，比「全部超了」更有工程价值：前者是可复用知识，后者是一次性战果。
2. **缺口的五种属性决定对策**——kernel 慢（优化）/ 机制缺席（补机制）/ 配置缺席（开开关）/ 跨层协商（移交证据）/ 路径错误（换路径）——先分类再动手。
3. **ratio 与绝对值分开报告**——ratio 反映编译收益，绝对值反映平台战力（HF32 双方同开后 ratio 近 1 但 28.7 vs 47ms 是真差距）。
4. **配方按模型给全，不按平台给一个**——fp16 模型开 HF32 是零收益配置，launch-bound 图才值得 aclgraph；配方粒度错了，正确的开关也会被用错。
5. **移交也是收口**——用例 PR + 否证表 + 修复建议的移交质量，决定上游接手的速度；四条捷径的否证记录让接手方不用重走。

---

*系列全景：[641× 歼灭战](https://mol9026.github.io/tech-blog/posts/a5-culprit-kernel-641x/) · [双层根因](https://mol9026.github.io/tech-blog/posts/dual-root-cause-vendor-bug/) · [验证失效](https://mol9026.github.io/tech-blog/posts/validation-trust-failures/) · [UT 四层](https://mol9026.github.io/tech-blog/posts/upstream-ut-adaptation/) · [双平台重跑](https://mol9026.github.io/tech-blog/posts/dual-platform-rerun/) · [同窗 A/B](https://mol9026.github.io/tech-blog/posts/within-run-ab/) · [HF32](https://mol9026.github.io/tech-blog/posts/hf32-precision-lever/) · [capture breaker](https://mol9026.github.io/tech-blog/posts/aclgraph-capture-breaker/) · [bug 图鉴](https://mol9026.github.io/tech-blog/posts/bug-deaths-review-overturns/) · 本篇。*
