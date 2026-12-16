---
title: "同窗 A/B：跨跑 wall 对比全部无效，以及三类性能假信号"
date: 2026-12-16
slug: within-run-ab
draft: false
description: "llava eval 测出 compile 0.86x『反向加速』——机器漂移让跨跑 wall 全部失效。同进程交错 A/B 协议 + 三类假信号分类（cache 双峰/平台漂移/采集器副作用）+ R 链归因法。"
tags: ["NPU", "性能调优", "Benchmark", "方法论"]
categories: ["性能调优"]
summary: "llava eval 复测跑出 compile 0.86x——编译反而更慢。同窗内 nanogpt 同一个核 0.5μs 纹丝不动，MatMulV3 却漂移 +15~20%：机器在窗口之间漂移，跨跑 wall 对比全部无效。真值要靠同进程交错 A/B（warmup 后 eager/compile 交替三轮取中位，再跑一遍 eager2 对照窗内稳定性）。本文给三类性能假信号的完整分类：①cache 世代双峰（autotune 落不同融合模式）②机器漂移（跨跑 wall 不可比）③采集器副作用（一次 import 提前激活 TE 后端改变融合分组——bisect 到 if False 都影响结果才知道是 import 副作用）。附 R 链归因法与 knob 显式记账纪律。"
---

> **TL;DR**：五模型部署姿态复测的第一批数据里，llava eval 跑出 **compile 0.86x——编译比 eager 还慢 16%**。这不是回退，是测量失效：同窗内 nanogpt 同一个 kernel **0.5μs 纹丝不动**，MatMulV3 却漂移 **+15~20%**——机器在采集窗口之间漂移，**跨跑 wall 对比全部无效**。修复测量体系本身：
>
> 1. **同窗 A/B 协议**：warmup 后 eager/compile **同进程交错**跑三轮取中位，再跑一遍 eager2 对照（验证窗内稳定）；
> 2. **三类假信号分类**：cache 世代双峰（autotune 落不同融合模式）/ 平台漂移（本篇）/ **采集器副作用**（一次 import 提前激活 TE 后端改变融合分组——bisect 到 `if False` 分支都影响输出，才发现是 import 副作用）；
> 3. **R 链归因法**：回归出现后按序隔离（关单个 PR → 撤全部 PR → 关全部 knob），每步显式记账回退——R1 的 knob 残留曾导致两次 NoTritonConfigsError、误导归因一整轮。
>
> 修完测量，llava eval 真值 **1.10x**（加速），nanogpt 稳定 1.42x。测量体系不对时，后面所有优化结论都在流沙上。

## 0.86x 的「反向加速」

复测脚本跑完，汇总表里一行刺眼：llava eval，compile 0.86x——比 eager 慢。同一天跑的 nanogpt 正常（1.42x），llava train 也正常。按流程，这一行有两个候选解释：真回退，或测量问题。

判别的关键证据来自**同窗对照**：同一个采集窗口里，nanogpt 的同一个 kernel 耗时 0.5μs、纹丝不动（窗内稳定），而 llava 的 MatMulV3 系列却比上午的采集**漂移 +15~20%**。同窗内有的核稳如磐石、有的核漂移 15 个点——**机器状态在窗口之间变了**。上午测 eager、下午测 compile 的跨跑对比，比较的不是两个代码态，是两台「不同的机器」。

llava eval 的真值要重测：**同进程交错 A/B**。

## 协议：同窗交错 A/B

改造后的测量协议，三条纪律：

```text
① 同进程：eager 与 compile 在同一个 python 进程里交替执行
   ——共享同一份机器状态、同一套缓存、同一段时钟
② 交错多轮：warmup 后 eager/compile 交替跑 3 轮，取中位
   ——单轮的过渡噪声（首次 compile 后的缓存写入、池整理）被中位滤掉
③ eager2 对照：跑完 compile 后再测一遍 eager
   ——窗内 stability 的直接证据：eager1 ≈ eager2 才算有效窗口
```

重测结果：llava eval **真值 1.10x**（compile 更快——0.86x 是纯伪影）。nanogpt 也顺带修了一次测量：首轮 A/B 三次读数 14.7/13.7/19.9ms 大幅摆动，是 compile 后的**过渡噪声**；交错三轮后稳定到 17.7/12.5，1.42x。

**纪律的优先级**：这台机器上（也可能任何共享机群上），「同窗交错」不是优化项，是**前提项**——不做它，所有跨跑数字都该标「不可比」。

## 三类性能假信号

这个月踩过的假信号凑齐了三类，每一类的机理和破法都不同：

### ① cache 世代双峰（autotune 落不同模式）

同一份代码，不同 cache 世代下 autotune 落到**不同的融合/tiling 模式**——nanogpt 的 LN 在 v2 base 是 100~110 个 mega 核，fresh cache 重跑变 10 个，模式本身值 8%。**跨 cache 世代的 census 对比先判模式，模式不同数字无效**（[双平台重跑](https://mol9026.github.io/tech-blog/posts/dual-platform-rerun/)已详述，此处归类）。

### ② 平台漂移（本篇主案）

机器状态在窗口间漂移——同一 kernel +15~20%。共享机群的租户负载、DVFS、内存池状态都是漂移源。**破法只有同窗交错**，没有统计手段能从两个不同窗口的数字里救回可比性。

### ③ 采集器副作用（最阴的一类）

speech eval 的融合分组在 base/stack 两态间「漂移」（301→356 个 kernel）——bisect 矩阵一路收窄：撤掉全部 PR 仍现；关掉全部 knob 仍现；**把 stack 分支的代码改成 `if False:`（纯死代码）都不再现；只 import 不执行就复现**。

真相：采集脚本的 stack 分支里有一句 `import torch_npu._inductor.triton_experimental.config`——**import 这个动作本身**提前激活了 TE 后端，改变融合分组（LayerNormV4 extern 等 31 个新 extern 出现）。不是任何 PR 回退，是**采集器自己在两态间引入了不对称**。修复②关闭：canonical 态恢复后该漂移消失，真实 e2e 单 import 路径无此不对称。

**这一类的可怕之处**：它让「base vs stack 对比」这个最基础的实验范式失效——你以为在比代码，实际在比「谁的采集路径多了一次 import」。**bisect 到死代码都影响输出，就是这类伪影的签名。**

配套纪律：**collector 改动必须跑 base/stack 对称对照**；R 链/复测的 patch 时序必须核对（进程先于 patch 启动 = 无效数据）。

## R 链归因法：回归的有序隔离

三 PR 上线后 A5 五模型出现回归（speech/llava launches 356/915），归因用 R 链——**每步只动一个变量，且显式记账**：

```text
R1  关 PR③（prover 升级）      → 356/915 仍现   → PR③ 排除
R2  撤全部 PR（union_stack-only）→ 仍现          → 三个 PR 全排除
R3  关全部 knob                 → device 8344→3112 → 病灶在 knob 姿态
```

R3 定案：**manual persistent knob（`persistent_reduction_enable=True`）没有 r 下限守卫**——speech 的 r0=31 小归约被强制进单遍形态，0.5→21μs/launch（**40 倍**），device 整体 3 倍回退。而 auto 路由（!51075）自带形状门不会犯这个错——**部署姿态应为 auto ON + manual OFF**，manual knob 交由未来的 r0 下限守卫。

R 链的学费在记账：R1 临时改的 `clamp_mode="on"` 没有显式回退，残留在后续实验里，llava 连吃两次 NoTritonConfigsError、归因误了一轮。**隔离实验的每个临时改动都要登记进回滚清单**——归因实验自己先别变成新变量。

## 一个顺带的真 bug：stale cache 冒充「正常」

同窗复测顺带揭了一个 TE SdpaFusion pass 的真 bug：`sdpa_fusion.py` 里 `_a1 = qk.args[1]` 在 target 类型检查**之前**执行，而 `_walk_scale` 会返回任意非 mul 节点（llama 的 softmax/transpose 都是单参数）→ IndexError → **整条 pre-grad pass 崩，llama1_meta 冷缓存 compile 直接挂**。

值得记的不是 bug 本身，是它为什么此前没被发现：上午的「正常」数字来自 **stale fx-graph-cache**——缓存里存着旧图，崩掉的 pass 根本没被执行。**缓存在这里扮演了[验证失效](https://mol9026.github.io/tech-blog/posts/validation-trust-failures/)里「验证对象错位」的角色：你以为在验证新代码，实际在回放旧产物。** 修复（调序 + 参数数守卫）后冷缓存全流程恢复——bug PR 待提，patterns 齐备。

## 方法论沉淀

1. **跨跑 wall 对比默认无效**——共享机群上，同窗交错 A/B 是所有性能结论的前提，不是选项。
2. **假信号要分类管理**——双峰（判模式）、漂移（同窗交错）、采集器副作用（对称对照）各有签名和破法；「bisect 到死代码仍影响输出」是 import 副作用的指纹。
3. **R 链归因 + 显式记账**——每步一个变量，临时改动进回滚清单，否则归因实验自己引入新变量。
4. **缓存的图 ≠ 当前代码的图**——性能「正常」可能只是 stale cache 在回放；冷缓存验证是编译期 pass 的唯一可信形态。
5. **eager2 对照是最便宜的有效性检查**——5 秒钟的第二次 eager，值回一整轮重测。

---

*部署姿态终版表见[下一篇](https://mol9026.github.io/tech-blog/posts/hf32-precision-lever/)与[五模型部署配方](https://mol9026.github.io/tech-blog/posts/five-model-deployment-recipe/)。R 链的 knob 姿态结论（auto ON/manual OFF）的完整版在[解析式 pin](https://mol9026.github.io/tech-blog/posts/a5-culprit-kernel-641x/)语境。*
