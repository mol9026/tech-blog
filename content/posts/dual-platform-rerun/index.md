---
title: "双平台重跑收官：四个坑、一个 md5 归因闭环，和两个没解开的谜"
date: 2026-12-08
slug: dual-platform-rerun
draft: false
description: "A5/A2 双平台 base vs stack 双态重跑收官：A5 train 组 -18~-26% 且 compile 追平 eager；A2 构建代差 728 提交走 cherry-pick 正解、回退归因靠 output_code md5 闭环。llava 的 fp32 train OOM 与 eval bin 漂移两个谜诚实保留。"
tags: ["NPU", "Benchmark", "性能调优", "方法论"]
categories: ["性能调优"]
summary: "优化栈合入评估的最后一关：A5/A2 双平台、base/stack 双态、同脚本同协议重跑四模型。A5 收割——train 组 -17.8%~-25.9%，llava/llama16h 的 compile 耗时追平 eager；A2 排雷——构建代差 728 提交，全树 overlay 撞墙后 cherry-pick 13 个提交才是正解，persistent 被 UB 门自动吸收（芯片差异被设计接住的好例子），一次回退靠 output_code.py md5 相同闭环归因到 rescue fold 决策。两个未解之谜诚实保留：llava fp32 train 结构性 OOM（56.8GB，5 实验 3 配置全灭），eval 侧 kernel bin 完全漂移（126ms vs 18.8ms，排除法走完只剩 CANN 算法选择敏感候选）。附 GROUPS bash 内置变量等四坑。"
---

> **TL;DR**：优化栈（950DT 系列的全部 PR）合入评估的最后一关——**双平台（A5 950DT / A2 910B2）× 双态（base / stack）× 同脚本同协议**重跑四模型：
>
> **A5 收割**：compile_train **-17.8%（nanogpt）/ -20.2%（llava）/ -25.9%（llama16h）**，llava 与 llama16h 的 compile 耗时**追平 eager（0.99×/1.01×）**——编译开销不再是独立的税。
>
> **A2 排雷**：构建代差 **728 提交**，全树 overlay 撞墙，cherry-pick 到旧构建才是正解；persistent 被 UB 门自动门掉——**芯片差异被设计接住**（好信号）；一次 +10~31% 的「回退」靠 **output_code.py md5 相同**闭环归因到 rescue fold 决策（!51227 修复），另一部分是 autotune 双峰振荡（[前篇](https://mol9026.github.io/tech-blog/posts/validation-trust-failures/)已述）。
>
> **两个未解之谜诚实保留**：llava fp32 train **结构性 OOM**（params+grads 56.8GB，5 实验 3 配置全灭）；llava eval **kernel bin 完全漂移**（126ms vs 上月 18.8ms，排除法走完，候选只剩 CANN 算法选择对运行时状态敏感）。
>
> 附四个环境坑：GROUPS 是 bash 内置变量（前缀赋值被吞 → 4 次 OOM 假象）、namespace package 部分覆盖不生效、repo 根目录跑 UT 被 repo 树遮蔽 site-packages、llava 边缘内存必须单模型单进程。

## 为什么双态重跑是最后一关

950DT 系列的修复（641× 歼灭战、双层根因、UT 战役）在各自的 microbench 和 UT 上都收了口，但[前篇](https://mol9026.github.io/tech-blog/posts/validation-trust-failures/)的教训之一就是「UT 全绿 ≠ 可合入」——**knob/路由类 PR 必须过 e2e 全形状门禁**。双平台双态重跑就是这个门禁的最终形态：

```text
base  = 各平台现状（A5: site-packages；A2: 10 月构建零改动）
stack = 优化栈（A5: 13 PR 全栈影子环境；A2: cherry-pick 13 PR 的 overlay）
口径不变：warmup3/active10/repeat3 median，train=fwd+loss+bwd no optimizer
同脚本背书：A5 用 a5_collect.py 协议，A2 用同协议的 a2_collect_v2.py
```

「同一脚本同协议」不是洁癖，是可比性的唯一背书——base 与 stack 之间只允许代码栈一个变量，脚本差异就是第二个未控制的变量。

## A5 侧：收割

影子环境先排掉一个隐蔽根因：site-packages 原版 `torch_npu` **缺 `is_triton_capable` override** → `torch.utils._triton.has_triton()` 恒 False → torch.compile 直接报 TritonMissing。11 月能跑是因为 patched_env 里带着补丁——共享 env 补上后（备份 .bak）两态才都有资格开跑。

结果（compile_train，base → stack）：

| 模型 | 变化 |
|---|---|
| nanogpt | **-17.8%** |
| llava | **-20.2%** |
| llama16h | **-25.9%**（4096×512 回归 loop form 额外收益） |
| llama1_meta | +2.2%（噪声带） |

最有分量的两个数字：**llava compile 1.01×、llama16h 0.99×（相对各自 eager）**——compile 耗时追平 eager，意味着编译优化在这两个模型上已经从「额外开销」变成「净赚」。eval 组 +3~9% 回退待优化（诚实边界，下轮 train-only 路由处理）。

## A2 侧：排雷

### 坑一：构建代差 728 提交

A2 的 site-packages 是 10 月构建（git14dc54e），分支 tip 领先它 **728 个提交**。第一反应是照搬 A5 的做法——整树/`.so` 混合 overlay——直接撞墙（`_C._set_default_acl_config_path` 缺失：新 py 树配旧 .so，接口对不上）。

正解尊重了现实：**`git checkout -B stack_a2 14dc54e` + cherry-pick 13 个提交**——把我们的修复移植到旧构建上，只 overlay `_inductor` 目录（纯 py）。UT 17/17 绿。**「把修复带到旧基线」而不是「把旧基线拖到新分支」**——代差太大时，前者是唯一的可行路径。

### 好信号：persistent 被 UB 门自动吸收

A2 是 48 核 / UB 192KB——**低于 persistent 形态的 256KB UB 门**。结果：A2 上 knobs 注入无效，persistent 全家族自动门掉，A2 的 stack 收益全部来自非 A5-gated 的 PR。

这是一次设计验证：641× 篇里加的 UB 门控（A2 192KiB 装不下 196KiB tile）在双态重跑里**自己接住了跨芯片差异**——A5 的收益没有溢出成 A2 的风险。门在正确的位置，比门存在本身更重要。

### 归因闭环：md5 相同 → 差异在 fold 决策

A2 侧出现 nanogpt/llama1_meta compile 组 **+10~31% 回退**，必须归因。手段很朴素但极硬：**对比 base/stack 的 `output_code.py`——md5 相同**。

md5 相同意味着**融合图完全没变**（生成了同样的 kernel），那么 wall 差异只能来自**运行期决策**：rescue fold（clone-contract 折叠）。顺藤摸到 G3 的 blanket 限制（rank≥3 非行主 clone 一律 materialize）在 A2 过度限制——llama1_meta 的 Transpose +4311μs 爆发。修复（!51227）：加 **2.5M 元素下限**（依据：G3 坏例 3.1M；A2 实测 ≤2M 的 clone fold 会被消费端吸收，transposed-gather 是随尺寸放大的带宽效应）。修后 llama1_meta compile_eval +31.4% → **+0.6%**，compile_train 转负（-2.0%）。

**md5 归因法的价值**：把「性能差异」的二分定位从猜测变成断言——产物相同 → 查运行期；产物不同 → 查融合期。两行命令省掉一轮瞎猜。（nanogpt 残余 +12~19% 则是 autotune 双峰振荡，非 PR 回退——见[前篇](https://mol9026.github.io/tech-blog/posts/validation-trust-failures/)「保鲜期」节。）

## 两个没解开的谜

双态重跑的完整交付不止是数字，还包括**没解开的谜的原样报告**——它们决定数据的使用边界：

### 谜一：llava fp32 train 结构性 OOM

params + grads = **56.8GB**，compile_train 差 174MB——就差这一点，5 次实验 3 种配置（原始 / max_split / expandable_segments+分配顺序）全部 OOM。**11 月的单次通过是运气**，不是能力。expandable_segments 能救 2.7GB 但不够。

处置：报告标注 N/A（结构性内存不足，非代码问题），复跑协议固化为 llava 拆单模型单进程（顺带发现：拆 group 子集时编译预热必须一起裁剪，否则预热本身把内存吃掉）。

### 谜二：llava eval 的 kernel bin 漂移

eval 126ms vs 上月 18.8ms——**6.7 倍**，而 base-vs-stack 对比完全正常（126.10 vs 126.02，两态一致）。排除法逐项走完：视觉塔（无）、版本漂移（无）、分配器脏池（探针排除）、DVFS（排除）、llama16h（完美复现作对照）。kernel 级证据：mm bin 组完全漂移（225 次/步、283μs vs 85 次/步、11.4μs）。

剩余候选：**CANN mm 算法选择对运行时状态敏感**。解不开就解不开——**base/stack 对比仍然有效（两态同病，变量受控），只是「A5/A2 vs GPU」的对比页需要标注**。测量体系对「已知异常」的处理方式，决定它的可信度上限：藏起来是最大的风险，标注出来才是资产。

## 四个环境坑（一次收齐）

1. **GROUPS 是 bash 内置数组变量**——`GROUPS=x cmd` 前缀赋值被吞，导致 4 次「OOM 假象」。自定义环境变量避开 GROUPS/SECONDS/LINES/RANDOM 这类内置名；
2. **namespace package 部分覆盖不生效**——影子环境必须**全树拷贝**（torch_npu 是 regular package，部分 overlay 会得到混合态）；
3. **repo 根目录跑 UT 会被 repo 树遮蔽 site-packages**——UT 文件放 /tmp、cd /tmp 再跑；cherry-pick 后 UT 的 cwd 纪律同理；
4. **llava 级边缘内存必须单模型单进程**——「单进程跑 4 模型」的脚本结构与逐模型 cache 调度叠加会碎片累积，11 月的通过是运气不是余量。

## 方法论沉淀

1. **双态重跑是 knob/路由类 PR 的合入最终门**——microbench + UT 之后、合入之前，中间隔着 e2e 全形状与双平台。
2. **代差大于阈值时，cherry-pick 到旧基线优于拖新**——修复是资产，基线是现实，资产向现实移动。
3. **门的跨芯片自动吸收是设计验证**——「A5 的收益不溢出成 A2 的风险」靠的不是小心，是 UB 门在正确的位置。
4. **md5 归因二分法**：产物相同查运行期、产物不同查融合期——性能差异定位的第一刀。
5. **未解之谜是报告的一部分**——藏起来是风险，标注出来是资产；谜的边界就是数据的边界。
6. **「上次能跑」不是容量证据**——llava 56.8GB 的边上，单次通过只是运气；容量结论要靠多配置压测。

---

*本篇是 950DT 系列第五篇（收官）。系列：[641× 歼灭战](https://mol9026.github.io/tech-blog/posts/a5-culprit-kernel-641x/) · [双层根因](https://mol9026.github.io/tech-blog/posts/dual-root-cause-vendor-bug/) · [验证失效三型](https://mol9026.github.io/tech-blog/posts/validation-trust-failures/) · [上游 UT 四层根因链](https://mol9026.github.io/tech-blog/posts/upstream-ut-adaptation/)。双态协议与更早的[对齐方法](https://mol9026.github.io/tech-blog/posts/gemm-fingerprint-alignment/)一脉相承：那次管「模型同一」，这次管「代码栈单一」。*
