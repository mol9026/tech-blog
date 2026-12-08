---
title: "第二次前向就崩：一个十变体排除法抓出的编译图污染"
date: 2026-12-08
slug: train-reentry-ten-variants
draft: false
description: "模型第二次 forward+backward 必崩 'backward through graph a second time'，症状酷似编译器缺陷。六项 config 侧尝试全部证伪，A/B/C/E/G/H1-H4 十变体排除法 3 小时锁定真因：KV cache 切片写回进 compile 图——模型侧一行改写解锁整条 train 优化线。"
tags: ["NPU", "精度排查", "torch.compile", "调试方法论"]
categories: ["精度排查"]
summary: "LLaMA(小) 的 train 组在 compile 后第二次 fwd+bwd 必崩，报错 'trying to backward through the graph a second time'——这是 autograd 的经典错误，所有人都怀疑编译器把中间结果错误释放了。六项 config 侧尝试（donated_buffer=False / 禁 AOTAutogradCache / 禁 fx cache / dynamo.reset / 复数 RoPE 换实数 / 去 donated 语义）全部证伪。最后用十变体二分（A/B/C/E/G_realrope/H1-H4）3 小时定位：模型 forward 里的 KV cache 切片写回（cache_k[:bsz, pos:pos+seq] = xk）被捕获进 compile 图，re-inplace 语义与图重放冲突。修复是模型侧一行改写（keys = xk，train 语义等价），unlock 整条 train 优化线。教训：报错指向哪一层，bug 不一定在哪一层——错误信息的'经典解读'是最强的误导源。"
---

> **TL;DR**：LLaMA(小) 的 train 组 compile 后**第二次 forward+backward 必崩**：`trying to backward through the graph a second time`。这个报错的经典解读指向 autograd 的 graph 保留问题，于是所有人都在编译器侧找——**六项 config 尝试全部证伪**（donated_buffer=False、禁 AOTAutogradCache、禁 fx cache、dynamo.reset、复数 RoPE 换实数、donated 语义修正）。
>
> 破局靠**十变体排除法**（A/B/C/E/G_realrope/H1-H4，3 小时）：逐个改写模型的可疑结构，看哪一刀让崩溃消失。真因：模型 forward 里的 **KV cache 切片写回**（`cache_k[:bsz, pos:pos+seq] = xk`）——切片赋值被 dynamo 捕获进图，产生 re-inplace 语义，与第二次执行的图重放冲突。
>
> 修复是模型侧一行改写（`keys = xk`，去掉 cache 写回——train 场景 KV cache 本就无用，语义等价），解锁整条 train 优化线。**教训：报错指向哪一层，bug 不一定在哪一层；错误信息的"经典解读"是最强的误导源。**

## 案发：一个"经典"报错

四模型对齐项目里，LLaMA(小) 的 train 组卡在一个奇怪的位置：**compile 后第一次 fwd+bwd 正常，第二次必崩**：

```text
RuntimeError: trying to backward through the graph a second time
(or access the saved tensors directly)...
```

这个报错在 PyTorch 圈的"经典解读"非常成熟：某个中间 tensor 被 retain_graph=False 的 backward 释放了，第二次 backward 撞墙。按照这个解读，嫌疑自然落在**编译器**上——compile 之后的图是编译器管理的，第二次执行撞墙，当然是编译器把不该释放的释放了。

而当时整个项目正处在编译器密集修改期（persistent 解禁、dispatch 门控），"编译器新 bug"的先验概率看起来很高。**这个先验后来被证明是最大的弯路来源。**

## 六项证伪：编译器侧全军覆没

按经典解读，config 层能想到的相关开关全部试了一遍：

| # | 尝试 | 逻辑 | 结果 |
|---|---|---|---|
| 1 | `donated_buffer=False` | 以为是 buffer 复用把 saved tensor 覆盖 | 无效 |
| 2 | 禁用 AOTAutogradCache | 以为是缓存复用了坏图 | 无效 |
| 3 | 禁 fx cache | 同上，缓存层全关 | 无效 |
| 4 | `dynamo.reset()` | 每次执行前重置编译状态 | 无效 |
| 5 | 复数 RoPE 换实数实现 | 以为是复数运算的 autograd 链问题 | 无效（G 变体另证与 RoPE 无关） |
| 6 | donated 语义修正 | 最后一层 buffer 相关嫌疑 | 无效 |

六连空。这时候经验老到的排错者应该已经起疑了：**如果编译器真的坏了，为什么只有这个模型坏？** nanogpt 的 train 组好好的，llama1_meta 也没事——同一个编译器、同一个 persistent 栈，唯独 LLaMA(小) 崩。**模型特异性 + 报错经典解读指向编译器 = 最该怀疑的恰恰是"模型里有编译器没见过的结构"。**

## 十变体排除法

换思路：不再猜编译器哪里错了，而是**改模型，看哪一刀让崩溃消失**——每次只改一个可疑结构，二分收敛。

十个变体（A/B/C/E/G_realrope/H1-H4），覆盖模型的全部可疑结构：

| 变体组 | 改写对象 | 假设 |
|---|---|---|
| A~C | RoPE/attention 相关结构 | 复数运算、rotate_half 链的 autograd 问题 |
| E | 输入构造 | 数据形态触发 |
| G_realrope | 换回真实 RoPE 实现 | 排除自写 RoPE 的嫌疑 |
| **H1** | **KV cache 切片写回**：`cache_k[:bsz, pos:pos+seq] = xk` → `keys = xk` | **cache 写回是嫌疑** |
| H2~H4 | 其他结构组合 | 对照组 |

结果：**H1 一刀，崩溃消失**。H2~H4 组合对照确认没有第二个必要修改。

### 机制：切片写回怎么毒害编译图

```python
# 模型 forward 里的一行（推理常用的 KV cache 模式）
cache_k[:bsz, pos:pos+seq] = xk     # 切片原地写回
keys = cache_k                      # 用写回后的 cache
```

这行代码在 eager 下完全正常——推理的标准 KV cache 用法。但在 dynamo 捕获视角下：

1. 切片赋值被捕获为图内的 **re-inplace 操作**（对 cache_k 的某个 view 做 copy_）；
2. 第二次执行时，图重放要求输入 buffer 的状态与首次捕获时一致——而 cache_k 已被第一次执行改写；
3. autograd 的 saved tensor 机制与这个 re-inplace 组合出经典的 "backward a second time" 崩溃。

**一句话：推理模式的 KV cache 写回，混进了 train 模式的编译图。** 而在 train 场景，KV cache 本来就没有存在的意义（每步全长重算，没有增量解码）——cache 写回是模型代码里一段"继承自推理用法"的死语义。

### 修复：一行，语义等价

```python
keys = xk          # train 场景：不要 cache，直接用当前步的 k
```

train 语义完全等价（没有增量解码需求），崩溃消失，**LLaMA(小) 的 train 优化线整个解锁**——后续的逐算子优化、指纹自检、双态重跑全部踩在这个修复上。

顺带的产出：这个案例成了 train 重入缺陷上报（问题四）的最小复现模板——毕竟，**能在模型侧一行复现的编译器交互缺陷，本身就是最好的上报材料**。

## 为什么经典解读是误导源

复盘时最值得记的是**排错路径的学费结构**：

- 六项 config 尝试 ≈ 两天，全部打在水漂上；
- 十变体排除 ≈ 3 小时，一发命中。

同样的信息，两种收集方式的成本差一个数量级。差异在哪？**config 尝试是在"报错指向的层"里继续找；变体排除是在"报错没指向的层"里做受控实验。** 经典解读的价值是省掉新手的学习成本，代价是把老手也锚定在同一个方向上。

锚定效应在排错里的破法，就是变体排除法的本质：**不解释报错，只改变系统，观察崩溃的边界**——崩溃在哪一刀消失，bug 就在哪一刀原来挡住的结构里。它比任何解读都可靠，因为它直接质询系统而不是质询文献。

## 方法论沉淀

1. **报错指向哪层，bug 不一定在哪层**——错误信息描述的是"在哪里崩溃"，不是"是谁的错"。compile 后崩溃 ≠ 编译器的错。
2. **模型特异性是最优先的线索**——同一个编译器，四个模型只有一个坏：先 diff 这个模型的独特结构，再怀疑公共基础设施。
3. **"推理用法混进 train 图"是 torch.compile 的一类新陷阱**——KV cache 写回、增量解码状态、`@torch.inference_mode` 的产物……推理时代的模型代码带着推理习惯，compile + train 的组合会把它们全部暴露。审一遍模型 forward 里的原地操作，性价比极高。
4. **变体排除法的成本结构碾压 config 猜测**——受控的"改一刀看崩溃"每次都产生信息，猜测式尝试每次只产生"又一个无效"。
5. **崩溃消失的最小改写 = 最小复现**——它同时是修复、上报材料和回归 UT 的种子。

---

*证据链：probe_train_{A,B,C,E,G_realrope,H1-H4}.json + test5_nanogpt_reentry.json（十变体全记录）。系列关联：[指纹库](https://mol9026.github.io/tech-blog/posts/npu-precision-fingerprints/)的 `single_ok_chain_bad` 是它的精度版表亲；[GEMM 指纹](https://mol9026.github.io/tech-blog/posts/gemm-fingerprint-alignment/)里的模型特异性线索同一时期。*
