---
title: "布局协商缺口：拷贝是谁插的？——llava slice_backward 族解剖"
date: 2026-12-16
slug: layout-negotiation-gap
draft: false
description: "llava train 22% 时间在纯拷贝。解剖结论：MatMulV3 adapter 原生吃 strided 输入（零拷贝实证）→拷贝 100% 是 inductor require_stride 主动插入；triton 模板在 950 上慢 22×（tl.dot 走向量核非 cube）；修复点在 op-plugin 布局协商层。四条捷径全部否证的完整记录。"
tags: ["NPU", "Ascend", "torch.compile", "性能调优", "布局"]
categories: ["性能调优"]
summary: "llava train 的 kernel census 里，纯拷贝 extern 占 22%（27.2ms/step：Transpose_10006 单项 16.7ms×675）+ 融合 slice_backward 族 19.6%——约四成时间在搬数据。解剖四问的答案：①拷贝是 inductor 的 require_stride 布局协商主动插入的（adapter 层实证：x.t() 直接进 aten.mm 零拷贝、84μs 与连续持平）；②最小复现 mm(x.t(),g).t() 单段即触发 in-place t_ 转置（8.8μs@2048×4096，llava 是 131M 元素放大版）；③triton mm 模板路线判死——950DT 上 tl.dot 走向量核非 Cube，最优模板慢 extern 22×；④修复点在 op-plugin 的 matmul 布局矩阵（col-major A ✅ / col-major B ❌），换序 mm(g^T,x) 数学恒等、inductor 单侧不可修。四条捷径（decomposition 补丁/post_grad 换序/pre_fusion pass/KEEP_OUTPUT_STRIDE）全部否证，各有死因。用例 PR !51758 把证据链整体移交。"
---

> **TL;DR**：llava train 的 kernel census：**纯拷贝 extern 22%**（27.2ms/step）+ 融合 slice_backward 族 19.6%——四成时间在搬数据，其中 `Transpose_10006`（grad-weight 转置拷贝）单项 16.7ms × 675 次/step。解剖四问：
>
> 1. **拷贝是谁插的？**——不是硬件、不是算子库：**adapter 实证 MatMulV3 原生消费 strided/转置输入**（`x.t()` 直接进 aten.mm，零拷贝，84μs 与连续持平）；拷贝 100% 是 **inductor 的 require_stride 布局协商主动插入**；
> 2. **最小复现？**——`mm(x.t(), g).t()` **单段即触发** in-place `t_` 转置（8.8μs@[2048,4096]；llava 是 131M 元素 × 225 次/step 的放大版）；
> 3. **绕开的路？**——triton mm 模板判死：950DT 上 tl.dot 走**向量核**（非 Cube），最优模板慢 extern MatMulV3 **~22×**——模板路线无竞争力；
> 4. **修复点归谁？**——op-plugin（华为侧）matmul 布局矩阵：col-major A ✅ / **col-major B ❌**；换序 `mm(g^T,x)` 数学恒等（(x^T@g)^T = g^T@x，MAXDIFF=0.0）但 adapter 不支持 col-major B——**inductor 单侧不可修**。
>
> 四条捷径全部否证（每条有死因），证据链整体移交（用例 PR !51758，关联上游布局协商 RFC #6845）。

## 案情：四成时间在搬数据

llava train 的 census（L1，compile_train）：

| 族 | 时间 | 占比 | 成分 |
|---|---|---|---|
| extern 拷贝族 | 27.2ms/step | **22%** | `Transpose_10006` 16.7ms×675（grad-weight 转置拷贝）、`t_6/t_9` 7.9ms、ConcatD、AsStrided |
| 融合 slice_backward 族 | 24.3ms/step | 19.6% | `triton_unk_fused__to_copy_add_cat_clone_mul_neg_slice_slice_backward_*`（2M 元素、负偏移 `(-64)+x0` + clamp） |
| matmul | 62ms | 50.2% | 3 个 MatMulV3 extern |

反向 IR 实锤：540 节点中 **186 个纯拷贝**（1 load + 1 store、stride 交换），环绕 73 个 matmul_backward。**拷贝不是计算的一部分，是布局协商的摩擦力**——问题从「llava 慢」变成「谁在插拷贝、为什么」。

## 第一问：拷贝是谁插的

三路实证把嫌疑逐层剥离：

**adapter 层（L3 probe）**：`x[::2]` strided 行、`x.t()` 转置 view 直接进 aten.mm——**只下发 MatMulV3，零 Transpose/Contiguous 算子**，84μs 与连续输入持平。3D 切片仅加 5.6μs 的 Slice（view 层）。**结论：950DT 的硬件 + adapter 原生零拷贝消费 strided 输入。**

**compiler 层**：拷贝的插入点全部在 inductor 的调度决策——`require_stride`（extern mm 输入的连续性要求）触发 clone-contract 折叠 / materialize，转置拷贝由此而来。

**最小复现（L2/L20）**：干净的触发形态比想象的小得多——

```python
mm(x.t(), g).t()      # 单段即触发：mm 输出 [4096,32000] 行主
                       # → reinterpret 成 [32000,4096] col-major view
                       # → in-place t_ 转置（131M 元素 × 225 次/step 的 llava 版本）
```

**结论：拷贝 100% 是 inductor 侧布局协商主动插入的——硬件和算子库都能免费用 strided，是编译器不敢用。**

## 第三问：绕开的路为什么是死的

「inductor 插了拷贝」的第一直觉是绕过 inductor——用 triton mm 模板直接吃 strided 输入（模板无 require_stride）。实测判死（L4）：

| 形状 | extern MatMulV3 | 最优 triton 模板 | 倍数 |
|---|---|---|---|
| mm(4096×4096, 4096×4096) bf16 | 0.324ms | 7.07ms | **~22×** |
| grad-weight mm(1792×4096, 4096×4096) | 0.147ms | 3.46ms | ~24× |

死因在硬件层：**950DT 上 `tl.dot` 走向量核，不进 Cube 单元**——GEMM 的主战场根本不同。模板路线在 950 无竞争力（A5 系列早前在 A2 上的 tl.dot 成绩不能外推）。

顺带一个环境坑：模板参战的前提是 `is_big_gpu` 覆写——site-packages 版 heuristics 无此覆写，"Not enough SMs" 门直接挡死模板参战；PYTHONPATH 必须 shadow 到含覆写的分支树。**判死结论必须建立在「门已打开」的前提上**，否则测的是门而不是模板。

## 第四问：修复点归谁

根因链条完整版：

```text
grad_W = x^T @ g
  → mm 输出 [4096, 32000] 行主（aclnn out 布局固定）
  → reinterpret 成 [32000, 4096] col-major view（shape 语义所需）
  → in-place t_ 转置 131M 元素 × 225 次/step（把 col-major view 变回行主）
  → buf2 转置后流向下一段（多段图，段边界契约要求行主）
```

数学上存在恒等的换序：`(x^T @ g)^T = g^T @ x`——算 `mm(g^T, x)` 直接输出行主，转置消失（L14 数值验证 **MAXDIFF=0.0、cos=1.0**）。卡点在 adapter 的布局矩阵：**col-major A 支持 ✅ / col-major B 支持 ❌**——换序后的 B 侧（g^T）正是 col-major。这是 **op-plugin（华为侧）matmul 实现级的改动**，inductor 单侧不可修。

## 四条捷径的死因（否证表）

修复点在上游另一侧，但「我们这边能不能绕」的直觉值得系统否证——每条都有实验记录：

| 捷径 | 实验 | 死因 |
|---|---|---|
| decomposition 补 `.contiguous()` 改写 | L7 小例 cos=1.0 有效；L8b llava wall **零变化** | 2D×2D 原生分支本来无拷贝——**补在了病灶不在的地方** |
| post_grad fx pass 换序 | L13/L13b pattern 无匹配 | collective 在 post_grad 阶段**还未分解**；分解发生在 inductor GraphLowering 内部——**下钩子的层不对** |
| `_pre_fusion_custom_pass` | L16 收到 SchedulerNode 列表 | 这个 hook 的输入不是 fx graph，PatternMatcherPass 不适用——**接口误认** |
| `KEEP_OUTPUT_STRIDE=0` | L17 c=110.98 比 baseline 100.06 更差 | 转置不是 output-boundary 契约——**假设错了** |

否证表的元价值：**四条捷径对应四种「直觉修复」的典型失败模式**——补错位置 / 层次不对 / 接口误认 / 假设错误。修复实验的半数时间花在否证上不是浪费：**否证把「inductor 单侧不可修」从猜测变成了有记录的结论**，这正是移交材料的分量。

## 移交：用例 PR 的构造

证据链的移交载体是一个**用例 PR**（!51758）而非修复 PR——修复在 op-plugin 侧，我们能交付的是让那边能快速上手的完整材料：

```text
test/inductor_issue_repro/
├── README.md      根因链 + 否证表 + 修复建议（A 换序 / B transposed-out）
└── test_llava_matmul_transposed_output.py   4 用例：
    布局矩阵（col-major B 不支持）/ 最小复现 / 换序数值等价 / decomp 记录断言
```

UT 里三个坑（都是写用例时踩的）：mini 模块的 matmul 方向写反（`w.t()` 的语义惯性）；**单段 autograd 形态不触发转置**（必须用 `mm.t()` 直接形态）；profile 断言键名带 `_fused_t_` 前缀。最小复现选 `mm(x.t(), g).t()`（8.8μs 可观测）而非 autograd 场景——**用例的触发形态越干净，归属方的复现成本越低**。

PR 的去向也有讲究：挂上游母 RFC（#6845「非连续输入的输出布局实现」——正是本问题的域），`Fixes` 关联让 needs-issue 标签消解、评审自动路由到对的 owner。

## 方法论沉淀

1. **「慢」先解剖成「谁插的」**——22% 拷贝的直接反应是「硬件不行」，三路 probe 下来是编译器不敢用硬件已有的能力。测 adapter 的能力边界（喂 strided 看接不接）是布局类问题的第一实验。
2. **模板/绕行路线的判死要有前提控制**——先确认参战门已打开（is_big_gpu 覆写），再测模板本身；否则判死的是门不是路。
3. **否证实验与修复实验同权重入档**——四条捷径的死因（补错位置/层次不对/接口误认/假设错误）是可复用的失败模式分类。
4. **恒等改写先验证数值再验证支持**——换序的数学恒等（MAXDIFF=0.0）是提案资格，adapter 布局矩阵才是可行性；两个都绿才谈实现。
5. **跨层缺口的移交物 = 用例 + 否证表 + 修复建议**——把「我们这边全试过了、卡在你这边这一格」的证据链打包；归属方接手成本每降一分，合入概率涨一分。
6. **根因链画到「谁的代码」为止**——从 kernel 名单到 IR 到 adapter probe 到布局矩阵，链条最后一环落在 op-plugin 的 col-major B——解剖的终点是归属清晰，不是结论漂亮。

---

*用例 PR：!51758（关联 RFC #6845）。系列关联：[四模型收官](https://mol9026.github.io/tech-blog/posts/four-models-beat-gpu/)（llava train 0.95x 的缺口当年只有猜测，本文完成解剖）、[上游 UT 四层](https://mol9026.github.io/tech-blog/posts/upstream-ut-adaptation/)（tl.dot 能力的先验结论在 950 上被推翻——平台前提必须重测）、[五模型部署配方](https://mol9026.github.io/tech-blog/posts/five-model-deployment-recipe/)（llava 缺口=已解剖已移交）。*
