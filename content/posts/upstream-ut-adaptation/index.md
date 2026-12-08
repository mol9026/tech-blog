---
title: "50 个失败用例背后：接住上游测试套件的四层根因链"
date: 2026-12-08
slug: upstream-ut-adaptation
draft: false
description: "issue #5453 组 6 上游 matmul UT 适配：50 用例 fail 24+err 12 → 0+0。四层根因链（接口错位/设备硬编码/上游真 bug/白名单缺失），外加 2.14 无条件分解 mm 的架构级发现——NPU 上 triton mm 模板从未生效过。"
tags: ["NPU", "测试", "torch.compile", "上游协作", "triton"]
categories: ["精度排查"]
summary: "跑上游 issue #5453 的 matmul 测试套件，50 个用例里 fail 24 + error 12——不是写错了，是 torch 2.14 与 NPU fork 之间隔着一串接口错位、设备硬编码和上游真 bug。本文拆解四层根因链：strict_sum 接口错位、decompose 设备白名单硬编码、decompose_addmm 丢弃 alpha/beta 的数值错误（38% 相对误差）、native matmul 三层阻断——以及一个架构级发现：torch 2.14 在非 CPU 设备无条件分解 aten.mm，意味着 NPU 上的 fork tuned_mm 和全部 triton mm 模板从未生效过。收尾讲三个上游协作的常态：UT 适配层与 PR 分离、初版被卡死 backward 后 flag-gate 化、自己的修复被上游等价覆盖后体面关闭。"
---

> **TL;DR**：接上游 issue #5453 组 6 的 matmul 测试套件（test_decompose_mem_bound_mm / test_native_matmul / test_pad_mm / test_mmdecomp），首次跑通的结果是 **fail 24 + err 12（50 用例）**。逐层拆下来是四类根因、四个修复 PR，最终 **0 fail + 0 err**（双平台复验）：
> 1. **接口错位**：上游 `sum_` lowering 传 `strict_sum=`，fork 的 `make_reduction` 没这个参——一次性贡献了 61 个 error 的大头；
> 2. **设备硬编码**：`should_decompose_mm/bmm` 白名单写死 cuda/xpu/cpu，NPU 全部落空——decompose 计数恒 0；
> 3. **上游真 bug**：torch 2.14 `decompose_addmm` 的 repl **丢弃 alpha/beta**——`addmm(alpha=2)` 数值错 38%，这不只打 NPU；
> 4. **架构级发现**：2.14 在非 CPU 设备**无条件分解 `aten.mm`** → NPU 上 fork 的 `tuned_mm` 与全部 triton mm 模板**从未生效过**（挂了 alpha/beta 数值错）——（重述见第 3 层）
>
> 加一段 tl.dot 二期反转：原以为要给 NPU 写 `NPUTritonKernelOverrides.dot`，实际**不需要**——真因是 fork slot 布局 [R,Y,X] 与上游假设 [Y,X,R] 不一致 + fork heuristics 不发 YBLOCK + **grid 必须用 fork 的 cached_autotune**（用上游版会静默丢 y 行，cos≈0.5）。
>
> 三个上游协作常态：UT 环境适配层不进编译器 PR；「摘 decomp 表」初版直接卡死 backward，被迫 flag-gate 化；自己的修复被上游等价实现覆盖后关闭——这是好的结局。

## 为什么接上游 UT

动机很实际：fork 的编译器改了这么久（persistent 解禁、dispatch 门控、native matmul 接线），一直缺一把上游标尺——**上游 test 套件是 torch inductor 团队对自家行为的契约文档**，跑通它等于：① fork 与上游语义的对账表；② 未来上游改动回归时的探针；③ 修 fork bug 时「上游预期行为是什么」的权威依据。

issue #5453 组 6 给了五个 UT 文件。首次运行（A5 容器，torch 2.14 + fork master）：

| UT 文件 | 用例 | 首跑 |
|---|---|---|
| test_decompose_mem_bound_mm.py | 50 | **fail 24 + err 12** |
| test_native_matmul.py | 66 | fail 20 + err 39 |
| test_pad_mm.py / test_pad_mm_utils.py / test_mmdecomp.py | — | 随主链修复 |

先说两个前置坑（不属于根因链，但挡住了所有人）：**SVE 头编译炸**（UT 走 cpp_wrapper/AOTI 时生成 CPU fallback C++ 核，撞 `ATen/cpu/vec/sve/*` 头，容器 g++12 无 SVE ACLE——曾致 61 err 全军覆没）和 **g++<13 拒 armv9 march**。前者解法是 UT 适配层三件套（`ATEN_CPU_CAPABILITY=DEFAULT` + `pick_vec_isa=invalid_vec_isa` + `precompile_headers=False`），后者做成 aarch64 march 降级 PR。**环境层适配不进编译器 PR**——官方 CI 有 SVE 工具链，这是 NPU 容器的环境问题，混进去会污染评审。

## 四层根因链

### 层 1：接口错位——strict_sum 透传

上游 `sum_` lowering 已经开始传 `strict_sum=` 关键字，fork 的 `make_reduction` 没有这个参数 → **TypeError**。这是 61 个 error 的最大单一来源。修法最小：fork `make_reduction(..., *, strict_sum=False)` 透传给 `Reduction.create`。

**这类问题的判别特征**：错误是 TypeError/签名类，且堆栈落在 fork 与上游的接口函数上——**fork 是上游的影子，上游每动一次接口，影子就薄一层**。修复 PR 后来被上游覆盖关闭（见文末），恰好印证了这类「追接口」的修复生命周期最短。

### 层 2：设备硬编码——白名单里没有 NPU

`should_decompose_mm/bmm` 的设备判定写死 `("cuda", "xpu", "cpu")`——NPU 不在名单里，**decompose pass 在 NPU 上恒不触发**，相关计数恒 0，15 个 fail 的直接来源。

修法 `decompose_mm_npu.py`：NPU 占位 cuda 槽位 + backport 上游 `bmm_skip_dynamic_shape_dim_check`（torch 2.14 还没有该分支，UT 期望 flag 开启时的行为——又是一处上游/fork 的版本差）。

**判别特征**：功能「静默不触发」而非报错——计数器恒 0、分支恒 false。这类缺陷没有异常可抓，**只能靠 UT 的断言失败倒推**，这正是上游 UT 的价值：它契约了「decompose 应该发生」，NPU 不发生就是 fail。

### 层 3：上游真 bug——alpha/beta 被丢弃

拆 test_mmdecomp 时遇到一个扎眼的失败：`addmm(alpha=2)` 数值错 **38%**。追进 torch 2.14 源码：`decompose_addmm` 的替换表达式**没有带上 alpha/beta**——分解后两个标量参数被静默丢弃。

这个 bug 不只打 NPU：**任何走 decompose_addmm 路径且 alpha/beta 非中性的场景都会错**。上游后来用自己的方式修了（pattern 带上 scalars）。fork 侧的防护是 scalar 门控：alpha/beta 非中性（≠1）时不分解——宁可放弃这条路径的优化，不放数值错误过去。

**这个案例的元教训**：UT 适配过程中抓到的最大一条鱼不是 fork 的 bug，是**上游的**。「跑上游 UT」这个动作的隐性收益经常被低估——它是上游最密集的真 bug 猎场，因为上游测试覆盖的边角路径（alpha/beta 非中性、动态 shape skip、strict_sum 透传）恰恰是 fork 日常负载不会走的。

### 层 4：架构级发现——mm 从来没被 triton 编译过

native matmul 的 66 用例 fail 20 + err 39，挖出三层阻断，其中第 2 层是全程最大的意外：

1. `use_native_matmul` 设备白名单 `("cuda", "xpu")` **无 npu** → 门恒关；
2. **torch 2.14 `decomposition.py:507` 在非 CPU 设备无条件分解 `aten.mm`**（源码注释原话："Non-CPU/MPS: always decompose"）→ mm 在进入 fork 的 `tuned_mm` 之前就被分解掉了——**NPU 上 fork 精心维护的 tuned_mm 和全部 triton mm 模板，自 2.14 起从未生效过**；
3. NPU 的 tl.dot codegen 缺口（→ Route A，见下节）。

第 2 层的量级值得单独说：这不是「某功能没接上」，是**一条主路径的静默旁路**——性能调优一直在优化一个没被走进的门。发现方式又回到层 2 的判别特征：UT 契约「native matmul 应该被调用」，计数器恒 0。

修法横跨三个 PR（!50943 decompose 设备泛化、!50944 白名单 + decomp 表摘除 + tuned_mm backport、!50945 march 兼容），其中 decomp 表摘除还踩了一次大坑，值得单独记（见「初版之死」）。

## 初版之死：一次卡死 backward 的教训

decomp 表摘除的第一版是**无条件摘**——把 mm/bmm 从分解表里删掉就完了。结果：**25 分钟无输出，定性为 backward 卡死**。

机制：aot-autograd 的 `bmm_grad` 依赖分解表里的 mm 分解存在——摘掉后反向图在某个点上等一个永远不会出现的节点。**一个看似纯前向的改动，被反向链路反向依赖**。

修正：摘除动作必须 **flag-gated**（`triton.native_matmul=True` 才摘）。这次失败的成本是 25 分钟和一次 force-push，但它沉淀了一条比 PR 本身值钱的规则：**动编译器全局表（decomp/lowering/pattern）之前，先 grep 反向链路对这个表的依赖**——forward 视角的风险评估对 backward 不成立。

## Route A 反转：tl.dot 不需要 override

!50944 的 PR body 原本判断「NPU 自定义块体系（Y0BLOCK/X1BLOCK split-axis）不满足上游 dot 的 3D dense 假设，需要写 `NPUTritonKernelOverrides.dot`」——二期开工前做了先验实验：**triton-ascend 3.6.0 的 tl.dot 在 6 种 tile（16~64）上全过、cos=1.0**。tl.dot 本身没问题，需要写的 override 不存在。

真正缺的三件（都在 fork 的接线上）：

1. **slot 布局**：fork linearize 对 (y,x,r) kernel 的 tile slot 是声明序 **[R,Y,X]**，上游 dot 的 operand prep 和 store 切片假设 **[Y,X,R]**——slot 错序时 store 指针环境与 value 环境错位，报 "Expected pointer argument"。修法：dot kernel 强制重排 [y,x,r]；
2. **heuristics 不发 YBLOCK**：fork 的 `reduction()/persistent_reduction()` 没有上游 native 分支 → 所有配置 YBLOCK=None → constexpr 守卫炸。修法：native 分支直接用上游 config 家族（tile ≥16）按 size_hints 截断；
3. **最阴的一个——grid 静默丢 y tiles**：native 分支若从**上游** `triton_heuristics` import `cached_autotune`，返回的是上游 Autotuner，其 launcher grid 不带 fork 的 dispatch recipe → **多 tile 输出静默丢 y 行**（512 行只写 128 行，cos≈0.5——**不报错，就是答案少了 3/4**）。必须用 fork 的 `cached_autotune`。

第 3 项是本篇最想留下的教训：**fork 与上游的同名设施（Autotuner/heuristics/codegen）是配套的，交叉 import 会造出「各自都正确、组合即错」的静默缺陷**——它不炸，它只是悄悄少算。这类缺陷唯一的抓法是「输出完整性断言」（全行写满 + cos 对照），任何「跑通了」级别的验证都不够。

## 收官三个「上游协作的常态」

### 常态一：适配层与修复层分离

UT 适配包（SVE 屏障、march 降级、npu_shim）**不进编译器 PR**——官方 CI 没有 NPU 容器的环境病，混进去评审者无法验证。分离后评审面干净：编译器 PR 看逻辑，环境问题进文档/脚本。

### 常态二：修复会经历「初版 → 卡死 → gated」的循环

decomp 摘除的初版之死不是偶然——**改全局行为的修复，第一次几乎总是过度激进的**。提前接受这一点，把 flag-gate 作为初版默认形态（默认 off），既保真了实验能力（A/B 对照），又不把未验证的路径暴露给默认流量。

### 常态三：被上游覆盖是胜利，不是失败

!50942（strict_sum 透传）提出去第二天，上游 master 推进了 `compat_wrap_make_reduction`（strict_sum<2.15 / strict_reduction≥2.15 双版本兼容）——与我们的修复等价，PR 关闭。

这值得展开一句：**追上游接口的修复，生命周期天生最短；它关闭的方式，是它价值的度量**。被上游等价覆盖 = fork 不再需要这个补丁 = 上游和 fork 对齐了——这是接上游 UT 的目的本身。真正该担心的关闭理由只有一种：评审者发现方案错。

## 方法论沉淀

1. **上游 UT 是契约文档**——「应该发生而没发生」（计数恒 0、分支恒 false）这类静默缺陷，只有契约式测试能抓。fork 维护者定期跑上游 UT 的性价比被严重低估。
2. **UT 适配的失败先分层**：环境层（SVE/march）→ 接口层（签名/透传）→ 语义层（行为/数值）——每层修法与归属不同，混着修会污染评审。
3. **动全局表先 grep 反向依赖**——decomp/lowering/pattern 表的消费者包括 backward 链路，forward 视角的风险评估不完整。
4. **数值 bug 抓小放大**：`addmm(alpha=2)` 一个用例揪出上游 38% 数值错误——非中性标量是分解类代码的经典盲区，UT 里值得主动喂。
5. **fork 与上游的同名设施交叉 import = 静默缺陷温床**——「跑通」不够，输出完整性断言（全行写满 + cos）才够。
6. **改判断前做最小先验**——tl.dot 的 6-tile 先验实验把一个不存在的 PR（override）扼杀在立项阶段，省下的何止一周。
7. **被上游等价覆盖的 PR 是对齐的里程碑**——关闭方式是修复价值的度量。

---

*载体 PR：!50942（被上游覆盖关闭）、!50943、!50944（含 Route A 二期）、!50945；上游真 bug 由上游自修（decompose_addmm scalars）。系列前篇：[641× 歼灭战](https://mol9026.github.io/tech-blog/posts/a5-culprit-kernel-641x/)、[双层根因](https://mol9026.github.io/tech-blog/posts/dual-root-cause-vendor-bug/)、[验证失效三型](https://mol9026.github.io/tech-blog/posts/validation-trust-failures/)。*
