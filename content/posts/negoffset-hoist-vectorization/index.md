---
title: "让负偏移不再降级：负偏移指针提升与双防线设计"
date: 2026-12-08
slug: negoffset-hoist-vectorization
draft: false
description: "负偏移 gather 病态（T5 279μs→30μs 同族）的双防线根治：provable nonnegative-clamp skip 先行 + 负偏移指针 hoist（全 lane 恒等的指针代数）。A5 实机抓到 prover 双盲真病态（helpers.ge 谓词 + BinOp 链），扩展后 UT 18/18、E2E 4/4。附上游漂移查重砍半 PR 的教训。"
tags: ["NPU", "triton", "编译器", "性能调优"]
categories: ["性能调优"]
summary: "编译器对含负偏移的 load 发不出向量化地址——只能保留 tl.maximum(clamp) 的标量降级路径，T5 上一个窗口 load 曾因此 279μs（向量形态 30μs）。本文讲双防线根治：第一道防线 provable clamp skip（把谓词喂给可证明性检查，可证非负的 clamp 直接删）；第二道负偏移指针 hoist——把 tl.load(ptr + (C + rest), m) 的常量负偏移提出去（p = ptr + C; tl.load(p + rest, m)），全 lane 恒等的指针代数，对严格检查非负偏移的后端也成立。A5 实机抓到 prover 双盲：谓词经 helpers.ge 调用发射（非 ast.Compare）且被比对象是 BinOp 链——扩展拼写识别 + 常量 shift 折叠。收尾讲上游漂移查重：提 PR 前 -S 关键符号查重发现 provable_clamp 主体已在上游，PR 从六 commit 砍到单 commit 674 行。"
---

> **TL;DR**：Triton 里 `tl.load(ptr + (C + rest), m)` 当 **C < 0**（负偏移，cat 负切片 / pad 窗口等结构产生）时，编译器无法静态证明地址非负——只能保留 `tl.maximum(..., 0)` 的 clamp 形态，标量路径降级。T5 上这类病态 load 曾 **279μs（向量形态 30μs，9.3×）**。根治是双防线：
>
> 1. **provable clamp skip**：谓词喂给可证明性检查——可证非负的 clamp 直接删除；
> 2. **负偏移指针 hoist**：把常量负偏移提出到指针本体——`p = ptr + C; tl.load(p + rest, m)`。**全 lane 恒等的指针代数**（每个 lane 的 `p` 都是同一个标量指针 + 各自纯 stride 项），偏移在语义上构造性非负，对"严格要求偏移非负"的后端也成立。
>
> A5 实机抓到 prover 双盲：谓词经 `helpers.ge(a,k)` 调用发射（不是 ast.Compare），被比 LHS 是 BinOp 链（`tmp0 = (-2)+x0`）——原 prover 两种形态都看不见。扩展：调用拼写识别 + Add/Sub 链折叠并携带常量 shift（`ge(axis+shift, k) ⇒ axis ≥ k−shift`）。
>
> 交付课：提 PR 前 `git log FETCH_HEAD -S "<关键符号>"` 查重——上游恰好合入了 provable_clamp 主体，port commit 整个丢弃，**PR 从 6 commits 砍到单 commit 674 行**（!51153）。

## 病态：负偏移为什么杀死向量化

向量化的前提是**地址表达可以被整条 SIMD 通道共享**。含负偏移的 load 长这样：

```python
tl.load(in_ptr0 + (-2 + x0 + 10*x1), mask)   # -2 是常量负偏移
```

`-2 + x0 + 10*x1` 这个 offset 表达式在 x0=0, x1=0 的 lane 上是负的——**地址可能越界**，哪怕 mask 会把这条 lane 屏蔽，部分后端的地址检查仍在 offset 层面严格执行。编译器的保守出路：给 offset 套 `tl.maximum(offset, 0)`（clamp 到非负）——mask 反正会屏蔽无效 lane，clamp 只是让地址合法。

代价：clamp 让 offset 表达式不再是一个纯仿射项——**向量化地址生成器拒绝它**，load 退化为逐 lane 的标量 gather。T5 的窗口 load 实测 279μs vs 向量形态 30μs。

上游对此有过第一道防线：provable nonnegative-clamp skip——把谓词喂给可证明性检查，数学上可证非负的 clamp 直接删除。但 A5 上它失灵了（下文），且它治标：**删掉 clamp 只是让 offset 回到仿射形态，"负偏移本身"仍然在场**。

## 第二道防线：指针 hoist

根治思路换了个层：**负偏移之所以是负的，是因为它被写在 offset（lane 相关的表达式）里——把它搬到指针（全 lane 共享的基址）里，负号就不需要任何证明**：

```python
# hoist 前：负偏移混在 lane 相关的 offset 里
tl.load(in_ptr0 + (-2 + x0 + 10*x1), mask)

# hoist 后：常量负偏移并入指针基址
p  = in_ptr0 + (-2)                # 全 lane 恒等的指针代数
tl.load(p + x0 + 10*x1, mask)      # offset 剩纯 stride 项——构造性非负
```

`x0 + 10*x1` 作为 offset 恒非负（stride 项），`p` 是每个 lane 都算出**同一个值**的标量指针——这不是"证明出来的非负"，是**构造出来的非负**。对那些在地址检查上比上游更严格的后端（要求 offset 表达式本身非负），这个形态也直接成立——零后端假设。

两道防线的**交互次序**是设计好的：clamp skip 先行——可证非负的 clamp 被删，剩下带 `tl.maximum` 的行对 hoist 展平器是"不透明项"（maximum 挡住常量折叠），**自拒绝参与 hoist**——两条防线互不干扰、各管一段：能证明的走 skip，证不了的走 hoist，两者都覆盖不到的维持 clamp（保正确性）。

## A5 实机：prover 为什么双盲

第一道防线在 A5 上失灵——谓词明明成立，prover 却返回 unproven，clamp 保留，标量降级依旧。实机取证发现 prover 对 A5 发出的谓词**两种形态都看不见**：

1. **谓词的发射形态**：A5 后端不直接发 `ast.Compare`（`tmp0 >= k` 的 AST 节点），而是经 helper 调用发射——`npu_triton_helpers.ge(a, k)`。prover 只认 ast.Compare，对函数调用形式的谓词**结构性失明**；
2. **被比对象的形态**：LHS 不是干净的索引变量，是 BinOp 链——`tmp0 = (-2) + x0`，prover 拿到的比较对象是一个中间赋值，常量 shift 信息在赋值链里。

两个盲区叠加：谓词在（以 helper 调用的形式），被比对象也在（以 BinOp 链的形式），prover 双盲 → provable_unproven → clamp 保留 → 病态。扩展两步：`helpers.ge/lt` 调用拼写识别 + Add/Sub 链折叠并**携带常量 shift**（`ge(axis+shift, k) ⇒ axis ≥ k−shift`，shift 是常量时判断语义完整可传递）。

修复后的验证闭环（A5 实机）：纯 UT hoist 12/12 + prover 18/18；E2E 4/4（correctness / no-clamp / hoisted-form / clamp-on 往返）；ropevec 守卫 PASS（防[融合分组回归](https://mol9026.github.io/tech-blog/posts/validation-trust-failures/)的既有探针）。pad 探针抓到生成码的真实变化：病态 `tl.maximum((-2)+x0+10*x1, 0)` → `_nho_ptr0 = in_ptr0 + -2; tl.load(_nho_ptr0 + x0 + 10*x1, ...)`。

**元教训**：静态分析工具（prover/validator/展开器）的单元测试都用**标准形态**喂——真实后端的 IR 发射形态变了，工具就静默失明。**编译器基础设施的 UT 要用"各家后端实际发射的形态"做参数化**，不能用规范形态。

## 触发形的意外：cat 不触发，pad 才触发

一个反直觉的取证结论：当初立案的 cat-neg 用例（负切片 cat）在当前融合分组下**根本没有图内负偏移 site**——cat 走了 extern 算子，负偏移在图外。真正的触发形是 **constant_pad_nd 窗口**（原发形式），T5/yolov3 的病态同族都是它。

这条线索的价值在回归测试的设计上：**UT 的触发形必须是真实负载的触发形**，否则 UT 全绿、线上照病（又见[验证失效三型](https://mol9026.github.io/tech-blog/posts/validation-trust-failures/)的"覆盖不足"）。clamp-on 的往返用例还特意用 pad 触发形重写，就是为了保证两道防线在真形态上被同时检验。

## 交付课：上游漂移查重，PR 砍半

分支基于旧 master 开出，做完 6 个 commit 准备提 PR——**提 PR 前 `git log FETCH_HEAD --oneline -S "provable_clamp"` 查重**，发现上游恰好已合入同款机制（142dc619f）。

处置：port commit 整个丢弃（上游版本更完整，含 provable_clamp 语义），保留我们的 hoist + prover 扩展，rebase 到新 master——**单 commit，674 行**（核心逻辑 146 行 + 新模块/UT 528 行），一次通过无冲突（!51153）。

三条引申：
- **-S 查重（按关键符号搜提交历史）应该成为长周期分支提 PR 的固定动作**——上游漂移不只造成冲突，更常造成"重复实现"；
- 查重发现上游已有实现时，**丢弃自己的、适配上游的**——维护两套等价机制的长期成本远高于重做的短期成本；
- 砍掉的部分不是白做——port 过程中对 provable_clamp 语义的完整理解，恰好是 prover 扩展（shift 折叠）的设计输入。

## 方法论沉淀

1. **构造性优于证明性**：把危险量从"lane 相关表达式"搬到"全 lane 恒等的位置"（offset→指针），负号从"要证明"变成"不存在"——任何严格的下游检查都直接成立。
2. **双防线要设计交互次序**：skip 管可证明的，hoist 管证不了的，maximum 作为不透明项自拒绝——覆盖互补、互不误伤。
3. **基础设施 UT 要参数化到各后端的真实发射形态**——规范形态喂出来的全绿，在真实后端上是失明。
4. **UT 触发形 = 真实负载触发形**——cat 不触发 pad 才触发的取证，决定回归用例的写法。
5. **长周期分支提 PR 前必做 -S 查重**——重复实现是长周期开发最隐蔽的浪费。
6. **被上游覆盖的部分不是白做**——实现过程的理解会转成相邻问题的设计输入。

---

*载体 PR：!51153（单 commit 674 行，A2 回归待做）。病态家族的首次记录见[指纹库](https://mol9026.github.io/tech-blog/posts/npu-precision-fingerprints/)的时代（T5 tile-contract 注记）；"健康是副产品"的 rope 案例是本篇的回归防护背景。*
