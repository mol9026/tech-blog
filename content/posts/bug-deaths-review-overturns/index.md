---
title: "两个真 bug 的死法：评审翻案与死开关"
date: 2026-12-16
slug: bug-deaths-review-overturns
draft: false
description: "15 PR 审计揪出的真 bug 全记录：relu 融成 GELU、alpha/beta 丢弃、多消费者 erase 崩溃、manual-knob 死开关（knob 恒 False 只有 auto 能选中）、47232 相邻守卫被评审翻案（自己声称的『实机全绿』不成立）。"
tags: ["NPU", "编译器", "代码评审", "调试", "上游协作"]
categories: ["精度排查"]
summary: "15 个 open PR 的全量审计揪出四个真 bug，加上一次评审翻案，构成一份完整的『自 bug 图鉴』：①relu_ 融成 GELU（in-place 后缀漏了 use_gelu 判定）②alpha/beta 丢弃（非中性标量被静默忽略）③多消费者 erase 崩溃（单用户假设未守卫）④manual-knob 死开关——auto 重构丢了 manual 分支的 terminal return，knob 恒 False，只有 auto 路由能选中 persistent，恒真断言修正后的 knob-on 对照实验在 A5 实机抓到；⑤47232 相邻守卫 b-a!=1 应为 abs——评审正确，自己声称的『实机 UT 全绿』不成立（部署副本根本没含被测代码）。五条死法各有教学价值：in-place 变体、标量语义、生命周期假设、重构丢失分支、方向敏感判断。"
---

> **TL;DR**：15 个 open PR 的全量审计（评审意见逐条核验 + A5 实机回归）揪出**四个真 bug**，加上一次**评审翻案**，构成一份完整的「自 bug 图鉴」：
>
> 1. **relu 融成 GELU**（!50533）：`relu_` 的 in-place 后缀让 `use_gelu` 判定漏判——融合 pass 把 relu 错融成 GELU，数值全错；
> 2. **alpha/beta 丢弃**（!50533）：addmm 融合时非中性标量被静默忽略——`addmm(alpha=2)` 错 38%；
> 3. **多消费者 erase 崩溃**（!50533）：融合 erase 中间节点的假设是「单用户」，多消费者图直接崩；
> 4. **manual-knob 死开关**（!51075，最有价值）：auto-routing 重构**丢了 manual 分支的 terminal `return True`**——`persistent_reduction_enable=True` 恒 False，**只有 auto 形状路由能选中 persistent**。恒真断言修正后的 knob-on 对照实验在 A5 实机抓到；
> 5. **47232 评审翻案**：相邻守卫写的 `b - a != 1`，评审指出应为 `abs(b - a) != 1`——**评审正确**：行主序下合法相邻对是 b-a=-1，带符号守卫把合法合并全杀。而自己此前声称的「实机 UT 全绿」不成立——**部署副本根本没含被测代码**。
>
> 五条死法各有教学价值：in-place 变体、标量语义、生命周期假设、重构丢失分支、方向敏感判断。以及一个元教训：**「实机跑过全绿」的声称，先复核部署副本是否真含被测代码。**

## 背景：审计为什么能揪出真 bug

15 个 PR 各自都有 UT、各自都跑过实机——按说 bug 该在提 PR 前死掉。审计（评审意见逐条核验 + A5 实机回归 + 互相对照）能再揪出五个，靠的不是新测试，是**三种视角的交叉**：评审者视角（读代码不看故事）、对照实验视角（knob-on vs knob-off 的真实差异）、以及**断言强度视角**（恒真断言等于没断言）。逐条拆。

## 死法一：in-place 后缀的语义盲区

!50533（addmm+activation epilogue 融合）的人工评审揪出第一个：`relu_`（in-place 版本）被融成了 **GELU**。

机理：pass 判断「激活是什么」用 `use_gelu` 判定，而判定逻辑在两个变体间没有对齐——`relu`（out-of-place）走对了分支，`relu_`（in-place）的节点结构不同（in-place 在 IR 里是不同的 node 语义），判定漏判，**走错融合模板**。数值结果全错但不会崩——编译器 bug 的经典死法之一是「安静地算错」。

**教训**：融合 pass 对激活函数的分类，必须在**所有变体拼写**（`relu/relu_/gelu/gelu_`）上过一遍——in-place 后缀在 IR 层不是语法糖，是不同的节点。

## 死法二：标量被静默丢弃

同一个 PR 的第二个：`addmm(alpha=2)` 融合后错 38%——**alpha/beta 标量在融合表达式里被静默丢弃**（等价于按 1 处理）。

这与[UT 战役](https://mol9026.github.io/tech-blog/posts/upstream-ut-adaptation/)里上游 `decompose_addmm` 丢 alpha/beta 的 bug 同族——两个独立实现犯了同一个错，说明**标量参数在「组合表达式改写」里是系统性盲区**：改写时注意力在 tensor 操作的结构上，标量被当成背景。修复：非中性标量（≠1）拒绝融合——宁可放弃优化机会，不放数值错误过门（上游后来 pattern 带上 scalars，fork 侧门控保留作防护）。

## 死法三：生命周期假设

第三个：融合 pass 会 erase 掉被替换的中间节点——但 erase 的安全性假设是「中间节点只有一个消费者」。多消费者图上，erase 掉一个还有别人引用的节点，**编译期直接崩**。

**教训**：任何「替换/删除」类 pass，先数引用再动手——「这个中间结果只被我喂的这条链用」是图优化里最容易想当然的假设。

## 死法四：死开关——重构丢掉一个 return

最有价值的一个。!51075（auto-routing 重构）之后，manual knob `persistent_reduction_enable=True` **静默失效**：重写路由分支时，manual 分支的 terminal `return True` 被丢——控制流落到后面的 auto 判定，auto 形状门不满足时返回 False。**knob 恒 False，只有 auto 路由能选中 persistent。**

它为什么能活到审计期？三层掩护：

1. **恒真断言**——原有的「manual knob 下必须走 persistent」断言在重构后被改成了恒真形式（怎么写都过），保护网先失效；
2. **auto 路由覆盖了主要场景**——团队日常跑的都是 auto ON 姿态，manual 路径没人走；
3. **部署无关性**——manual 失效不影响任何现有实验数字（大家都在 auto 姿态上）。

抓它的方式值得记：审计做 **knob-on 对照实验**（manual knob on vs off 各跑一遍 UT，断言生成的 kernel 形态不同）——恒真断言修正后，knob-on 组在 A5 实机抓到「生成的还是 auto 形态」。**「开关」的 UT 必须断言两个状态各自的行为差异，只断言「开了不崩」的开关 UT 是装饰品。**

修复（terminal return 恢复 + 恒真断言修正）后 cherry-pick 到相关母 PR。它还有个下游教训：**部署姿态结论（auto ON/manual OFF）在此期间发表过——manual 死开关意味着当时所有引用 manual 姿态的文档都是空话**，文档里的配置项要定期验证「它真的存在」。

## 死法五：评审翻案——方向敏感的判断

!47232（`can_merge_dims` 相邻轴守卫，[两行实锤](https://mol9026.github.io/tech-blog/posts/two-line-discriminating-experiment/)的修复）在评审期被翻案：守卫写的 `b - a != 1`（拒绝不相邻），评审指出**应为 `abs(b - a) != 1`**——

机理：轴对 `(a, b)` 的顺序由布局决定。行主序下合法的相邻合并是 `(inner, outer)` 即 `b - a = -1`；列主序才是 +1。带符号守卫在行主序下**把全部合法相邻合并杀掉**（包括 PR 自己声称优化的 conv H/W 对）——守卫从「防错」退化成「全禁」。

翻案之后还有一层更要紧的自曝：PR 原文声称「实机 UT 全绿」——**复核发现当时的部署副本根本没含被测代码**（守卫不在部署树上），全绿是真的，但绿的不是这个修复。实机复跑：签名守卫下 PR 自己的相邻用例 FAIL，abs 修复后 PASS 且原始 bug 对（不相邻合并）仍被拦截。

三条衍生教训：

1. **方向敏感的邻接判断一律 abs/min-max**——「相邻」是无方向的语义，代码别把方向编码进去；
2. **评审翻案是系统在工作的证据，不是丢脸**——评审者没有历史包袱，专盯判据的数学完备性；带符号/无符号这类边界，值得在任何 diff 判据里自查一遍；
3. **UT 断言别死数结构**——「3 轴」这类断言过严（合法形态会变），直接断言 bug 行为本身（不相邻对不得合并）。

## 元教训：审计的三个视角

四个 bug + 一次翻案，五种死法，为什么审计期才死？因为它们的死需要**交叉视角**：

- **评审者视角**（relu/GELU、abs 翻案）：读 diff 不读故事——提 PR 者对「这段为什么对」的解释越完整，越需要有人只看代码本身；
- **对照实验视角**（死开关）：开关类代码必须验证「关掉会变什么」——恒真断言和死开关是一对共生体；
- **断言强度视角**（全部）:「跑了全绿」的强度取决于断言强度——恒真断言、部署不含被测代码、死数轴数，都是全绿的打折形式。

给维护者的操作化建议：**PR 提出后跑一轮「敌意审计」**——假设每条断言都是恒真的、每个开关都是死的、每段全绿都是没部署对——成本一个下午，抓到的就是这五个。

## 方法论沉淀

1. **安静地算错比崩溃更危险**——融合 pass 的 UT 必须含数值断言（非中性标量、激活类别），崩不崩不是正确性的判据。
2. **标量参数是表达式改写的系统性盲区**——alpha/beta 类非中性标量，门控比融合更安全。
3. **开关的 UT = 两个状态的行为差异断言**——只验证「开了不崩」的开关测试是装饰。
4. **「相邻」用 abs**——方向敏感判断把语义里没有的方向编码进去，是行主序/列主序兼容性的经典雷。
5. **评审翻案正常且必要**——评审者的数学完备性视角补提 PR 者的历史包袱盲区；翻案的代价是重做一个 commit，不翻案的代价是带病合入。
6. **「实机全绿」先验部署**——部署副本不含被测代码时，全绿与 bug 可以共存；验证脚本第一步打印被测指纹（[验证失效](https://mol9026.github.io/tech-blog/posts/validation-trust-failures/)三件套的对象指纹项）。

---

*载体：!50533（c8337ecb6b）、!51075（a88cb9e81c + d31b6bd1d2）、!47232（db271d8425）。系列关联：[双层根因](https://mol9026.github.io/tech-blog/posts/dual-root-cause-vendor-bug/)（自 bug 的另一半——vendor bug）、[UT 战役](https://mol9026.github.io/tech-blog/posts/upstream-ut-adaptation/)（上游同族 bug：decompose_addmm 丢标量）、[验证失效](https://mol9026.github.io/tech-blog/posts/validation-trust-failures/)（恒真断言 = 覆盖不足的变体）。*
