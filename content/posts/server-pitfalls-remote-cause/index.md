---
title: "报错在别处：编译服务器上的五个『案发现场不在案发地』坑"
date: 2026-12-08
slug: server-pitfalls-remote-cause
draft: false
description: "五个报错点远离根因的服务器坑：缓存互删（报错点在 autotune，根因是别人的 rmtree）、pkill 自杀（命令行含脚本名把自己杀掉）、GROUPS 内置变量（4 次 OOM 假象）、namespace 遮蔽（repo 根目录跑 UT 全崩）、单文件补丁（每个文件都对，组合即炸）。"
tags: ["工程效率", "调试", "服务器", "SSH"]
categories: ["工程效率"]
summary: "编译器开发里最费时间的坑有个共同结构：报错点和根因隔着一次间接——缓存互删的 FileNotFoundError 报在 autotune 阶段（根因是另一个进程的 rmtree）、pkill 把 ssh 命令行自己杀掉（根因是命令行含目标脚本名）、GROUPS 前缀赋值被 bash 吞掉导致 4 次 OOM 假象、repo 根目录跑 UT 被 repo 树遮蔽 site-packages 全崩、shadow 环境单文件补丁五连炸（每个文件单看都对）。本文逐个拆解『案发现场不在案发地』的机理与防法，收尾给一条通用的间接性审计清单。"
---

> **TL;DR**：编译服务器上最费时间的坑有一个共同结构——**报错点和根因之间隔着一次间接**。五个案例：
>
> 1. **缓存互删**：并行 compile 任务共用 inductor 缓存，A 的 `rmtree` 删掉 B 正在编译的 kernel 文件，B 的报错在 autotune 阶段——`FileNotFoundError` 看起来像随机编译崩溃；
> 2. **pkill 自杀**：`pkill -f xxx.py` 匹配到 ssh 命令行自己（命令行里含 xxx.py 字样），exit 255，后续命令全部不执行；
> 3. **GROUPS 是 bash 内置变量**：`GROUPS=x cmd` 的前缀赋值被吞，子进程读不到——曾造成 **4 次 OOM 假象**，浪费一整天排错方向；
> 4. **namespace 遮蔽**：repo 根目录跑 UT，repo 里的纯 py torch_npu 树遮蔽 site-packages 的正版（带 .so）——import 全崩；
> 5. **单文件补丁五连炸**：shadow 环境 7 次翻车全是同一根因的变体——每个文件单看"差不多对"，组合即炸（config 覆盖、跨版本目录拼接、部分 tar 提取）。
>
> 通用防法一节：**间接性审计清单**——报错时先问"这条执行路径上有几层共享状态/几层路径解析"，间接层数越多的系统，越要把防错做在间接层而不是报错层。

## 坑一：缓存互删——报错点在 autotune，根因在别人的 rmtree

并行跑多个 `torch.compile` 任务（多分支 shadow 环境、A/B 实验），所有进程默认共用 `/tmp/torchinductor_<user>`。任何一个任务启动时 `shutil.rmtree` 清缓存（"保证测的是新代码"——这个习惯本身没错），会把**其他正在编译的任务**引用的 kernel 文件删掉。

报错形态极具迷惑性：`InductorError: FileNotFoundError` 落在 autotune/load 阶段——**离删除点隔了整个编译流水线**。为什么？Inductor 编译是异步的：进程 A 刚生成的 kernel 文件被进程 B 的 rmtree 删掉后，A 要到 autotune 阶段才去打开它。中间隔了几分钟，日志里看不到任何删除动作。

**结论看起来是"随机编译崩溃"**——重跑就好、换个时间又坏、和负载相关又无规律。我们一度在编译器内部找了一轮"什么情况下 autotune 会找不到文件"。

防法：
- 每个并行任务开头设独立缓存（`TORCHINDUCTOR_CACHE_DIR=/tmp/ti_<task>` + `TRITON_CACHE_DIR=<同目录>/triton`）——隔离是最便宜的共存；
- **只在"本任务独占机器"时才 rmtree 默认缓存目录**——共享机器上清公共缓存是删别人的工作区，和删别人的工号目录一个性质。

## 坑二：pkill 自杀——模式匹配到了自己的命令行

远程跑长任务的标准姿势：`ssh host "nohup python xxx.py"`。任务卡住要杀：`ssh host "pkill -f xxx.py && echo killed"`——**这条命令 100% 自杀**。

机理：`pkill -f` 按**完整命令行**匹配——正在执行的这条 ssh 远端命令的 shell 本身，命令行文本里就含 `xxx.py` 字样，匹配成功，把自己 kill 了。结果：exit 255，连接中断，**`&&` 后面的所有命令（比如确认脚本状态）全部不执行**——而且你会以为机器或 ssh 出了问题。

防法：
- 模式转义让匹配不到自己：`pkill -f "xxx[.]py"`（正则 `[.]` 匹配 `.`，但字面命令行里的 `xxx[.]py` 不含 `xxx.py` 子串，不自伤）；
- **pkill 之后不要在同一个 ssh 命令里跑依赖命令**——分开两次 ssh，pkill 单独执行；
- 更根本的：远程长任务用 `docker exec -d` 脱离通道 + 文件落盘（Paramiko 通道会超时，长任务的生死不该绑在 ssh 连接上——参见 641× 篇的环境教训节）。

## 坑三：GROUPS——被 bash 吞掉的环境变量

调度长跑时想用环境变量传子集参数：`GROUPS=llava bash run.sh`——**这个赋值静默消失**，子进程读 `$GROUPS` 得到的是系统默认值。

机理：`GROUPS` 是 bash 的**内置数组变量**（记录用户所属组），前缀赋值对内置变量不生效（bash 不允许 via 前缀覆盖内置数组）。后果不是报错，是**变量等于没传**——调度脚本按全集跑，llava（56.8GB 边缘内存）和其他模型挤同一进程，连续 4 次 OOM。

最坏的部分：**每次 OOM 都是真的**——内存确实爆了，dmesg 有记录、日志有痕迹，完全像真实容量问题。我们顺着"llava 内存墙"的方向做了一轮实验（3 种分配器配置），全部徒劳——直到发现第 4 次实验的 GROUPS 又没传上。

防法：
- 自定义环境变量避开 bash 内置名：`GROUPS/SECONDS/LINES/RANDOM/UID/PPID` 一律黑名单（可以起 `SB_GROUPS` 这类带前缀的名）；
- **跨 ssh/exec 传参的变量，第一条命令先 `echo` 确认值**——5 秒钟的动作，省一天的错误方向。

## 坑四：namespace 遮蔽——repo 树把 site-packages 顶掉

跑 UT 的位置敏感：**在 repo 根目录跑，`import torch_npu` 解析到 repo 里的纯 py 树**（开发中的源码副本），而不是 site-packages 里带编译产物的正版（`.so` 的 `_C` 扩展）——import 链在某处炸出与 UT 内容完全无关的错误。

机理是 Python 的路径解析次序：当前目录/脚本目录优先于 site-packages，repo 根目录恰好有同名顶层包。同样的坑还有变体：**fork launcher 的同名空目录**（namespace package）与真文件共存时，python 模块胜出——排查某个"改了没生效"的问题半小时后才发现 import 的根本不是那个文件。

防法：
- UT 文件放 `/tmp`、`cd /tmp` 再跑（UT 的 cwd 纪律，进采集脚本模板）；
- 排查 import 类问题第一步打印模块真身：`python -c "import torch_npu; print(torch_npu.__file__)"`——确认你 import 的到底是谁；
- 遮蔽的另一面也是工具：shadow 环境的 PYTHONPATH overlay 机制**利用**了同名遮蔽（[shadow 环境篇](https://mol9026.github.io/tech-blog/posts/npu-precision-fingerprints/)的部署两步法）——同一个机制，受控时是工具，失控时是坑。

## 坑五：单文件补丁——每个文件都对，组合即炸

shadow 环境（PYTHONPATH overlay 多分支补丁的实验场）部署的七次翻车，复盘发现全是**同一根因的变体**：

| 翻车 | 机理 |
|---|---|
| D4 的 config 补丁 | 覆盖了 P3 分支注入的 knob（单文件补丁看不见别的分支在同一文件里的改动） |
| 跨版本目录拼接 | 备份的 `_compat` 目录太老，缺新 import 的符号 |
| 部分 tar 提取 | 只解了两个目录，漏了 launcher_codegen 模块 → import 炸 |
| knob 声明位置 | 声明在 `install_config_module` 之后 → 严格 `__setattr__` 拒绝，赋值即炸 |
| 调试补丁污染 | 给共享文件打临时补丁吃掉了 `return` 语句 → 返回 None → 半小时二次故障 |

共同结构：**多分支/多补丁的环境里，任何"逐文件手工修改"都是在并行修改一个你无法完整想象的依赖图**——每个文件单看都"差不多对"，组合起来的状态没有一致性保证。

定下的铁律（固化进 shadow-env-sync skill）：**基底 + overlay 两步法**——`cp -a` site-packages 全拷做基底，`git archive FETCH_HEAD <纯py子目录>` 整目录覆盖，**严禁单文件 sed/补丁**；每次部署后跑 smoke（import + knob 赋值 + 关键 import）；调试补丁必须先备份、最后逐字符恢复（diff 基线 = `git show <commit>:<path>`）。

## 通用防法：间接性审计

五个坑的共同结构——**报错点 ≠ 根因点，中间隔着一层共享状态或路径解析**：

| 坑 | 间接层 |
|---|---|
| 缓存互删 | 文件系统共享 × 异步编译流水线 |
| pkill 自杀 | 进程匹配按命令行文本 × 命令行即文本 |
| GROUPS | shell 内置命名空间 × 环境变量传递 |
| namespace 遮蔽 | Python 路径解析 × 同名包共存 |
| 单文件补丁 | 多分支并行 × 逐文件修改 |

审计清单（报错排查的前三分钟做，比直接扑向报错点便宜）：

1. **这条执行路径上有几层共享状态？**（缓存目录、公共文件、共享 env——共享层的写入者有谁）
2. **这次 import/解析的到底是哪一份？**（repo 树、shadow overlay、site-packages——打印 `__file__`）
3. **我执行的这条命令，自身是否在被它影响的匹配范围内？**（pkill/grep/sed 的模式回扫自身）
4. **这个变量/文件/目录名，是否撞了某个系统的保留名？**（bash 内置、Python 顶层包、上游符号）
5. **多分支/多补丁环境下，我改的这份是"完整状态"还是"叠加态的切片"？**（单文件补丁是叠加态切片的典型）

一句话收束：**报错点的信息量，随它到根因的间接层数递减——间接层越多，越要先画依赖图再动手。**

## 方法论沉淀

1. **共享机器上的公共缓存 = 公共工作区**——清它之前确认独占；并行任务的隔离从缓存目录开始。
2. **远程命令的自指性检查**——任何按"名字"匹配/过滤的命令（pkill/grep/kill），模式会匹配到执行它的命令行自身。
3. **环境变量名避开 shell 内置名**，跨通道传参先 echo 验证——传不上比传错更常见，且后果更隐蔽。
4. **打印 `__file__` 是 import 问题的第一诊断**——你以为在改 A，可能 python 在读 B。
5. **多分支环境严禁单文件补丁**——基底+整目录 overlay 两步法 + smoke 校验，把"组合状态"的维护交给版本控制而不是手工。
6. **排错前三分钟画间接层依赖图**——报错是症状，间接层才是案发地。

---

*系列关联：shadow 两步法的完整协议已固化进团队 skill（npu-shadow-env-sync）；缓存隔离与 [GEMM 指纹](https://mol9026.github.io/tech-blog/posts/gemm-fingerprint-alignment/)篇的"同构性校验"同属采集纪律；GROUPS 坑的完整调度协议见双平台重跑[篇](https://mol9026.github.io/tech-blog/posts/dual-platform-rerun/)的四个坑节。*
