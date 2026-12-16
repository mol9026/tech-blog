---
title: "补一个收尾：三篇短矿——A5 避窗、双流 probe、租户时钟"
date: 2026-12-16
slug: a5-short-mining-notes
draft: false
description: "三个没单开一篇、但值得入档的短矿：共享机群的租户强杀避窗（21:00-23:00）、双流内核的 probe 判别法、容器时钟做计时基准。"
tags: ["NPU", "工程效率", "共享机群"]
categories: ["工程效率"]
summary: "主线文章之间还有些没长成独立篇的小矿，打包入档：①共享机群的租户强杀窗口——21:00-23:00 有外部机制强杀占卡进程（SIGSTOP 的锁持有者会让驱动 flock 死锁），长任务避窗 + watch_card_free.sh 恢复；②双流内核的 probe 判别——vec+cube 双流（FA 族）是 capture breaker，per-op probe 一次划出全部雷区；③计时基准用容器时钟——本地 sleep 计数不可靠，容器时钟漂移会影响 active 窗口的真实时长。三件都是五分钟能读完的操作纪律。"
---

> 三件没长成独立篇、但丢了可惜的短矿，打包入档。每件五分钟。

## 矿一：共享机群的租户强杀窗口

共享 NPU 机群有个时间维的资源竞争：**A5 主机 21:00-23:00 有外部机制强杀占卡的外部进程**——晚上定时段的租户调度会清场。对长跑采集的影响：看门狗派出去的 combo 采集任务在这个窗口会被杀，表面症状是「任务莫名消失、无 panic 无 OOM」。

配套发现是驱动锁的死锁链：强杀留下的 SIGSTOP（T 状态）进程持有 `sink_file_mutex` 的 flock → 其他任务的设备初始化挂死。排查路径：host `/proc/locks` 读 flock 链 → 找 state=T 的持有者 → **SIGCONT 解链（不要 kill 别人的任务）**；长会话 + kill -9 会碎片化驱动锁，届时 npu-smi 正常但 torch 设备初始化必挂，需容器重启。

操作纪律三条：

```text
① 实机采集避开 21:00-23:00 窗口（调度脚本把窗口标为禁跑时段）
② 任务被杀后用 watch_card_free.sh 等卡释放再重派（wrap 已参数化 CARD）
③ 长任务一律 docker exec -d + 文件落盘——进程生死不绑 ssh 通道
```

## 矿二：双流内核的 probe 判别法

[aclgraph 篇](https://mol9026.github.io/tech-blog/posts/aclgraph-capture-breaker/)的 capture-safe 判据值得单独提炼成一条可复用的 probe 方法：**「某类内核是否破坏机制 X」的判别，用 per-op probe 一次划界**——把图里全部算子逐个单独跑机制 X，FAIL 集合就是雷区。

这次的应用：eager 下逐算子 capture，LN/softmax/maskfill/embedding/bmm/transpose 全 PASS，唯一 FAIL 组 = FA 族。**vec+cube 双流内核**（计算单元跨两个硬件流）是 capture 协议的天然破坏者——它不是某个算子的 bug，是执行模型与 capture 协议的冲突。方法泛化：任何「机制对内核的隐含约束」（capture-safe / zero-copy-safe / contiguity-safe），都可以用 per-op probe 把约束边界一次量出来——比逐案排查便宜得多。

## 矿三：计时基准用容器时钟

长跑采集的 active 窗口时长依赖计时基准。踩过的坑：**本地 sleep 计数不可靠**——Host 与容器的时钟频率/精度不同，sleep(10) 在容器里可能显著偏移，active 窗口的真实时长与协议标称值不符，repeat median 的可比性受影响。

纪律：**计时基准取容器时钟**（time.monotonic 在容器内取）；跨机器对比时核对两侧的时钟源一致；对窗口时长敏感的协议（warmup/active/repeat），脚本里打印每窗实际耗时——偏差超过阈值直接标数据可疑。它与[同窗 A/B](https://mol9026.github.io/tech-blog/posts/within-run-ab/)协议是配套的：同窗交错解决「窗口间漂移」，容器时钟解决「窗口本身不准」。

## 三件的共性

它们都来自**共享基础设施上做长周期实验**这个处境：租户窗口是共享的时间维、双流是共享硬件的执行模型、时钟是共享主机的计时底座。共享环境里，实验的「环境变量」清单要写全——不止代码态和数据，还有**时段、执行模型、时钟源**。清单之外的任何一项漂移，都会被误读成被测对象的变化。

---

*关联：[机群手账](https://mol9026.github.io/tech-blog/posts/npu-fleet-ops-handbook/)（共享机三铁律的时间维延伸）、[aclgraph](https://mol9026.github.io/tech-blog/posts/aclgraph-capture-breaker/)（probe 判别法的完整案例）、[同窗 A/B](https://mol9026.github.io/tech-blog/posts/within-run-ab/)（测量体系的地基）。*
