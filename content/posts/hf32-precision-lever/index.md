---
title: "GEMM 缺口不在 fusion，在精度模式：HF32 的意外反转"
date: 2026-12-16
slug: hf32-precision-lever
draft: false
description: "t5 eval 差 GPU 1.2x vs 1.76x，四处找 epilogue fusion 无果——真杠杆是 allow_hf32（等价 GPU TF32）：t5 eval 76→28.7ms 绝对值反超 GPU 47ms，llama eval 1.31x 超 GPU 1.12x。"
tags: ["NPU", "Ascend", "性能调优", "GEMM", "数值精度"]
categories: ["性能调优"]
summary: "t5 eval 加速比 1.20x vs GPU 1.76x，归因显示 MatMulV3 占 device 80%——自然想到 GEMM epilogue fusion。结果四处落空：t5 无 bias Linear，relu(mm) 无 addmm 可 fuse，已存在的 addmm_activation pass 对它加 0 个。真正的杠杆一行配置：torch.npu.matmul.allow_hf32=True——fp32 存储 + Cube HF32 计算（等价 GPU 的 TF32），mm 3.3~4.8x 提速且模型级 cos=1.0。t5 eval compile 76→28.7ms（GPU 47ms——NPU 绝对值反超），llama eval 1.31x 超 GPU 1.12x。教训：优化前先问『这个算子当前在什么精度模式上跑』，精度模式是比融合更上游的杠杆；但它是显式开关不是默认行为，部署配方要声明数值语义。"
---

> **TL;DR**：t5 eval 加速比 1.20x vs GPU 1.76x，kernel 归因显示 MatMulV3 extern 占 device 时间 **80%**——按惯例顺着「GEMM epilogue fusion」找杠杆，四处落空：
> - t5 是纯 fp32 且 HF 的 T5 Linear **无 bias** → `relu(mm)` 不是 addmm，已存在的 `npu_addmm_activation_fusion` pass 对它**加 0 个**；
> - aclnn 也没有 fused matmul_relu；
> - 换序、padding、模板路线全部不适用。
>
> 真正的杠杆是一行配置：**`torch.npu.matmul.allow_hf32 = True`**——fp32 存储 + Cube HF32 计算（对应 GPU 的 `allow_tf32`），mm 提速 **3.3~4.8×**，模型级输出 **cos=1.0**。同窗 A/B 实测：**t5 eval compile 76.0 → 28.7ms（GPU 同位 47ms——NPU 绝对值反超）**；llama eval **1.31x 超 GPU 1.12x**；llava/nanogpt/speech 全 fp16 kernel → 无操作空间。
>
> 教训：**「缺口在哪」和「杠杆在哪」可以完全不是同一个地方**——归因指出缺口在 GEMM，杠杆却在精度模式。动优化前先问一句：这个算子当前在什么精度上跑？精度模式是比融合更上游的杠杆，代价是它属于**显式语义切换**（非默认行为），部署配方必须声明。

## 归因指向 GEMM，杠杆却不在 GEMM

T5 评估的完整归因链（[前篇](https://mol9026.github.io/tech-blog/posts/within-run-ab/)的同窗 A/B 数字）：eval 差距 1.20x vs GPU 1.76x，compile 后 device 时间 80% 落在 MatMulV3/BatchMatMulV3 extern——**device-bound，主机侧无油水，缺口就是 GEMM 本身**。

「缺口在 GEMM」的惯性下一步是 epilogue fusion：把激活函数折进 GEMM 尾部，省一次 HBM 往返（641× 系列做过 addmm+gelu 的先例）。然后四处落空：

| 尝试 | 结果 |
|---|---|
| `npu_addmm_activation_fusion`（已有 pass） | t5 **加 0 个**——HF 的 T5 Linear 无 bias，`relu(mm)` 不构成 addmm |
| aclnn fused matmul_relu | 不存在该算子 |
| fusion/换序类改造 | 无 site 可改 |

归因没错（缺口确实在 GEMM），错的是**从缺口直接跳到方案**。中间缺了一问：**这些 GEMM 现在在什么精度上跑？**

## 真杠杆：一行配置

```python
torch.npu.matmul.allow_hf32 = True   # 对应 GPU 的 torch.backends.cuda.matmul.allow_tf32
```

机制：**fp32 存储 + Cube 单元的 HF32 计算**——CANN 层 `ALLOW_MATMUL_HF32`。fp32 的 GEMM 从 CUDA 核心路径切到 Cube 路径，实测 mm 提速 **3.3~4.8×**。精度代价的实测口径：**t5 模型级输出 vs fp32 eager cos=1.0**——HF32 是计算内部降精度（类似 TF32 的 10-bit 尾数），累积误差在模型级不可见。但它**确实改变了数值语义**，这点后文单说。

同窗 A/B 实测（rep3 协议，[前篇](https://mol9026.github.io/tech-blog/posts/within-run-ab/)）：

| 单元 | HF32 前 | HF32 后 | GPU 同位 |
|---|---|---|---|
| **t5 eval** compile | 76.0ms | **28.7ms（1.53x）** | 47.01ms → **NPU 绝对值反超** |
| t5 train compile | 176.7ms | **62.3ms（2.8x）** | — |
| **llama eval** compile | 4.68ms（1.05x） | **3.48ms（1.31x）** | 1.12x → **超过 GPU** |
| nanogpt / llava / speech | kernel 全 fp16 | **无操作空间** | — |

两个限定必须诚实给出：

1. **HF32 下 eager 同步受益**（t5 eager 91.5→44.0ms）——所以 ratio 提升有限（1.20→~1.4 一线），**真正的飞跃在绝对值**：28.7ms 对 47ms。跨平台比较里，绝对值反超比 ratio 反超更硬（ratio 依赖各自 eager 基线）；
2. **llama train 的 HF32 存疑**：窗内 ratio 1.53x 与 noHF32 对照 1.11x 不一致，eager 在 HF32 下反而回退（16→20ms）——**待复核，未进部署配方**。

## 为什么是「显式开关」而不是默认行为

TF32 在 GPU 生态里也是显式开启的（`allow_tf32` 默认 False 的讨论延续多年）。原因相同：**它改变数值语义**。对训练场景，FP32 语义的用户预期是「我要全精度」——框架没有权力默认替用户降。部署配方里它必须是**带声明的配置项**：

```text
部署配方（t5/llama 等纯 fp32 模型）：
  torch.npu.matmul.allow_hf32 = True        ← 数值模式切换，等价 GPU TF32，非默认
  + stack knobs（persistent_reduction_enable / a5_persistent_auto / rotary_mul_routing）
```

精度验收的下限也写在配方里：**模型级 cos=1.0（vs fp32 eager）+ torchbench accuracy 门**——后者基线本身 accuracy=0.00 无参考值，只能靠前者，这个边界在交付里写明。

## 方法论沉淀

1. **归因指出缺口，不指出杠杆**——「80% 时间在 GEMM」的正确反应是把 GEMM 的**全部维度**过一遍（精度模式 / 数据布局 / 融合机会 / 模板），而不是按惯例冲向最后一个。精度模式是比融合更上游的杠杆：融合省的是访存，精度模式换的是计算路径本身。
2. **「无 bias 所以无 addmm」这类结构性死角的绕法**——epilogue fusion 对 no-bias Linear 天然失效（addmm 才有 bias 槽位）；同样的结构盲区还有 no-activation 的纯 mm。遇到时先问精度模式，再考虑算子级方案。
3. **绝对值反超 > ratio 反超**——ratio 依赖各自 eager 基线的强弱，绝对值才是跨平台的硬通货。HF32 双方同开时 ratio 近 1，但 28.7 vs 47ms 的绝对值差距是实打实的。
4. **精度模式开关的三件套声明**：语义（等价 GPU 什么模式）/ 精度验收口径（模型级 cos 阈值）/ 适用范围（fp16 kernel 上无空间）——部署配方不写这三件，用户要么不敢开，要么开错。
5. **窗内存疑的数字不进配方**——llama train 的 ratio 不一致就标注待核，宁缺毋滥（[同窗 A/B](https://mol9026.github.io/tech-blog/posts/within-run-ab/)纪律的直接应用）。

---

*系列关联：归因方法的底座是[错位账本](https://mol9026.github.io/tech-blog/posts/npu-compile-net-loss/)的设备侧损益表与[GEMM 指纹](https://mol9026.github.io/tech-blog/posts/gemm-fingerprint-alignment/)的口径纪律；「反超 GPU」的完整语境见[四模型收官](https://mol9026.github.io/tech-blog/posts/four-models-beat-gpu/)与下一篇[五模型部署配方](https://mol9026.github.io/tech-blog/posts/five-model-deployment-recipe/)。*
