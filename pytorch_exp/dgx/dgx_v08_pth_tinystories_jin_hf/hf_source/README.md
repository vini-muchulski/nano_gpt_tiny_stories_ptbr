---
license: cc-by-4.0
language:
  - en
library_name: pytorch
pipeline_tag: text-generation
tags:
  - llama2.c
  - esp32
  - esp32-s3
  - esp-dl
  - esp-ppq
  - tinystories
  - tiny-language-model
  - int8
  - edge-ai
---

# tiny-llm-esp32s3-3m

一个**自己训练的 3.44M 参数** TinyStories 小语言模型，目标是离线跑在
**ESP32-S3 N16R8**（16MB flash + 8MB octal PSRAM）上，纯串口输出。

不是"把大模型塞进单片机"，而是把三件容易踩空的事钉死：**格式只有一份真相**、
**数值可追责**、**部署预算先算后做**。

## 模型结构

| 项 | 值 |
|---|---|
| 参数量 | **3,443,136** |
| 架构 | Llama-2 同构（RMSNorm + RoPE + SwiGLU + GQA） |
| 层数 / dim / FFN | 6 / 192 / 512 |
| heads / kv_heads | 6 / 6（head_dim 32） |
| 词表 | 4096（byte-level BPE，id 0–255 即原始字节） |
| 上下文 | 256 |
| 权重共享 | 输出层与 embedding 绑定（tie_weights） |

## 文件

| 文件 | 大小 | 说明 |
|---|---|---|
| `model_q8.bin` | 3.70 MiB | **llama2.c v2 格式**的 int8 权重（每 32 权重一个 fp32 scale），与 karpathy/llama2.c 官方导出逐字节同构 |
| `tokenizer.bin` | 86 KB | 自描述 BPE 分词器（含 3840 条 merge 表，Python/固件共用） |
| `model.espdl` | 4.22 MiB | **ESP-DL** 模型（w8a8，target `esp32s3`），16 个输入 / 13 个输出，KV cache 在图边界上 |
| `model.pt` | 13.2 MiB | PyTorch fp32 权重 + config（用于重新导出/量化） |

## 用法

`model_q8.bin` 是 llama2.c v2 格式，用任何兼容的读取器都能跑。本项目配套的
纯 numpy 参考实现（`infer.py`）与官方 `run.c` 都可加载：

```bash
python3 infer.py model_q8.bin --tokenizer tokenizer.bin \
  -i "Once upon a time" -n 160 -t 0.7 --top-p 0.9
```

采样输出（int8，t=0.7，top_p=0.9）：

```text
Once upon a time, as Each morning, Elly woke up early and was ready to play.
She ran around the park, chasing butterflies and splashing in the puddles.
Everywhere she went, she waved to everyone she saw.
Eventually, Elly felt tired and she decided to take a rest. She sat down
```

贪心解码（`-t 0`）能写出完整小故事，但会陷入整句重复（3.4M 参数的典型行为，不是 bug）。

`model.espdl` 用 ESP-IDF + esp-dl 加载（`dl::Model`），I/O 契约：

```text
输入  ids[1,1] int64 · cos/sin[1,1,1,16] · mask[1,1,1,256]
      K{l}/V{l}[1,6,256,32] × 6 层          # 槽位 0..pos-1 历史，ctx-1 固定承载当前 token
输出  logits[1,1,4096] · k{l}/v{l}[1,6,1,32] × 6 层
```

## 训练

- 数据：TinyStories（约 393M tokens 训练量）
- 硬件：单卡 4090，**21 分钟**（峰值 ~100k tok/s，瓶颈在 kernel launch）
- 结果：**val loss 2.323**，ppl ≈ 10.2

## 量化掉点（两种部署格式的实测对比）

| 路线 | 格式 | 大小 | 掉点 |
|---|---|---|---|
| 自写 C 内核 | Q8_0（group=32 分组尺度） | 3.70 MB | **+1.3%** ppl（2.0860 → 2.1137） |
| ESP-DL | w8a8 per-tensor | 4.22 MB | **+3.5%** ppl（teacher forcing，128 步 × 2 段文本） |

ESP-DL 这条更差的原因：S3 上 MatMul 只支持 **per-tensor** 量化（per-channel 要 P4），
小模型对权重尺度敏感。另外 ESP-DL 的 `Attention` 模块不支持 KV cache，
所以 `.espdl` 采用「单 token 图 + KV cache 作为输入输出」的方案，
softmax/按行归一化留在 FP32（int8 下按行和会小到 4e-3，会被舍成 0 导致除零）。

## 板上预算（实测，不是估算）

| 项 | 大小 | 位置 |
|---|---|---|
| int8 权重 + scale | 3.70 MB | flash（mmap / XIP） |
| KV cache（ctx 256，fp32） | 2.25 MB | PSRAM |
| logits + 激活临时区 | ~64 KB | 内部 SRAM |

每生成 1 个 token 必须把 3.70 MB 权重读一遍：40–80 MB/s 的 PSRAM 带宽给出
**11–22 tok/s 的理论上限**，叠加 PIE 算力与算子开销，**板上现实预期 5–12 tok/s**。
瓶颈是带宽，不是算力。

## 限制

- 只在 **英文 TinyStories 风格**短故事上训练，不具备通用知识能力。
- 3.4M 参数在长上下文、人名一致性、事实性上都很弱；贪心解码容易整句重复。
- 未做安全对齐（无 RLHF/SFT），可能生成不适合儿童阅读的句子组合。
- `.espdl` 的掉点数字来自 esp-ppq 模拟器，真板 LUT 近似后可能再掉一点。

## 许可证

代码 Apache-2.0；本模型权重 **CC-BY-4.0**；训练数据沿用 TinyStories（CDLA-Sharing-1.0）。