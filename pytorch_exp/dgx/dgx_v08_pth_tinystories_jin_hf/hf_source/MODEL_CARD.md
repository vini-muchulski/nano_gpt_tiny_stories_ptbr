# Model Card: tiny-llm-esp32s3 (TinyStories 3.4M)
source https://huggingface.co/jianyangdddd/tiny-llm-esp32s3-3m/tree/main
## 概述

| 项 | 值 |
|---|---|
| 用途 | 在 ESP32-S3 N16R8 上离线生成英文短故事（TinyStories 风格） |
| 架构 | Llama-2 同构：RMSNorm + RoPE + SwiGLU + GQA（可选） |
| 参数量 | 3,443,136（vocab 4096 与输出层共享） |
| 词表 | 4096，byte-level BPE（id 0..255 = 原始字节） |
| 上下文 | 256 tokens（约 2~3 句英文） |
| 量化 | Q8_0 分组量化，group_size=32，int8 权重 + fp32 scale |
| 权重体积 | **3,880,960 B = 3.70 MiB**（含 scales），max quant err 0.0030 |
| KV cache | 589,824 B（ctx 256, int8） |
| 训练量 | 12,000 iters × 32,768 tok/step = **393M tokens**（0.93 epoch） |
| 训练硬件 | RTX 4090 单卡，**21 分钟** |
| 训练数据 | TinyStories（roneneldan/TinyStories，约 2.1M 篇儿童故事） |
| 训练框架 | 本仓库 `train.py`（PyTorch，单卡） |

## 能力边界（必须写清楚）

- **能做**：给定开头，续写 3~6 句语法通顺的简单英文句子；保持人物与目标物件的基本一致性
  （实测能维持"男孩/女孩 + 球/狗 + 公园"这类主线）。
- **会退化**：贪心解码（`-t 0`）容易出现整句循环重复（"The birds waved goodbye and flew away."
  × 3）。用 `-t 0.7 --top-p 0.9` 可显著缓解，但单条输出不可复现（换 seed 即变）。
- **做不到**：多轮对话、常识推理、中文、代码、数学、任何需要世界知识的任务。
- **会说错**：3.4M 参数不足以做事实性约束，输出常出现"看似合理但语义断裂"的句子。
- **不适合**：任何生产环境的对外产品功能；不要把它当作"小 ChatGPT"。

## 评测

训练日志（`out/3m/metrics.jsonl`，每 500 iters 一次 val）：

| iters | 0.5k | 2.5k | 4.5k | 6.5k | 8.5k | 10.5k | 12k |
| --- | --- | --- | --- | --- | --- | --- | --- |
| val loss | 3.359 | 2.644 | 2.548 | 2.440 | 2.368 | 2.326 | **2.323** |

量化掉点（`tools/eval_ppl.py`，val 前 12,800 tokens，段内逐 token 口径）：

| 模型 | 文件大小 | val loss | ppl | PC 端 numpy 吞吐 |
| --- | --- | --- | --- | --- |
| fp32 | 13.77 MB | **2.0860** | 8.05 | 423 tok/s |
| int8 Q8_0 gs=32 | **3.70 MB** | **2.1137** | 8.28 | 220 tok/s |
| 掉点 | −73% 体积 | **+0.0277（+1.3%）** | +0.23 | — |

> 注：上面两个 loss 比训练日志的 2.323 低，因为口径不同（固定起点、段内上下文，
> 不跨段）。两者都记录，是为了让"量化掉点"这个数只受量化影响、不受采样影响。

| 指标 | fp32 | int8 (Q8_0, gs=32) | 说明 |
| --- | --- | --- | --- |
| 板上延迟 | — | 预算 5–12 tok/s | 见 `docs/phase2_firmware.md` §1，尚未实测 |

评测方式：`train.py` 的 val split（TinyStories-valid），`eval_iters` 批平均；
int8 精度损失请用 `tools/check_forward.py` 做 logits 级比对，而不是只看文本。

## 数据

- 来源：`https://huggingface.co/datasets/roneneldan/TinyStories`（CDLA-Sharing-1.0）。
- 本项目不分发原始语料，只提供下载脚本 `data/prepare_data.py`。
- 语料为合成儿童故事，几乎不含个人隐私信息，但**不代表**无偏见：家庭/性别/职业刻板印象存在。

## 许可

- 代码、固件：Apache-2.0
- 模型权重：CC-BY-4.0（与代码分开声明）
- 数据：沿用 TinyStories 原许可（CDLA-Sharing-1.0）

## 已知限制与风险

1. **量化误差**：Q8_0 在 embedding 与 `w2`（下投影）上误差最大；若文本质量明显下降，先把这两处改成 fp16 或 group_size=64/16 再量化。
2. **上下文短**：ctx 256 之后直接截断，不会"遗忘"而是硬停。
3. **无安全对齐**：训练数据是儿童故事，但模型没有任何 RLHF/过滤，仍可能生成不当内容。
4. **中文不可用**：词表 4096 的英文 BPE 对中文几乎全是单字节回退，输出必然乱码。
