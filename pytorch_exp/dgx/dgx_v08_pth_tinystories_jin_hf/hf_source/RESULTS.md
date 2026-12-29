# 训练结果（2026-11-23，Slurm 集群 gpu040）

## 作业

| 项 | 值 |
| --- | --- |
| Job ID | 2004780 |
| 分区 | `q_intel_gpu_nvidia_4090_i6530_1` |
| 节点 / GPU | gpu040 / RTX 4090 24GB |
| 状态 | **COMPLETED**，Elapsed **00:21:04**，ExitCode 0:0 |
| 精度 | bf16（`torch 2.6.0+cu124`，`cuda True`，`bf16 True`） |
| 训练量 | 12,000 iters × (32×4×256) = **393,216,000 tokens**（0.93 epoch） |
| 峰值吞吐 | ~100k tok/s |

## val loss 曲线

| iters | 0.5k | 2.5k | 4.5k | 6.5k | 8.5k | 10.5k | 12k |
| --- | --- | --- | --- | --- | --- | --- | --- |
| val loss | 3.359 | 2.644 | 2.548 | 2.440 | 2.368 | 2.326 | **2.323** |

最佳 2.3122 @ 11,499，末端 2.3226（余弦退火末段已在平台区，收益递减）。

## 量化掉点

`tools/eval_ppl.py`（val 前 12,800 tokens，50 段 × 256，段内逐 token）：

| 模型 | 大小 | val loss | ppl | PC numpy 吞吐 |
| --- | --- | --- | --- | --- |
| fp32 | 13.77 MB | 2.0860 | 8.05 | 423 tok/s |
| int8 Q8_0 gs=32 | **3.70 MB** | 2.1137 | 8.28 | 220 tok/s |
| 差 | −73% | **+0.0277** | +0.23 | — |

掉点 +1.3%，远好于"2–3% 需上 QAT"的阈值 → **不需要 QAT，PTQ 足够**。

## 产物（`out/3m/`，已同步回本地）

| 文件 | 大小 | 用途 |
| --- | --- | --- |
| `model_q8.bin` | 3,880,960 B | **板上用这个**（llama2.c v2 格式，int8 gs=32） |
| `model_q8.bin.info.json` | 4.9 KB | 参数量/量化误差/KV cache 预算 |
| `model_fp32.bin` | 13.77 MB | 精度上限对照 |
| `tokenizer.bin` | 87,758 B | 4096 byte-level BPE，含显式 merge 表 |
| `ckpt.pt` | 41.4 MB | 训练断点（在集群上，可续训） |
| `metrics.jsonl` | 2.3 KB | val loss 曲线 |

## 真实输出（int8 模型）

贪心（`-t 0`），能成篇但会整句重复：

```text
One day, a boy named Tom found a small dog.
...
The dog saw the ball and wanted to play with it. The dog was big and strong,
and Tom was scared. The dog ran away with the ball, and Tom was safe.
Tom was happy, and they both played with the ball.
<|endoftext|>
```

采样（`-t 0.7 --top-p 0.9`），更自然：

```text
Once upon a time, as Each morning, Elly woke up early and was ready to play.
She ran around the park, chasing butterflies and splashing in the puddles.
Everywhere she went, she waved to everyone she saw.
Eventually, Elly felt tired and she decided to take a rest. She sat down
```

## 结论与下一步

1. **质量判定：可上板**。val loss 2.323 略高于 2.2 甜点区，但抽样连贯、主线不散，
   且这是"在 S3 上 5–12 tok/s"预算内能达到的水平。
2. **不需要 QAT**：int8 掉点仅 1.3%。
3. **阶段二待做**：固件移植（`docs/phase2_firmware.md`），第一步是把 `model_q8.bin`
   放进 4MB model 分区、mmap 读通、打印 header 解析结果。
4. **可选优化（性价比排序）**：
   - 先做固件，拿到真实 tok/s；若 < 5 tok/s，换 `configs/tiny_1m.json` 重训（约 15 分钟）。
   - 想提质量再训一轮（续训到 25k iters，约 25 分钟），预期 val loss 2.28 左右，边际收益不大。
