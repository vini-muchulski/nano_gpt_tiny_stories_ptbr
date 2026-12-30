# Arquiteturas PyTorch (`pytorch_exp/dgx/`)

Resumo comparativo dos experimentos Transformer Encoder–Decoder EN→PT-BR em PyTorch sobre `DominuZ/TinyStories-pt-BR` (`2.106.738` treino / `4.950` val / `21.990` teste, tokenizador compartilhado ByteLevel BPE `8.192`, `L=512` no treino).

## Comparativo Geral

| Dimensão | `v06` (`dgx_v06_pth_tinystories`) | `v07` (`dgx_v07_pth_tinystories_modern`) | `v08` (`dgx_v08_pth_tinystories_jin_hf`) |
| :--- | :--- | :--- | :--- |
| **Objetivo** | Paridade 1:1 com `dgx_06` TensorFlow | Modernização arquitetural + estabilidade `w8a8` | Escala do corpo + GQA + contrato nativo de KV-cache |
| **Camadas (Enc / Dec)** | `2E / 2D` | `4E / 2D` (*Deep Encoder, Shallow Decoder*) | `6E / 2D` (*Deep Encoder, Shallow Decoder*) |
| **Dimensão / Heads** | `d=128`, `H=4` (MHA, `D=32`) | `d=128`, `H=4` (MHA, `D=32`) | `d=128`, `H=4`, `kv_heads=2` (**GQA 2:1**, `D=32`) |
| **Normalização** | Post-LN `LayerNorm(1e-6)` | Pre-Norm `RMSNorm(1e-6)` + `RMSNorm` final | Pre-Norm `RMSNorm(1e-6)` + `RMSNorm` final |
| **Posição** | PE sinusoidal aditivo | `RoPE` (half-split no self-attention) | `RoPE` com `start_pos` incremental |
| **FFN** | `ReLU` (`256`, 2 proj com bias) | `SwiGLU` (`256`, 3 proj sem bias) | `SwiGLU` (`384`, 3 proj sem bias) |
| **QK-Norm** | Não | Sim (`RMSNorm(32)` per-head) | Sim (`RMSNorm(32)` per-head) |
| **Bias & Weight Tying** | Com bias + 3-way tying | Sem bias + 3-way tying | Sem bias + 3-way tying |
| **Inferência Greedy** | Recalcula prefixo a cada token | Recalcula prefixo a cada token | **KV-cache explícito (`encode_kv` + `decode_step`)** |
| **Parâmetros (Corpo / Total)** | `662.528` / **`1.719.296`** | `1.116.672` / **`2.165.248`** | `1.674.368` / **`2.722.944`** |
| **Otimizador / LR** | `Adam` + Noam (`warmup=2k`) | `AdamW(fused)` + Cosine (`1.5e-3→1e-4`) | `AdamW(fused)` + Cosine (`1.5e-3→1e-4`) |
| **Regularização** | `dropout=0.1`, CE pura | `dropout=0.05`, `label_smoothing=0.05`, `clip=1.0` | `dropout=0.05`, `label_smoothing=0.05`, `clip=1.0` |
| **Orçamento / Tempo H100** | `200k` steps (`79,8 min`, `42,0 step/s`) | `100k` steps (`42,9 min`, `40,4 step/s`) | `100k` steps (`56,2 min`, `~30 step/s`) |

---

## Resultados Medidos (Conjunto de Teste Completo — `21.990` pares)

| Modelo | Status | Val Loss | Test Loss | Test PPL | Test Acc | BLEU / chrF (200) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v06`** | Treinado + ESP-DL validado | `0.4180` | `0.3927` | `1.4810` | `89.77%` | `72.78 / 81.57` *(20, L=64)* |
| **`v07` base (FP32/BF16)** | Treinado + ESP-DL validado | `0.3542` | `0.3344` | `1.3971` | **`92.03%`** | **`68.59 / 79.01`** |
| **`v07` QAT (`FakeQuant w8a8`)** | Treinado + ESP-DL validado (`+8k` steps, `13,3 min`) | `0.3139` | **`0.2945`** | **`1.3425`** | **`91.95%`** | **`67.86 / 78.49`** |
| **`v08` base (FP32/BF16)** | Treinado + ESP-DL KV-cache validado | `0.3343` | `0.3154` | `1.3708` | **`92.46%`** | **`69.28 / 79.38`** |
| **`v08` QAT (`FakeQuant w8a8`)** | Treinado + ESP-DL KV-cache validado (`+8k` steps, `16,6 min`) | `0.2960` | **`0.2774`** | **`1.3197`** | **`92.34%`** | **`68.77 / 79.02`** |

---

## Evolução Resumida

1. **`v06`:** provou paridade 1:1 com o `dgx_06` TensorFlow (`89.77%` vs. `89.89%`) com `38%` menos tempo de treino e validou a cadeia PyTorch → ONNX → ESP-PPQ → ESP-DL (`w8a8` `3,84 MB`, `BLEU 72.76`; `w8a16` `5,93 MB`, `BLEU 72.77`).
2. **`v07`:** elevou a acurácia em **`+2,26 pp`** (`89.77% → 92.03%`) em quase metade do tempo (`42,9 min`) e validou a exportação ESP-DL (`opset 23`, `RMSNormalization` nativo, embedding `INT8` em `w8a16`): **`v07 base w8a16`** atingiu `BLEU 77.24` / `Acc 87.62%` em `4,43 MB` (`L=64`), e **`v07 QAT w8a8`** atingiu `BLEU 74.75` / `Acc 86.43%` em `4,34 MB` (`+6,44` BLEU sobre PTQ puro `68.31`, superando o `v06 onnx_fp32`).
3. **`v08`:** ampliou o corpo em `+50%` (`6E/2D`, `SwiGLU=384`) mantendo `d=128` e reduziu o KV-cache pela metade via GQA `4/2` (`32 KiB` INT8 em `L=64`, `64 KiB` em `L=128`), elevando o teto para **`92.46%` Acc / `BLEU 69.28`** em `56,2 min` (`+0,43 pp` Acc / `+0,69` BLEU sobre `v07`). Com QAT `w8a8` (`+16,6 min`), manteve **`92.34%` Acc / `BLEU 68.77`** (`99,3%` do FP32). Validada em **ESP-DL com KV-cache explícito (`L=64`, 1 token/passo no decoder, `140` ops, `0` ops fora da matriz):** **`v08 QAT w8a8`** (`4,93 MB`, `Loss 0.6133`, `Acc 87.26%`, `BLEU 76.44`, `chrF 84.47`) e **`v08 QAT w8a16`** (`5,05 MB`, `Loss 0.5754`, `Acc 88.29%`).
