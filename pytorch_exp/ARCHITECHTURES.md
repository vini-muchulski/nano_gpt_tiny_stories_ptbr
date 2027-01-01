# Arquiteturas PyTorch (`pytorch_exp/dgx/`)

Resumo comparativo dos experimentos Transformer Encoder–Decoder EN→PT-BR em PyTorch sobre `DominuZ/TinyStories-pt-BR` (`2.106.738` treino / `4.950` val / `21.990` teste, tokenizador compartilhado ByteLevel BPE `8.192`, `L=512` no treino).

## Comparativo Geral

| Dimensão | `v06` (`dgx_v06_pth_tinystories`) | `v07` (`dgx_v07_pth_tinystories_modern`) | `v08` (`dgx_v08_pth_tinystories_jin_hf`) | `v09-M` (`dgx_v09_pth_tinystories_m_teacher`) |
| :--- | :--- | :--- | :--- | :--- |
| **Objetivo** | Paridade 1:1 com `dgx_06` TensorFlow | Modernização arquitetural + estabilidade `w8a8` | Escala do corpo + GQA + contrato nativo de KV-cache | **Modelo Professor (Chinchilla)** p/ futura destilação |
| **Camadas (Enc / Dec)** | `2E / 2D` | `4E / 2D` (*Deep Encoder, Shallow Decoder*) | `6E / 2D` (*Deep Encoder, Shallow Decoder*) | **`6E / 6D`** (Decoder profundo) |
| **Dimensão / Heads** | `d=128`, `H=4` (MHA, `D=32`) | `d=128`, `H=4` (MHA, `D=32`) | `d=128`, `H=4`, `kv=2` (**GQA 2:1**, `D=32`) | **`d=384`, `H=6`, `kv=3` (GQA 2:1, `D=64`)** |
| **Normalização** | Post-LN `LayerNorm(1e-6)` | Pre-Norm `RMSNorm(1e-6)` + `RMSNorm` final | Pre-Norm `RMSNorm(1e-6)` + `RMSNorm` final | Pre-Norm `RMSNorm(1e-6)` + `RMSNorm` final |
| **Posição** | PE sinusoidal aditivo | `RoPE` (half-split no self-attention) | `RoPE` com `start_pos` incremental | `RoPE` com `start_pos` incremental |
| **FFN** | `ReLU` (`256`, 2 proj com bias) | `SwiGLU` (`256`, 3 proj sem bias) | `SwiGLU` (`384`, 3 proj sem bias) | **`SwiGLU` (`1024`, 3 proj sem bias)** |
| **QK-Norm** | Não | Sim (`RMSNorm(32)` per-head) | Sim (`RMSNorm(32)` per-head) | Sim (`RMSNorm(64)` per-head) |
| **Bias & Weight Tying** | Com bias + 3-way tying | Sem bias + 3-way tying | Sem bias + 3-way tying | Sem bias + 3-way tying |
| **Inferência Greedy** | Recalcula prefixo a cada token | Recalcula prefixo a cada token | **KV-cache explícito (`encode_kv` + `decode_step`)** | **KV-cache explícito (`encode_kv` + `decode_step`)** |
| **Parâmetros (Corpo / Total)** | `662.528` / **`1.719.296`** | `1.116.672` / **`2.165.248`** | `1.674.368` / **`2.722.944`** | `22.132.992` / **`25.278.720`** |
| **Otimizador / LR** | `Adam` + Noam (`warmup=2k`) | `AdamW(fused)` + Cosine (`1.5e-3→1e-4`) | `AdamW(fused)` + Cosine (`1.5e-3→1e-4`) | `AdamW(fused)` + Cosine (`8e-4→3e-5`, `warmup=4k`) |
| **Regularização** | `dropout=0.1`, CE pura | `dropout=0.05`, `ls=0.05`, `wd=0.01`, `clip=1.0` | `dropout=0.05`, `ls=0.05`, `wd=0.01`, `clip=1.0` | `dropout=0.1`, **`ls=0.0`** (KD), `wd=0.05`, `clip=1.0` |
| **Orçamento / Tempo H100** | `200k` steps (`79,8 min`, `42,0 step/s`) | `100k` steps (`42,9 min`, `40,4 step/s`) | `100k` steps (`56,2 min`, `~30 step/s`) | `100k` steps (`4h 15m`, `~6,6 step/s`) |

---

## Resultados Medidos (Conjunto de Teste Completo — `21.990` pares)

| Modelo | Status | Val Loss | Test Loss | Test PPL | Test Acc | BLEU / chrF (200) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v06`** | Treinado + ESP-DL validado | `0.4180` | `0.3927` | `1.4810` | `89.77%` | `72.78 / 81.57` *(20, L=64)* |
| **`v07` base (FP32/BF16)** | Treinado + ESP-DL validado | `0.3542` | `0.3344` | `1.3971` | `92.03%` | `68.59 / 79.01` |
| **`v07` QAT (`FakeQuant w8a8`)** | Treinado + ESP-DL validado (`+8k` steps, `13,3 min`) | `0.3139` | `0.2945` | `1.3425` | `91.95%` | `67.86 / 78.49` |
| **`v08` base (FP32/BF16)** | Treinado + ESP-DL KV-cache validado | `0.3343` | `0.3154` | `1.3708` | `92.46%` | `69.28 / 79.38` |
| **`v08` QAT (`FakeQuant w8a8`)** | **Validado no ESP32-S3 (`23–25,6 tok/s`)** | `0.2960` | `0.2774` | `1.3197` | `92.34%` | `68.77 / 79.02` |
| **`v09-M` Teacher (FP32/BF16)** | **Treinado (Campeão Absoluto 🏆)** | **`0.1381`** | **`0.1284`** | **`1.1370`** | **`95.70%`** | **`74.40 / 82.38`** |

---

## Evolução Resumida

1. **`v06`:** provou paridade 1:1 com o `dgx_06` TensorFlow (`89.77%` vs. `89.89%`) com `38%` menos tempo de treino e validou a cadeia PyTorch → ONNX → ESP-PPQ → ESP-DL (`w8a8` `3,84 MB`, `BLEU 72.76`; `w8a16` `5,93 MB`, `BLEU 72.77`).
2. **`v07`:** elevou a acurácia em **`+2,26 pp`** (`89.77% → 92.03%`) em quase metade do tempo (`42,9 min`) e validou a exportação ESP-DL (`opset 23`, `RMSNormalization` nativo, embedding `INT8` em `w8a16`): **`v07 base w8a16`** atingiu `BLEU 77.24` / `Acc 87.62%` em `4,43 MB` (`L=64`), e **`v07 QAT w8a8`** atingiu `BLEU 74.75` / `Acc 86.43%` em `4,34 MB` (`+6,44` BLEU sobre PTQ puro `68.31`, superando o `v06 onnx_fp32`).
3. **`v08` (Campeão Embarcado ESP32-S3 🏆):** ampliou o corpo em `+50%` (`6E/2D`, `SwiGLU=384`) mantendo `d=128` e reduziu o KV-cache pela metade via GQA `4/2` (`32 KiB` INT8 em `L=64`), atingindo `92.46%` Acc (`base`) e `92.34%` Acc (`QAT w8a8`). Exportado para **ESP-DL `3.3.18`** sem `Gather`/`Split`, com embedding externa única (`emb_table.bin`, `1,00 MB`) e `RMSNorm` `scale` em `FP32` (`3,89 MB` total em `w8a8`), **validado em hardware no ESP32-S3 N16R8** a **`23,4 – 25,6 tok/s`** (`enc ~269 ms`, `dec ~39–43 ms/tok`, `14,8×` mais rápido que TFLM `v6`), **`3,85 MB` PSRAM livre**, `Decoder self-test: OK` bit-exact.
4. **`v09-M` Teacher (Campeão Absoluto 🏆):** escalado ao ponto Chinchilla (`25,28M` params, `6E/6D`, `d=384`, GQA `6/3`, `SwiGLU=1024`, `label_smoothing=0.0`, `dropout=0.1`, `wd=0.05`) em `4h 15m` na H100 — **`Test Loss 0.1284`** (`-59,3%` vs `v08`), **`Test PPL 1.1370`**, **`Test Acc 95.70%`** (`+3,24 pp`), **`BLEU 74.40 / chrF 82.38`** (`+5,12` BLEU), zero overfitting (`train 0.1245 / val 0.1381 / test 0.1284`), pronto para destilação (Sequence-Level KD + Online Logit KD) em modelos embarcados.
