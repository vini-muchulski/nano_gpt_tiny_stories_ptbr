# DGX v08 GQA + KV-Cache (PyTorch) — Transformer TinyStories EN→PT-BR

> **Status:** CONCLUÍDO — Treinado na H100 (`base` `100k` steps + `QAT w8a8` `+8k` steps), novo melhor modelo do repositório (`Test Acc 92.46%` / `BLEU 69.28` base; `Test Acc 92.34%` / `BLEU 68.77` `FakeQuant w8a8`).

## Objetivo

Evoluir a `v7` (`2,17M` params, `Test Acc 92.03%`, `BLEU 68.59`, `QAT w8a8 Acc 91.95%`) incorporando os ganhos arquiteturais e de inferência embarcada inspirados em [`hf_source/`](hf_source/README.md) (`tiny-llm-esp32s3-3m`), mantendo o modelo dentro do orçamento de **ESP-DL `w8a8` + PSRAM (8 MB)** no ESP32-S3 N16R8:

1. **+50% de capacidade no corpo (`1,12M → 1,67M` params):** Encoder ampliado para `6` camadas (`6E / 2D`) e `SwiGLU` expandido para `384`, mantendo `d_model=128` e `vocab=8192` (sem inflar a duplicação do embedding nos `.espdl`).
2. **GQA 2:1 (`num_heads=4`, `num_kv_heads=2`, `head_dim=32`):** corta pela metade as projeções `W_k`/`W_v`, o tamanho do KV-cache (`32 KiB` INT8 em `L=64`, `64 KiB` em `L=128`) e a banda de leitura de `K/V` por token.
3. **Contrato nativo de KV-cache (`encode_kv` + `decode_step` de 1 token):** pré-computa `cross_k/v` das 2 camadas do Decoder uma única vez e decodifica token a token com `RoPE(start_pos=pos)` — mesmo contrato de fronteira de grafo usado em `model.espdl` com KV-cache externo.

---

## 1. Arquitetura (`2.722.944` params — `~2,72M`)

| Componente | `v7` (baseline) | `v8` (GQA + KV-Cache) | Impacto |
| :--- | :--- | :--- | :--- |
| **Profundidade (Enc / Dec)** | `4 / 2` | **`6 / 2`** (*Deep Encoder, Shallow Decoder*) | `+50%` profundidade no Encoder; Decoder mantém `2` camadas |
| **Dimensão / Heads** | `d=128`, `H=4` (MHA) | **`d=128`, `H=4`, `kv_heads=2` (GQA 2:1, `D=32`)** | `-50%` tamanho de `W_k`/`W_v` e `-50%` KV-cache (`self+cross`) |
| **FFN** | `SwiGLU(256)` | **`SwiGLU(384)`** (sem bias) | `+50%` capacidade de FFN por camada |
| **Norm / Posição / Atenção** | Pre-Norm `RMSNorm` + `RoPE` + `QK-Norm` | **Mantidos** (`RoPE` com `start_pos` incremental) | Estabilidade comprovada para `w8a8` |
| **Bias & Tying** | Sem bias + 3-way tying (`8192`) | **Mantidos** (`8192`, mesmo cache `memmap`) | Zero retrabalho de tokenizador/dados |
| **Parâmetros (Corpo / Total)** | `1,12M` / `2,17M` | **`1,67M` / `2,72M`** | `~4,8 MB` estimado em ESP-DL `w8a8` (cabe na PSRAM) |

### Detalhamento de Parâmetros
- **Embedding (3-way tied, sem bias):** `8.192 × 128 = 1.048.576`
- **Encoder (6 camadas):** `6 × [49.216 (GQA + QK-Norm) + 147.456 (SwiGLU 384) + 256 (RMSNorm)] = 1.181.568`
- **Decoder (2 camadas):** `2 × [98.432 (self+cross GQA + QK-Norm) + 147.456 (SwiGLU 384) + 384 (RMSNorm)] = 492.544`
- **Normas finais (Enc + Dec):** `2 × 128 = 256`
- **Total geral:** **`2.722.944` params**

---

## 2. Otimização e Treinamento

- **Otimizador:** `AdamW(betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01, fused=True)` (`weight_decay=0.0` em `Embedding` e `RMSNorm`).
- **Schedule:** Linear warmup (`2.000`) + Cosine Decay (`peak_lr=1.5e-3 → min_lr=1e-4`), `max_steps=100_000`, `eval_every_steps=5_000`.
- **Regularização:** `label_smoothing=0.05` no treino (`0.0` em val/teste), `dropout=0.05`, `grad_clip_norm=1.0`.
- **H100:** `bfloat16`, SDPA causal FlashAttention-2, `CompiledTrainStep` (`forward + loss`), DataLoader em lote `int16`, TensorBoard ativo (`tb_logs/`).
- **Avaliação:** `Test Loss`/`PPL`/`Acc` no teste completo (`21.990` pares) + `BLEU`/`chrF` em `200` traduções greedy via `encode_kv` + `decode_step` (imprimindo `10` exemplos).

---

## 3. Execução

### 1. Sanity check pré-treino (CPU, `< 5s`)
```bash
python3 pytorch_exp/dgx/dgx_v08_pth_tinystories_jin_hf/tests/test_sanity.py
```
Valida `2.722.944` params, GQA `4/2`, **paridade numérica exata (`atol=1e-5`) entre `forward()` e `encode_kv()` + `decode_step()`** (tanto no modelo limpo quanto no modelo QAT), Cosine LR, dataset `int16`, overfit e tokenizador.

### 2. Treinamento via Jupyter (DGX)
Abra [`training_notebook.ipynb`](training_notebook.ipynb), ajuste `CUDA_VISIBLE_DEVICES` na célula 1 conforme `nvidia-smi` e execute as células em ordem.

### 3. Treinamento via CLI (DGX ou local)
```bash
python3 -u pytorch_exp/dgx/dgx_v08_pth_tinystories_jin_hf/train.py --gpu 1
```

### 4. Fine-tuning QAT `w8a8` opcional (pós-treino)
Abra [`qat/qat_notebook.ipynb`](qat/qat_notebook.ipynb) após desligar o kernel do treino base (saídas 100% isoladas em `qat/`).

---

## 4. Resultados Medidos (H100 80GB, Teste Completo — `21.990` pares)

- **Custo (`FlopCounterMode`, `batch=1`):** `L=512`: `4.123 GFLOPs` (`2.061 GMACs`); `L=64`: `0.369 GFLOPs` (`0.185 GMACs`).
- **Base (`100k` steps, `56,2 min`, `~30 step/s`):** `best_step=100.000`, `Val Loss 0.3343`, **`Test Loss 0.3154`**, **`Test PPL 1.3708`**, **`Test Acc 92.46%`**, **`BLEU 69.28 / chrF 79.38`** (`200` amostras via `encode_kv` + `decode_step`).
- **QAT `w8a8` (`+8k` steps, `16,6 min`, `~8,0 step/s`, `111` observadores PoT, `label_smoothing=0.0`, `dropout=0.0`):**
  - Pré-QAT (`step 0`): `val_loss=0.3612`, `val_acc=91.54%` (`-0.46 pp` vs base FP32).
  - Pós-QAT FP32: `Test Loss 0.2696`, `Test PPL 1.3095`, `Test Acc 92.52%`.
  - **Pós-QAT `FakeQuant w8a8`:** `Val Loss 0.2960`, **`Test Loss 0.2774`**, **`Test PPL 1.3197`**, **`Test Acc 92.34%`**, **`BLEU 68.77 / chrF 79.02`** (`99,3%` do BLEU FP32; supera o `v7` base FP32).
