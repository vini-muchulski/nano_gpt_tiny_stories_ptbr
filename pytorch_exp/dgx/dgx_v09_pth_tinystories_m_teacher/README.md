# DGX v09-M Teacher (PyTorch) — Transformer 25,3M TinyStories EN→PT-BR

> **Status:** CONCLUÍDO — Treinado na H100 (`100k` steps, `4h 15min`), novo teto absoluto do repositório (**`Test Loss 0.1284`**, **`Test PPL 1.1370`**, **`Test Acc 95.70%`**, **`BLEU 74.40 / chrF 82.38`** em `200` histórias), zero overfitting e pronto como professor para destilação.

## Objetivo

Treinar um modelo professor `~9,3×` maior que o `v08` (`2,72M` params) sobre os `2.106.738` pares válidos de treino (`~480M` tokens alvo PT-BR, `~19,0` tokens/param por época), mantendo compatibilidade exata de tokenizador e contrato de KV-cache:

1. **Capacidade no ponto Chinchilla (`25,28M` params):** `6E / 6D`, `d_model=384`, `SwiGLU=1024` (`2,67×d`, múltiplo de `64` para Tensor Cores), eliminando o gargalo do decoder raso (`2 → 6` camadas) do modelo embarcado.
2. **GQA 2:1 (`num_heads=6`, `num_kv_heads=3`, `head_dim=64`):** corta o KV-cache e a banda de leitura de K/V pela metade, acelerando futura geração com beam search (Sequence-Level KD).
3. **Pronto para Logit KD:** mantém o mesmo `ByteLevel BPE 8.192` da raiz (`tokenizers/bpe_bytelevel_8k_bilingual/tokenizer.json`) e treina com **`label_smoothing=0.0`** para preservar a distribuição relativa dos logits secundários (*dark knowledge*).

---

## 1. Arquitetura (`25.278.720` params — `~25,3M`)

| Componente | `v08` (Student ESP32-S3) | `v09-M` (Teacher) | Impacto |
| :--- | :--- | :--- | :--- |
| **Profundidade (Enc / Dec)** | `6 / 2` | **`6 / 6`** | Decoder `3×` mais profundo p/ fluência e concordância em PT-BR |
| **Dimensão / Heads** | `d=128`, `H=4`, `kv=2` (`D=32`) | **`d=384`, `H=6`, `kv=3` (GQA 2:1, `D=64`)** | `3×` largura e `head_dim=64` ótimo p/ RoPE e SDPA |
| **FFN** | `SwiGLU(384)` | **`SwiGLU(1024)`** (sem bias) | `+7×` capacidade de FFN por camada |
| **Norm / Posição / Atenção** | Pre-Norm `RMSNorm` + `RoPE` + `QK-Norm` | **Mantidos** (`norm_eps=1e-6`, `rope_theta=10000`) | Estabilidade comprovada em `BF16` |
| **Bias & Tying** | Sem bias + 3-way tying (`8192`) | **Mantidos** (`8192`, mesmo cache `memmap`) | Alinhamento 1:1 de logits p/ destilação |
| **Parâmetros (Emb / Corpo / Total)** | `1,05M` / `1,67M` / `2,72M` | **`3,15M` / `22,13M` / `25,28M`** | `19,0` tokens alvo / param por época |

### Detalhamento de Parâmetros
- **Embedding (3-way tied, sem bias):** `8.192 × 384 = 3.145.728`
- **Encoder (6 camadas):** `6 × [442.368 (GQA 6/3) + 1.179.648 (SwiGLU 1024) + 896 (RMSNorm + QK-Norm)] = 9.737.472`
- **Decoder (6 camadas):** `6 × [884.736 (self+cross GQA 6/3) + 1.179.648 (SwiGLU 1024) + 1.408 (RMSNorm + QK-Norm)] = 12.394.752`
- **Normas finais (Enc + Dec):** `2 × 384 = 768`
- **Total geral:** **`25.278.720` params**

---

## 2. Otimização e Treinamento

- **Otimizador:** `AdamW(betas=(0.9, 0.95), eps=1e-8, weight_decay=0.05, fused=True)` (`weight_decay=0.0` em `Embedding` e `RMSNorm`).
- **Schedule:** Linear warmup (`4.000`) + Cosine Decay (`peak_lr=8e-4 → min_lr=3e-5`), `max_steps=100_000`, `eval_every_steps=5_000`, `early_stopping_patience=6`.
- **Regularização:** `label_smoothing=0.0` (preserva *dark knowledge*), `dropout=0.1`, `grad_clip_norm=1.0`.
- **H100:** `bfloat16`, `batch_size=128`, `eval_batch_size=128`, SDPA causal FlashAttention-2, `CompiledTrainStep` (`forward + loss`), DataLoader em lote `int16`, TensorBoard ativo (`tb_logs/`).
- **Avaliação:** `Test Loss`/`PPL`/`Acc` no teste completo (`21.990` pares) + `BLEU`/`chrF` em `200` traduções greedy via `encode_kv` + `decode_step` (imprimindo `10` exemplos).

---

## 3. Execução

### 1. Sanity check pré-treino (CPU, `< 5s`)
```bash
python3 pytorch_exp/dgx/dgx_v09_pth_tinystories_m_teacher/tests/test_sanity.py
```
Valida `25.278.720` params, GQA `6/3`, `6E/6D`, paridade numérica (`atol=1e-5`) entre `forward()` e `encode_kv()` + `decode_step()`, Cosine LR (`8e-4 → 3e-5`), dataset `int16`, overfit e tokenizador.

### 2. Treinamento via Jupyter (DGX)
Abra [`training_notebook.ipynb`](training_notebook.ipynb), ajuste `CUDA_VISIBLE_DEVICES` na célula 1 conforme `nvidia-smi` e execute as células em ordem.

### 3. Treinamento via CLI (DGX)
```bash
python3 -u pytorch_exp/dgx/dgx_v09_pth_tinystories_m_teacher/train.py --gpu 0
```

---

## 4. Resultados Medidos (H100 80GB, Teste Completo — `21.990` pares)

- **Treinamento (`100k` steps, `6,08` épocas equiv., `4h 15m`, `~6,6 step/s` em H100 compartilhada):**
  - `20/20` validações com `best=SIM` até `best_step = 100.000` (já superou o `v08` final no `step 10.000`: `val_loss=0.2453`, `val_acc=92.80%`).
  - Zero overfitting: `train_loss=0.1245` (`95.74%`) vs `val_loss=0.1381` (`95.41%`) vs **`test_loss=0.1284` (`95.70%`)**.
- **Métricas finais (`results.json`):**
  - **`Val Loss`:** `0.1381`
  - **`Test Loss`:** **`0.1284`** (`-59,3%` vs `v08` `0.3154`)
  - **`Test PPL`:** **`1.1370`** (vs `v08` `1.3708`)
  - **`Test Acc`:** **`95.70%`** (`+3,24 pp` / `-43%` taxa de erro vs `v08` `92.46%`)
  - **`BLEU / chrF` (`200` histórias, greedy via KV-cache):** **`74.40 / 82.38`** (`+5,12` BLEU / `+3,00` chrF vs `v08` `69.28 / 79.38`).
