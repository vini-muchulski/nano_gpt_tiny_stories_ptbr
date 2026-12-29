# DGX v07 Modern (PyTorch) — Plano de Implementação (Transformer TinyStories EN→PT-BR)

> **Status:** Planejamento — código atual na pasta ainda é a cópia base da `v6` (`dgx_v06_pth_tinystories`) com TensorBoard ativo. As alterações abaixo serão implementadas após validação final do plano e teste piloto ONNX → ESP-DL.

## Objetivo

Evoluir a arquitetura e o protocolo de treino da `v6` (`1,72M` params, `Test Acc 89.89%`, `Test Loss 0.3871`) para melhorar:
1. **Qualidade de tradução** em frases simples e parágrafos (`L=64/128`), mantendo o custo por token do Decoder quase idêntico ao da `v6` no ESP32-S3.
2. **Quantizabilidade (`w8a8` / `w8a16` no ESP-DL):** atacar a causa raiz dos outliers de ativação que degradaram o `w8a8` estático na `v6`.
3. **Eficiência na H100:** reduzir tempo de treino com `100k` steps (Cosine Decay) + gargalos de throughput eliminados.

---

## 1. Arquitetura Planejada (`2.165.248` params — `~2,17M`)

| Componente | `v6` (baseline) | `v7` (planejada) | Justificativa |
| :--- | :--- | :--- | :--- |
| **Profundidade (Enc / Dec)** | `2 / 2` | **`4 / 2`** (*Deep Encoder, Shallow Decoder*) | Encoder roda 1×/frase (+2× capacidade de leitura); Decoder mantém 2 camadas (~`+2%` de latência total no ESP32-S3) |
| **Dimensão / Heads** | `d=128`, `H=4` (`D=32`) | **`d=128`, `H=4` (`D=32`)** | `D=32` múltiplo de 16 (PIE SIMD) e par (exigência do `RoPE`) |
| **Normalização** | Post-LN `LayerNorm(1e-6)` | **Pre-Norm `RMSNorm(1e-6)`** + `RMSNorm` final no Enc e Dec | Sem cálculo de média (mais rápido no ESP32), controla norma dos residuais, op nativo `RMSNormalization` no ESP-DL |
| **Posição** | PE sinusoidal aditivo | **`RoPE`** no self-attention do Enc e Dec (cross-attention sem RoPE) | Melhor generalização de comprimento (`L=64/128/512`); op `RotaryEmbedding` (ou decomposição básica) suportado no ESP-DL |
| **FFN** | `ReLU` (`ffn=256`, 2 proj) | **`SwiGLU`** (`ffn=256`, 3 proj sem bias) | Maior expressividade por FLOP; `Swish` nativo no ESP-DL |
| **Estabilidade de Atenção** | Sem normalização em Q/K | **QK-Norm** (`RMSNorm(head_dim=32)` por cabeça em Q e K) | Evita explosão de logits na atenção; reduz drasticamente outliers para quantização estática (`w8a8`/`w8a16`) |
| **Bias & Embeddings** | Com bias + 3-way tying | **Sem bias** nas projeções `Linear` + **3-way Weight Tying** (`vocab=8192`) | Elimina parâmetros redundantes e reduz faixa dinâmica |

### Detalhamento de Parâmetros
- **Embedding (3-way tied, sem bias na saída):** `8.192 × 128 = 1.048.576`
- **Encoder (4 camadas):** `4 × [4×128×128 (attn) + 2×32 (QK-Norm) + 3×128×256 (SwiGLU) + 2×128 (RMSNorm)] = 656.640`
- **Decoder (2 camadas):** `2 × [8×128×128 (self+cross attn) + 4×32 (QK-Norm) + 3×128×256 (SwiGLU) + 3×128 (RMSNorm)] = 459.776`
- **Normas finais (Enc + Dec):** `2 × 128 = 256`
- **Corpo total:** `1.116.672` (`+68,5%` sobre `662.528` da `v6`)
- **Total geral:** **`2.165.248` params** (`+445.952` params vs. `v6`; `~+0,45 MB` em INT8)

---

## 2. Otimização e Treinamento

| Hiperparâmetro | `v6` (baseline) | `v7` (planejada) | Observação |
| :--- | :--- | :--- | :--- |
| **Otimizador** | `Adam(0.9, 0.98, 1e-9)` | **`AdamW(betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01, fused=True)`** | `weight_decay=0.01` apenas em matrizes 2D; `0.0` em `RMSNorm` e `Embedding` |
| **LR Schedule** | Noam (`warmup=2000`) | **Linear warmup (`2.000`) + Cosine Decay** (`peak_lr=1.5e-3`, `min_lr=1e-4`) | Melhor aproveitamento do orçamento de steps |
| **Loss (treino vs. eval)** | CE padrão | **Label Smoothing `0.1` no treino**; **`0.0` na validação e teste** | Mantém `val_loss` / `test_loss` / `PPL` 100% comparáveis à `v6` |
| **Dropout** | `0.1` | **`0.05`** | Mantém regularização reutilizável para corpora menores com impacto mínimo em `~964M` tokens |
| **Grad Clipping** | `None` | **`grad_clip_norm = 1.0`** | Estabilidade com Cosine LR mais alto |
| **Orçamento de Steps** | `200.000` | **`100.000`** (`eval_every_steps=5_000`, `patience=6`) | Cosine decay entrega o polimento final sem a cauda longa do Noam |
| **Batch / Precisão** | `B=128`, `eval=256`, `BF16` | **`B=128`, `eval=256`, `BF16` + `torch.compile`** | Reutiliza o cache `memmap` de `dataset/processed/` |
| **Monitoramento** | `history.jsonl` + PNG | **TensorBoard ativo por padrão (`tb_logs/`)** + `history.jsonl` + PNG | Já implementado nesta pasta (`--no-tensorboard` para desativar) |

---

## 3. Otimizações de Throughput na H100

1. **SDPA nativo (`model.py`):** `is_causal=True` com `attn_mask=None` no self-attention do Decoder (FlashAttention-2 nativo); máscara aditiva `float` (`0.0` / `-inf`) no Encoder e Cross-Attention.
2. **DataLoader em lote + transferência `int16` (`data.py`):** leitura em bloco via `__getitems__`, envio `torch.int16` (`4×` menos tráfego PCIe) e conversão `.long()` na GPU.
3. **`AdamW(..., fused=True)` (`engine.py`):** atualização fundida dos tensores em CUDA.
4. **Fusão `forward + loss` no `torch.compile` (`engine.py`):** evita materializar `logits.float()` (`2,14 GB`/step) fora do grafo compilado.

---

## 4. Plano de Execução por Etapas

1. **Hiperparâmetros fechados:** `dropout_rate=0.05`, `QK-Norm` per-head (`RMSNorm(head_dim=32)`) em self-attention e cross-attention.
2. **Atualizar módulos em `dgx_v07_pth_tinystories_modern/`:**
   - `config.py`: `num_encoder_layers=4`, `num_decoder_layers=2`, `peak_lr`, `min_lr`, `weight_decay`, `label_smoothing`, `grad_clip_norm=1.0`, `max_steps=100_000`, `EXPERIMENT_NAME="dgx_v07_pth_tinystories_modern"`.
   - `model.py`: `RMSNorm`, `RotaryEmbedding` (RoPE), `SwiGLU`, `QK-Norm`, Pre-Norm Encoder/Decoder assimétricos, SDPA otimizado, `masked_loss_stats(..., label_smoothing=...)`.
   - `data.py`: `__getitems__` + transferência `int16`.
   - `engine.py`: `AdamW` com grupos de `weight_decay` + `fused=True`, Linear Warmup + Cosine Decay, `label_smoothing` apenas no treino, `forward + loss` compilados.
   - `tests/test_sanity.py`: atualizar testes para `2.165.248` params, 3-way tying, `RoPE`, `RMSNorm`, `SwiGLU`, `QK-Norm`, Cosine LR e overfit de 1 batch.
   - `training_notebook.ipynb`: sincronizar configuração `v7`.
3. **Validação pré-treino (CPU + Piloto ESP-DL):**
   - Rodar `tests/test_sanity.py`.
   - Criar/adaptar exportação piloto ONNX → ESP-PPQ → ESP-DL (`--pilot`, pesos aleatórios) para confirmar 100% de compatibilidade dos 73 operadores do ESP-DL antes de treinar na H100.
4. **Treino no DGX H100 (`100k` steps):** acompanhar via TensorBoard e comparar `val_loss`, `test_loss`, `test_accuracy`, `BLEU` e `chrF` contra `dgx_06`.
5. **Exportação e Quantização ESP-DL (`w8a16` e `w8a8`):** avaliar queda de `BLEU`/`chrF` e medir tamanho/arena finais para embarque no ESP32-S3.
