# DGX v07 Modern (PyTorch) — Plano de Implementação (Transformer TinyStories EN→PT-BR)

> **Status:** Implementado — pronto para `tests/test_sanity.py`, teste piloto ONNX → ESP-DL e treino na H100.

## Objetivo

Evoluir a arquitetura e o protocolo de treino da `v6` (`1,72M` params, `Test Acc 89.89%`, `Test Loss 0.3871`) para melhorar:
1. **Qualidade de tradução** em frases simples e parágrafos (`L=64/128`), mantendo o custo por token do Decoder quase idêntico ao da `v6` no ESP32-S3.
2. **Quantizabilidade (`w8a8` / `w8a16` no ESP-DL):** atacar a causa raiz dos outliers de ativação que degradaram o `w8a8` estático na `v6`.
3. **Eficiência na H100:** reduzir tempo de treino com `100k` steps (Cosine Decay) + gargalos de throughput eliminados.

---

## 1. Arquitetura Planejada (`2.165.248` params — `~2,17M`)

| Componente | `v6` (baseline) | `v7` (planejada) | Justificativa |
| :--- | :--- | :--- | :--- |
| **Profundidade (Enc / Dec)** | `2 / 2` | **`4 / 2`** (*Deep Encoder, Shallow Decoder*) | Encoder roda 1×/frase (+2× capacidade de leitura); Decoder mantém 2 camadas |
| **Dimensão / Heads** | `d=128`, `H=4` (`D=32`) | **`d=128`, `H=4` (`D=32`)** | `D=32` múltiplo de 16 (PIE SIMD) e par (exigência do `RoPE`) |
| **Normalização** | Post-LN `LayerNorm(1e-6)` | **Pre-Norm `RMSNorm(1e-6)`** + `RMSNorm` final no Enc e Dec | Sem cálculo de média (mais rápido no ESP32), controla norma dos residuais, op nativo `RMSNormalization` no ESP-DL |
| **Posição** | PE sinusoidal aditivo | **`RoPE`** no self-attention do Enc e Dec (cross-attention sem RoPE) | Melhor generalização de comprimento (`L=64/128/512`); op `RotaryEmbedding` (ou decomposição básica) suportado no ESP-DL |
| **FFN** | `ReLU` (`ffn=256`, 2 proj) | **`SwiGLU`** (`ffn=256`, 3 proj sem bias) | Maior expressividade (+50% MACs no FFN, ~`+12% a +17%` nas projeções do Decoder; `ffn=176` no Decoder empata MACs da `v6` se latência for prioridade); `Swish` nativo no ESP-DL |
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
| **Loss (treino vs. eval)** | CE padrão | **Label Smoothing `0.05` no treino**; **`0.0` na validação e teste** | Regulariza sem penalizar PPL; mantém `val_loss` / `test_loss` comparáveis à `v6` |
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

## 4. Execução

### 1. Sanity check pré-treino (CPU, `< 5s`)
```bash
python3 pytorch_exp/dgx/dgx_v07_pth_tinystories_modern/tests/test_sanity.py
```

### 2. Treinamento via Jupyter (DGX)
Abra `training_notebook.ipynb`, ajuste `CUDA_VISIBLE_DEVICES` na célula 1 conforme `nvidia-smi` e execute as células em ordem.

### 3. Treinamento via CLI (DGX ou local)
```bash
python3 -u pytorch_exp/dgx/dgx_v07_pth_tinystories_modern/train.py --gpu 1
```
TensorBoard fica ativo por padrão em `checkpoints/<subdir>/tb_logs/` (`--no-tensorboard` para desativar).

### 4. Reavaliação standalone do `best_model.pt`
```bash
python3 -u pytorch_exp/dgx/dgx_v07_pth_tinystories_modern/evaluate.py --gpu 1
```
Imprime `10` amostras traduzidas e calcula `BLEU`/`chrF` sobre `200` amostras do teste (`--num-bleu-samples`), gravando em `results.json`.

### 5. Fine-tuning QAT opcional (somente se PTQ degradar)
Abra [`qat/qat_notebook.ipynb`](qat/qat_notebook.ipynb) (usa [`qat/qat_utils.py`](qat/qat_utils.py) com quantização simétrica potência-de-2 `ROUND_HALF_UP` alinhada ao ESP-DL, cobrindo `Embedding`, `Linear`, `SwiGLU` e `Q/K/V` da atenção, preservando as escalas EMA do melhor checkpoint e exportando `model_state_dict` limpo `strict=True`).

## 5. Próximos Passos

1. Rodar `tests/test_sanity.py` no ambiente PyTorch.
2. Validar exportação piloto ONNX → ESP-PPQ → ESP-DL (`--pilot`) para confirmar compatibilidade de `RMSNorm`, `RoPE`, `SwiGLU` e `QK-Norm` antes do treino longo.
3. Treinar no DGX H100 (`100k` steps) acompanhando pelo TensorBoard e comparar `val_loss`, `test_loss`, `test_accuracy`, `BLEU` e `chrF` contra `dgx_06`.
4. Exportar e quantizar para ESP-DL (`w8a16` e `w8a8`) para embarque no ESP32-S3.
