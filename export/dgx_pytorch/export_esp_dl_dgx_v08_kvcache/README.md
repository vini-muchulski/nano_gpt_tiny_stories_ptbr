# Exportação PyTorch → ONNX → ESP-PPQ → ESP-DL com KV-Cache (`dgx_v08_pth_tinystories_jin_hf`)

Pipeline autocontida para exportar o Transformer PyTorch **`dgx_v08_pth_tinystories_jin_hf`** (`6E / 2D`, `d_model=128`, **GQA 2:1 `H=4, kv_heads=2`**, `SwiGLU=384`, Pre-Norm `RMSNorm`, `RoPE`, `QK-Norm`, sem bias, `vocab=8192` ByteLevel, **`2.722.944` params** — compatível com `best_model_base.pt` e `best_model_qat_w8a8.pt`) em grafos estáticos **EncoderKV** e **DecoderKVStep (1 token por passo)** para **ESP-DL (`3.3.18`)** no ESP32-S3.

## Contrato dos Grafos (KV-Cache Explícito sem `Gather`/`Split`, `L=64`)

- **Compatibilidade 100% stock com `espressif/esp-dl ==3.3.18`:**
  - Sem `Gather` dinâmico (`dl_module_gather.hpp` exige `indices` constante) — embeddings pré-escalados (`embedding.weight * sqrt(128)`) exportados em `emb_table.bin` único (`1,00 MB` INT8 PoT, eliminando duplicação entre Encoder e Decoder e economizando `~1 MB` de PSRAM).
  - Sem `Split` no RoPE (`dl_module_split.hpp` trata `num_outputs` como tamanho de fatia) — substituído por `Slice` com limites constantes explícitos (`0:16` e `16:32`).
  - GQA sem `Expand` / `Tile` (reshape 4D `[1, 2, 2*q_len, 32]`) e `RMSNormalization` nativo (`opset 23`).
- **`encoder.onnx` / `enc_esp32s3_{mode}.espdl` (roda 1× por tradução):**
  - Entradas: `encoder_embeds [1, 64, 128]`, `encoder_attn_bias [1, 1, 1, 64]` (`float32`).
  - Saídas: `cross_k_0, cross_v_0, cross_k_1, cross_v_1` (`[1, 2, 64, 32]` cada — já projetados e com `k_norm` aplicado).
- **`decoder.onnx` / `dec_esp32s3_{mode}.espdl` (roda 1× por token gerado):**
  - Entradas (`13`): `token_embed [1, 1, 128]`, `rope_cos [1, 1, 1, 16]`, `rope_sin [1, 1, 1, 16]`, `self_attn_bias [1, 1, 1, 64]`, `cross_attn_bias [1, 1, 1, 64]`, e para cada camada `i ∈ {0, 1}`: `past_self_k_{i}, past_self_v_{i} [1, 2, 63, 32]`, `cross_k_{i}, cross_v_{i} [1, 2, 64, 32]`.
  - Saídas (`5`): `logits [1, 8192]`, `new_self_k_0, new_self_v_0, new_self_k_1, new_self_v_1` (`[1, 2, 1, 32]` cada).
  - Atualização de cache no host/firmware: escrever `new_self_k/v_{i}` na fatia `[:, :, step, :]` de `past_self_k/v_{i}` (sem `ScatterND` no grafo).
  - Máscara `self_attn_bias`: `0.0` em `0..step-1` e na última coluna `63` (onde `new_self_k/v` é concatenado); `-20.0` em `step..62`.

## Estrutura

| Arquivo | Função |
|---|---|
| `model_export.py` | Wrappers estáticos `EncoderKVExportModule` e `DecoderKVStepExportModule` + `TransformerStateContainer` (`strict=True` em base e QAT) e `reference_forward` para prova de equivalência do KV-cache |
| `data_utils.py` | Streaming Parquet deduplicado, utilitários de KV-cache (`init_empty_self_kv_cache`, `update_self_kv_cache_inplace`, `build_self_attn_bias`, `build_decoder_step_tensors`) |
| `export_onnx.py` | Exporta `encoder.onnx` e `decoder.onnx` (`opset 23`), valida equivalência KV-cache vs full-sequence (`atol=1e-4`), audita operadores ESP-DL e verifica paridade PyTorch vs ONNX Runtime |
| `quantize_espdl.py` | Gera amostras reais de calibração populando o KV-cache via ONNX Runtime FP32, quantiza via `espdl_quantize_onnx` (`w8a8`, `w8a16` com `node_embedding` em `INT8`, `w16a16`, `none`) e grava `espdl_manifest.json` |
| `evaluate_espdl.py` | Avalia `onnx_fp32` vs simulação `TorchExecutor` (ESP-PPQ) com loop incremental de KV-cache (`Loss`, `PPL`, `Acc`, `BLEU`, `chrF` e traduções greedy) |
| `assets/` | `best_model_base.pt`, `best_model_qat_w8a8.pt`, `tokenizer.json` |

## Ambiente

```bash
source .venv_espdl/bin/activate
```

## Execução

### 1. `v08` base (`len64_base`)
```bash
rm -rf export/dgx_pytorch/export_esp_dl_dgx_v08_kvcache/artifacts_espdl/len64_base && \
{
echo "=== v08 BASE KV-CACHE (len64_base) ===" && \
python3 -u export/dgx_pytorch/export_esp_dl_dgx_v08_kvcache/export_onnx.py \
  --weights export/dgx_pytorch/export_esp_dl_dgx_v08_kvcache/assets/best_model_base.pt \
  --seq-len 64 \
  --output-dir export/dgx_pytorch/export_esp_dl_dgx_v08_kvcache/artifacts_espdl/len64_base && \
python3 -u export/dgx_pytorch/export_esp_dl_dgx_v08_kvcache/quantize_espdl.py \
  --onnx-dir export/dgx_pytorch/export_esp_dl_dgx_v08_kvcache/artifacts_espdl/len64_base \
  --modes w8a8 w8a16 \
  --calib-samples 128 \
  --decoder-steps-per-sample 2 && \
python3 -u export/dgx_pytorch/export_esp_dl_dgx_v08_kvcache/evaluate_espdl.py \
  --onnx-dir export/dgx_pytorch/export_esp_dl_dgx_v08_kvcache/artifacts_espdl/len64_base \
  --modes w8a8 w8a16
} 2>&1 | tee export/dgx_pytorch/export_esp_dl_dgx_v08_kvcache/assets/results.txt
```

### 2. `v08` QAT `w8a8` (`len64_qat_w8a8`)
```bash
rm -rf export/dgx_pytorch/export_esp_dl_dgx_v08_kvcache/artifacts_espdl/len64_qat_w8a8 && \
{
echo "=== v08 QAT w8a8 KV-CACHE (len64_qat_w8a8) ===" && \
python3 -u export/dgx_pytorch/export_esp_dl_dgx_v08_kvcache/export_onnx.py \
  --weights export/dgx_pytorch/export_esp_dl_dgx_v08_kvcache/assets/best_model_qat_w8a8.pt \
  --seq-len 64 \
  --output-dir export/dgx_pytorch/export_esp_dl_dgx_v08_kvcache/artifacts_espdl/len64_qat_w8a8 && \
python3 -u export/dgx_pytorch/export_esp_dl_dgx_v08_kvcache/quantize_espdl.py \
  --onnx-dir export/dgx_pytorch/export_esp_dl_dgx_v08_kvcache/artifacts_espdl/len64_qat_w8a8 \
  --modes w8a8 w8a16 \
  --calib-samples 128 \
  --decoder-steps-per-sample 2 && \
python3 -u export/dgx_pytorch/export_esp_dl_dgx_v08_kvcache/evaluate_espdl.py \
  --onnx-dir export/dgx_pytorch/export_esp_dl_dgx_v08_kvcache/artifacts_espdl/len64_qat_w8a8 \
  --modes w8a8 w8a16
} 2>&1 | tee -a export/dgx_pytorch/export_esp_dl_dgx_v08_kvcache/assets/results.txt
```

## Resultados Medidos (`L=64`, KV-Cache sem `Gather`/`Split`, `RMSNorm scale FP32`, `opset 23`, calibração real 128 amostras)

- **Equivalência KV-cache vs full-sequence:** `parity_ok: true` (`max_abs_diff = 7.63e-6`).
- **Paridade PyTorch vs ONNX Runtime:** `parity_ok: true` (`max_abs_diff <= 3.89e-5`), `0` ops fora da matriz ESP-DL (`encoder`: `340` ops / `27` `RMSNormalization` / `24` `Slice`; `decoder`: `137` ops / `19` `Gemm` / `8` `Slice` / `4` `Transpose`).
- **`RMSNormalization` `scale` em `FP32`:** exigido pelo kernel `rmsnorm_*_f32w` do `espressif/esp-dl ==3.3.18` (`+9,6 KB` totais; validado com `Decoder self-test: OK` bit-exact na placa).
- Avaliação sobre 40 pares de teste (teacher-forced, `2.520` tokens) e 20 pares de teste (geração greedy `BLEU`/`chrF`), incluindo `emb_table.bin` (`1,00 MB` INT8 PoT, `exp=-2`) no tamanho total.

| Checkpoint / Variante | Total (`.espdl` + `emb_table.bin`) | Loss | PPL | Acc | BLEU | chrF |
|---|---:|---:|---:|---:|---:|---:|
| **`v08` base** `onnx_fp32` | 15,05 MB | 0.6032 | 1.8279 | 88.65% | 76.78 | 84.02 |
| **`v08` base** `w8a8` | **3,89 MB** | 0.6568 | 1.9286 | 87.70% | **75.89** | **83.84** |
| **`v08` base** `w8a16` | **3,95 MB** | 0.6089 | 1.8383 | 88.29% | 75.67 | 83.44 |
| **`v08` QAT `w8a8`** `onnx_fp32` | 15,05 MB | 0.5791 | 1.7845 | 88.37% | 74.78 | 82.75 |
| **`v08` QAT `w8a8` (`w8a8`)** *(Validado no ESP32-S3)* | **3,89 MB** | **0.6338** | **1.8848** | **86.83%** | **74.83** | **83.63** |
| **`v08` QAT `w8a8` (`w8a16`)** | **3,95 MB** | **0.5832** | **1.7918** | **88.41%** | **75.86** | **83.38** |

### Conclusões de Deploy (ESP32-S3 — Validado em Hardware)
- **Principal (`Full INT8` + KV-cache):** `len64_qat_w8a8 / w8a8` (`3,89 MB` totais: `1,40 MB` enc + `1,55 MB` dec + `1,00 MB` `emb_table.bin`) — rodando em hardware no ESP32-S3 N16R8 a **`23,4 – 25,6 tok/s`** (`enc ~269 ms`, `dec ~39–43 ms/tok`, `3,85 MB` PSRAM livre, `Decoder self-test: OK`).
- **Alternativa (`W8A16` + KV-cache):** `len64_qat_w8a8 / w8a16` (`3,95 MB` totais, `Loss 0.5832`, `Acc 88.41%`, `BLEU 75.86`) — menor Loss e maior Acc entre todas as versões quantizadas.
- Usar `--no-test-values` na geração final para remover vetores de teste dos `.espdl`.
