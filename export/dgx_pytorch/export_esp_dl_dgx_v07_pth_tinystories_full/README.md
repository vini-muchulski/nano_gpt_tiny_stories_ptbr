# Exportação PyTorch → ONNX → ESP-PPQ → ESP-DL (`dgx_v07_pth_tinystories_modern`)

Pipeline autocontida para exportar o Transformer Moderno PyTorch **`dgx_v07_pth_tinystories_modern`** (`4E / 2D`, `d_model=128`, `H=4`, `SwiGLU=256`, Pre-Norm `RMSNorm`, `RoPE` congelado, `QK-Norm`, sem bias, `vocab=8192` ByteLevel, `2.165.248` params — compatível tanto com `best_model.pt` **base** quanto com `best_model.pt` **QAT `w8a8`**) em grafos estáticos **Encoder** e **DecoderStep**, calibrar/quantizar com **ESP-PPQ (`1.3.18`)** e gerar binários **`.espdl`** para **ESP-DL (`3.3.18`)** no ESP32-S3.

## Estrutura

| Arquivo | Função |
|---|---|
| `model_export.py` | Wrappers estáticos da arquitetura `v07` compatíveis com os 73 ops do ESP-DL (`nn.RMSNorm` → operador nativo `RMSNormalization` em opset 23, eliminando `Div`/`Sqrt` INT8 e `NaN` em `w8a8`; `RoPE` half-split congelado via `Split`/`Mul`/`Sub`/`Add`/`Concat`, `SwiGLU` sem bias, `QK-Norm` per-head, atenção explícita `-20.0`, `Gather` no `step_idx` antes do `Linear(128, 8192)`). Carga `strict=True` compatível com checkpoints base e QAT |
| `data_utils.py` | Streaming Parquet, splits deduplicados para calibração/teste sem vazamento e construção de tensores multi-input |
| `export_onnx.py` | Exporta `encoder.onnx` e `decoder.onnx` (opset 23), valida `onnx.checker`, audita operadores contra a matriz do ESP-DL e verifica paridade numérica PyTorch FP32 vs. ONNX Runtime |
| `quantize_espdl.py` | Quantiza `encoder.onnx` e `decoder.onnx` em cópia temporária via `espdl_quantize_onnx` (`w8a8`, `w8a16`, `w16a16`, `none` + despacho automático de `node_embedding` para `w8a8` em `w8a16` para economizar ~2 MB, desativável com `--keep-emb-int16`), gerando `.espdl`, `.info` e `espdl_manifest.json` |
| `evaluate_espdl.py` | Compara `onnx_fp32` vs. simulação `TorchExecutor` (ESP-PPQ) no conjunto de teste (`Loss`, `PPL`, `Acc`, `BLEU`, `chrF` e traduções greedy) |
| `requirements.txt` | Dependências fixadas conforme [docs/USING_ESPDL.md](../../../docs/USING_ESPDL.md) |

## Ambiente de Exportação

Reutiliza o mesmo `.venv_espdl` (Python 3.11, `esp-ppq==1.3.18`):
```bash
source .venv_espdl/bin/activate
```

## Execução (comparando `v07` base vs. `v07` QAT `w8a8`)

### 1. Copiar os assets para dentro da pasta (autocontida)
```bash
mkdir -p export/dgx_pytorch/export_esp_dl_dgx_v07_pth_tinystories_full/assets
cp pytorch_exp/dgx/dgx_v07_pth_tinystories_modern/checkpoints/transformer_2M_4e2d_d128_rmsnorm_rope_swiglu_qknorm_b128_bf16/best_model.pt \
   export/dgx_pytorch/export_esp_dl_dgx_v07_pth_tinystories_full/assets/best_model_base.pt
cp pytorch_exp/dgx/dgx_v07_pth_tinystories_modern/qat/checkpoints/transformer_2M_4e2d_d128_rmsnorm_rope_swiglu_qknorm_b128_bf16_qat_w8a8/best_model.pt \
   export/dgx_pytorch/export_esp_dl_dgx_v07_pth_tinystories_full/assets/best_model_qat_w8a8.pt
cp tokenizers/bpe_bytelevel_8k_bilingual/tokenizer.json \
   export/dgx_pytorch/export_esp_dl_dgx_v07_pth_tinystories_full/assets/tokenizer.json
```

### 2. Exportar, quantizar e avaliar **`v07` base** (`L=64`)
```bash
python3 export/dgx_pytorch/export_esp_dl_dgx_v07_pth_tinystories_full/export_onnx.py \
  --weights export/dgx_pytorch/export_esp_dl_dgx_v07_pth_tinystories_full/assets/best_model_base.pt \
  --seq-len 64 \
  --output-dir export/dgx_pytorch/export_esp_dl_dgx_v07_pth_tinystories_full/artifacts_espdl/len64_base

python3 export/dgx_pytorch/export_esp_dl_dgx_v07_pth_tinystories_full/quantize_espdl.py \
  --onnx-dir export/dgx_pytorch/export_esp_dl_dgx_v07_pth_tinystories_full/artifacts_espdl/len64_base \
  --modes w8a8 w8a16 w16a16 \
  --calib-samples 128 \
  --decoder-steps-per-sample 2

python3 export/dgx_pytorch/export_esp_dl_dgx_v07_pth_tinystories_full/evaluate_espdl.py \
  --onnx-dir export/dgx_pytorch/export_esp_dl_dgx_v07_pth_tinystories_full/artifacts_espdl/len64_base \
  --modes w8a8 w8a16 w16a16
```

### 3. Exportar, quantizar e avaliar **`v07` QAT `w8a8`** (`L=64`)
```bash
python3 export/dgx_pytorch/export_esp_dl_dgx_v07_pth_tinystories_full/export_onnx.py \
  --weights export/dgx_pytorch/export_esp_dl_dgx_v07_pth_tinystories_full/assets/best_model_qat_w8a8.pt \
  --seq-len 64 \
  --output-dir export/dgx_pytorch/export_esp_dl_dgx_v07_pth_tinystories_full/artifacts_espdl/len64_qat_w8a8

python3 export/dgx_pytorch/export_esp_dl_dgx_v07_pth_tinystories_full/quantize_espdl.py \
  --onnx-dir export/dgx_pytorch/export_esp_dl_dgx_v07_pth_tinystories_full/artifacts_espdl/len64_qat_w8a8 \
  --modes w8a8 w8a16 \
  --calib-samples 128 \
  --decoder-steps-per-sample 2

python3 export/dgx_pytorch/export_esp_dl_dgx_v07_pth_tinystories_full/evaluate_espdl.py \
  --onnx-dir export/dgx_pytorch/export_esp_dl_dgx_v07_pth_tinystories_full/artifacts_espdl/len64_qat_w8a8 \
  --modes w8a8 w8a16
```
