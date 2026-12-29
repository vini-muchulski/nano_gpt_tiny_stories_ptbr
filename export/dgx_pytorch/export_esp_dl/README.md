# Exportação PyTorch → ONNX → ESP-PPQ → ESP-DL (ESP32-S3)

Pipeline autocontida para exportar o Transformer PyTorch (`dgx_v06_pth_tinystories`, `d_model=128`, `L=2`, `H=4`, `FFN=256`, `vocab=8192` ByteLevel) em grafos estáticos **Encoder** e **DecoderStep**, calibrar/quantizar com **ESP-PPQ (`1.3.18`)** e gerar binários **`.espdl`** para **ESP-DL (`3.3.18`)** no ESP32-S3.

## Estrutura

| Arquivo | Função |
|---|---|
| `model_export.py` | Wrappers estáticos compatíveis com os 73 ops do ESP-DL (sem `Where`/`Cast`/`Not`/`Sin`/`Cos`/`Range`, atenção explícita com máscara aditiva `-20.0`, `PositionalEncoding` e máscara causal congelados, projeções `Gemm` 2D e `Gather` no `step_idx` antes do `Linear(128, 8192)`) |
| `data_utils.py` | Streaming Parquet, splits deduplicados para calibração/teste sem vazamento e construção de tensores multi-input |
| `export_onnx.py` | Exporta `encoder.onnx` e `decoder.onnx` (opset 18), valida `onnx.checker`, audita operadores contra a matriz do ESP-DL e verifica paridade numérica PyTorch FP32 vs. ONNX Runtime |
| `quantize_espdl.py` | Quantiza `encoder.onnx` e `decoder.onnx` em cópia temporária via `espdl_quantize_onnx` (`w8a8`, `w8a16`, `w16a16`, `none` + suporte a precisão mista via `--encoder-dispatch-json` / `--decoder-dispatch-json`), gerando `.espdl`, `.info` e `espdl_manifest.json` |
| `evaluate_espdl.py` | Compara `onnx_fp32` vs. simulação `TorchExecutor` (ESP-PPQ) no conjunto de teste (`Loss`, `PPL`, `Acc`, `BLEU`, `chrF` e traduções greedy) |
| `requirements.txt` | Dependências fixadas conforme [docs/USING_ESPDL.md](../../../docs/USING_ESPDL.md) |

## Ambiente de Exportação

```bash
uv venv .venv_espdl --python 3.11
source .venv_espdl/bin/activate
uv pip install --torch-backend cpu torch -r export/dgx_pytorch/export_esp_dl/requirements.txt
```

## Fluxo 1 — Exportação Piloto (antes de treinar 200k steps)

Valida operadores ONNX, quantização ESP-PPQ, tamanho em Flash/PSRAM e `model.test()` no ESP32-S3 usando pesos inicializados:

```bash
python3 export/dgx_pytorch/export_esp_dl/export_onnx.py --pilot --seq-len 64
python3 export/dgx_pytorch/export_esp_dl/quantize_espdl.py \
  --onnx-dir export/dgx_pytorch/export_esp_dl/artifacts_espdl/len64 \
  --modes w8a16 w8a8 \
  --calib-samples 32 \
  --synthetic-calib
```

## Fluxo 2 — Exportação de Produção (com `best_model.pt` treinado)

1. Copie `best_model.pt` para `export/dgx_pytorch/export_esp_dl/assets/best_model.pt` (ou passe o caminho em `--weights`).
2. Exporte e valide o ONNX FP32:

```bash
python3 export/dgx_pytorch/export_esp_dl/export_onnx.py \
  --weights export/dgx_pytorch/export_esp_dl/assets/best_model.pt \
  --seq-len 64
```

3. Calibre com dados reais deduplicados do treino e gere os `.espdl` (alvo `esp32s3`):

```bash
python3 export/dgx_pytorch/export_esp_dl/quantize_espdl.py \
  --onnx-dir export/dgx_pytorch/export_esp_dl/artifacts_espdl/len64 \
  --modes w8a16 w8a8 w16a16 \
  --calib-samples 128 \
  --decoder-steps-per-sample 2
```

4. Avalie qualidade no PC (`ONNX FP32` vs. simulação `ESP-PPQ`) antes de gravar na placa:

```bash
python3 export/dgx_pytorch/export_esp_dl/evaluate_espdl.py \
  --onnx-dir export/dgx_pytorch/export_esp_dl/artifacts_espdl/len64 \
  --modes w8a16 w8a8 w16a16
```

5. **Precisão mista seletiva (opcional):** se `w8a8` degradar e `w16a16` recuperar qualidade, inspecione o `error_report` do ESP-PPQ e passe um JSON mapeando `{"nome_exato_da_op": "w16a16"}` em `--encoder-dispatch-json` e/ou `--decoder-dispatch-json`. Para gerar o binário final sem vetores de teste embutidos (`model.test()`), adicione `--no-test-values`.
