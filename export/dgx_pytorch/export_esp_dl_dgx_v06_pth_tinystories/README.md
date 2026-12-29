# Exportação PyTorch → ONNX → ESP-PPQ → ESP-DL (`dgx_v06_pth_tinystories`)

Pipeline autocontida para exportar o Transformer PyTorch (`dgx_v06_pth_tinystories`, `d_model=128`, `L=2`, `H=4`, `FFN=256`, `vocab=8192` ByteLevel, `1.719.296` params) em grafos estáticos **Encoder** e **DecoderStep**, calibrar/quantizar com **ESP-PPQ (`1.3.18`)** e gerar binários **`.espdl`** para **ESP-DL (`3.3.18`)** no ESP32-S3.

## Estrutura

| Arquivo | Função |
|---|---|
| `model_export.py` | Wrappers estáticos compatíveis com os 73 ops do ESP-DL (sem `Where`/`Cast`/`Not`/`Sin`/`Cos`/`Range`, atenção explícita com máscara aditiva `-20.0`, `PositionalEncoding` e máscara causal congelados, projeções `Gemm` 2D e `Gather` no `step_idx` antes do `Linear(128, 8192)`) |
| `data_utils.py` | Streaming Parquet, splits deduplicados para calibração/teste sem vazamento e construção de tensores multi-input |
| `export_onnx.py` | Exporta `encoder.onnx` e `decoder.onnx` (opset 18), valida `onnx.checker`, audita operadores contra a matriz do ESP-DL e verifica paridade numérica PyTorch FP32 vs. ONNX Runtime |
| `quantize_espdl.py` | Quantiza `encoder.onnx` e `decoder.onnx` em cópia temporária via `espdl_quantize_onnx` (`w8a8`, `w8a16`, `w16a16`, `none` + suporte a precisão mista via `--encoder-dispatch-json` / `--decoder-dispatch-json`), gerando `.espdl`, `.info` e `espdl_manifest.json` |
| `evaluate_espdl.py` | Compara `onnx_fp32` vs. simulação `TorchExecutor` (ESP-PPQ) no conjunto de teste (`Loss`, `PPL`, `Acc`, `BLEU`, `chrF` e traduções greedy) |
| `requirements.txt` | Dependências fixadas conforme [docs/USING_ESPDL.md](../../../docs/USING_ESPDL.md) |

## Resultados Validados (`L=64`, `target="esp32s3"`)

**Origem:** `assets/best_model.pt` (`dgx_v06_pth_tinystories`, step `200.000`, `best_validation_loss = 0.4180`).  
**Calibração real:** `128` amostras deduplicadas do treino (`128` steps Encoder / `256` steps Decoder, `seed=42`).

### 1. Auditoria ONNX FP32 (opset 18)
- **Encoder (`encoder.onnx`, `5,14 MB`):** `59` ops, `0` ops fora da matriz ESP-DL, paridade PyTorch vs. ONNX Runtime `max_abs_diff = 2.14e-6`.
- **Decoder (`decoder.onnx`, `9,77 MB`):** `106` ops, `0` ops fora da matriz ESP-DL, paridade PyTorch vs. ONNX Runtime `max_abs_diff = 2.10e-5`.
- **Op types usados (10):** `Add`, `Gather`, `Gemm`, `LayerNormalization`, `MatMul`, `Mul`, `Relu`, `Reshape`, `Softmax`, `Transpose`.

### 2. Comparativo Quantizado (`ONNX FP32` vs. `TorchExecutor` ESP-PPQ)

Avaliação em `40` amostras teacher-forced (`2.520` tokens) e `20` amostras greedy (`BLEU`/`chrF`) do split de teste:

| Variante | Encoder | Decoder | Total `.espdl` | Loss | PPL | Acc | BLEU (20) | chrF (20) | 4 frases de teste |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`onnx_fp32`** | `5,14 MB` | `9,77 MB` | `14,92 MB` | `0.7103` | `2.0346` | `86.07%` | `72.78` | `81.57` | 4/4 perfeitas |
| **`w8a8`** | `1,31 MB` | `2,53 MB` | **`3,84 MB`** | `0.7511` | `2.1194` | `85.63%` | **`72.76`** | **`81.50`** | 3/4 perfeitas (frase 4 omitiu `"Começou a"`) |
| **`w8a16`** | `2,33 MB` | `3,60 MB` | **`5,93 MB`** | `0.7310` | `2.0772` | `85.60%` | **`72.77`** | **`81.68`** | **4/4 perfeitas** |
| **`w16a16`** | `2,58 MB` | `4,97 MB` | `7,55 MB` | `0.7110` | `2.0361` | `86.07%` | `72.77` | `81.58` | **4/4 perfeitas** |

*(Tamanhos da tabela incluem `export_test_values=True` para validação `model.test()` na placa.)*

### 3. Traduções de Amostra (`w8a16` / `w16a16` / `onnx_fp32` idênticas)
- `Once upon a time there was a little cat who loved to play in the park.` → `Era uma vez um pequeno gato que adorava brincar no parque.`
- `The boy opened the door and saw a big red ball waiting for him.` → `O menino abriu a porta e viu uma bola vermelha grande esperando por ele.`
- `Lily smiled and thanked her mom for the yummy cake.` → `Lívia sorriu e agradeceu à sua mãe pelo bolo delicioso.`
- `It started to rain, so they ran back inside the house.` → `Começou a chover, então correram de volta para dentro de casa.` (`w8a8`: ` chover, então correram de volta para dentro de casa.`)

### 4. Achados Técnicos
- **Fim do colapso `w8a8` do TFLite:** no TFLite Micro (`dgx_06`), `w8a8` per-tensor caía para `Acc 44.80%` / `BLEU 20.70`; no ESP-DL, `w8a8` preservou **`Acc 85.63%` / `BLEU 72.76`** em `3,84 MB` graças a `LayerNormalization` nativo e `Softmax` com saída `float32`.
- **Tamanho do `w8a16` (`5,93 MB`):** o `+2,09 MB` sobre `w8a8` vem de `embedding.weight` promovido para `INT16 [8192×128]` no `Gather` do Encoder e do Decoder (verificado nos `.info`). Para reduzir `~2 MB` mantendo ativações `INT16`, despache apenas o `Gather` do embedding para `w8a8` via `--encoder-dispatch-json` / `--decoder-dispatch-json`.

---

## Ambiente de Exportação

```bash
uv venv .venv_espdl --python 3.11
source .venv_espdl/bin/activate
uv pip install --torch-backend cpu torch -r export/dgx_pytorch/export_esp_dl_dgx_v06_pth_tinystories/requirements.txt
```

## Execução

1. Copie `best_model.pt` e `tokenizer.json` para `assets/`:
```bash
mkdir -p export/dgx_pytorch/export_esp_dl_dgx_v06_pth_tinystories/assets
cp pytorch_exp/dgx/dgx_v06_pth_tinystories/checkpoints/transformer_2M_d128_bpe8k_tied_b128_bf16/best_model.pt \
   export/dgx_pytorch/export_esp_dl_dgx_v06_pth_tinystories/assets/best_model.pt
cp tokenizers/bpe_bytelevel_8k_bilingual/tokenizer.json \
   export/dgx_pytorch/export_esp_dl_dgx_v06_pth_tinystories/assets/tokenizer.json
```

2. Exporte e valide o ONNX FP32 (`L=64`):
```bash
python3 export/dgx_pytorch/export_esp_dl_dgx_v06_pth_tinystories/export_onnx.py \
  --weights export/dgx_pytorch/export_esp_dl_dgx_v06_pth_tinystories/assets/best_model.pt \
  --seq-len 64
```

3. Calibre com dados reais deduplicados e gere os `.espdl` (alvo `esp32s3`):
```bash
python3 export/dgx_pytorch/export_esp_dl_dgx_v06_pth_tinystories/quantize_espdl.py \
  --onnx-dir export/dgx_pytorch/export_esp_dl_dgx_v06_pth_tinystories/artifacts_espdl/len64 \
  --modes w8a16 w8a8 w16a16 \
  --calib-samples 128 \
  --decoder-steps-per-sample 2
```

4. Avalie qualidade no PC (`ONNX FP32` vs. simulação `ESP-PPQ`):
```bash
python3 export/dgx_pytorch/export_esp_dl_dgx_v06_pth_tinystories/evaluate_espdl.py \
  --onnx-dir export/dgx_pytorch/export_esp_dl_dgx_v06_pth_tinystories/artifacts_espdl/len64 \
  --modes w8a16 w8a8 w16a16
```

5. **Artefato final sem vetores de teste:** adicione `--no-test-values` no `quantize_espdl.py` após validar `model.test()` na placa.
