# Firmware ESP32-S3 — Tradutor TinyStories EN→PT-BR (Full INT8)

Firmware ESP-IDF (via PlatformIO) que executa o Transformer `dgx_02` (`len64_w8a8_safe`, Full INT8, `L=64`, `d_model=64`, `vocab=4096`) com TensorFlow Lite Micro (`v1.4.4`), ESP-NN e tokenização BPE on-device via LittleFS.

## Artefatos em `data/` (LittleFS)

- `enc_w8a8.tflite` (`368 KB`)
- `dec_w8a8.tflite` (`798 KB`)
- `tokenizer_en.json` (`257 KB`)
- `tokenizer_pt.json` (`261 KB`)

## Contrato dos Modelos (`w8a8`, `L=64`, `mask=-20.0`)

- **Encoder:** entradas `source_ids [1,64] int32` e `encoder_attn_bias [1,1,1,64] float32`; saída `[1,64,64] float32`. Arena reservada: `256 KB`.
- **Decoder:** entradas `decoder_ids [1,64] int32`, `cross_attn_bias [1,1,1,64] float32`, `encoder_outputs [1,64,64] float32`, `step_idx [1] int32`; saída `logits [1,4096] float32`. Arena reservada: `384 KB`.
- **Operadores (`MicroMutableOpResolver<13>`):** `ADD`, `BATCH_MATMUL`, `DEQUANTIZE`, `FULLY_CONNECTED`, `GATHER`, `MEAN`, `MUL`, `QUANTIZE`, `RESHAPE`, `RSQRT`, `SOFTMAX`, `SUB`, `TRANSPOSE`.

## API HTTP

- `GET /`: resumo dos endpoints.
- `GET /status`: estado de inicialização, arenas usadas, dual-core e heap/PSRAM livre.
- `POST /translate`: recebe `{"text": "...", "max_new_tokens": 63}` e retorna tradução, IDs, hash FNV-1a do encoder e latências em microssegundos.
- `POST /translate_ids`: recebe `{"source_ids": [2, ..., 3], "max_new_tokens": 63}` para validação de paridade numérica sem tokenização.

## Execução

```bash
cd firmware/esp32-s3-code-v2
pio run -e esp32s3
pio run -e esp32s3 -t upload
pio run -e esp32s3 -t uploadfs
pio device monitor -e esp32s3
```

Cliente de teste (sem dependências externas):

```bash
ESP32_IP=<IP_DO_ESP32> python3 python/teste_inferencia.py
```
