# Documentação do Firmware (ESP32-S3)

| Guia | Uso |
| --- | --- |
| [Quickstart](QUICKSTART.md) | Inicializar submódulos, aplicar patches, compilar e gravar firmware + LittleFS |
| [Model card](MODEL_CARD.md) | Contratos de entrada/saída, quantização e operadores dos modelos OCR INT8 |
| [Porting guide](PORTING_GUIDE.md) | Reutilizar `firmware/components/` com TFLite Micro `v1.4.4` e ESP-NN |
| [Provenance](PROVENANCE.md) | Versões/commits dos submódulos e patches versionados |
| [TFLite Micro debugging playbook](TFLM_DEBUG_PLAYBOOK.md) | Comparar saída host vs. ESP32-S3 e isolar divergências de operadores |
| [HTTP API](HTTP_API.md) | Contrato de `GET /status` e `POST /predict_bin` (payload RGB `640×640` e resposta JSON OCR) |

[README do repositório](../../README.md) · [`v2` Full INT8 (`dgx_02`)](../esp32-s3-code-v2/README.md) · [`v2-dynamic_int8` W8A32 (`dgx_02`)](../esp32-s3-code-v2-dynamic_int8/README.md) · [`v6-len64_dynamic_int8` W8A32 (`dgx_06`, `L=64`)](../esp32-s3-code-v6-len64_dynamic_int8/README.md) · [`v6-len128_dynamic_int8` W8A32 (`dgx_06`, `L=128`)](../esp32-s3-code-v6-len128_dynamic_int8/README.md)
