# Firmware ESP32-S3 — `v08` ESP-DL (`3.3.18`) + KV-Cache (`L=64`)

Firmware ESP-IDF 5.5 (PlatformIO) para executar o tradutor EN→PT-BR **`dgx_v08_pth_tinystories_jin_hf`** (`6E/2D`, `d=128`, GQA `4/2`, `SwiGLU=384`, `RMSNorm`, `RoPE`, `QK-Norm`, `2,72M` params) no **ESP32-S3 N16R8** (16 MB Flash QIO + 8 MB PSRAM OPI) usando **`espressif/esp-dl ==3.3.18`** com **KV-cache explícito (1 token/passo no decoder)**.

## Layout da Flash (`partitions.csv` — 16 MB)

| Partição | Tipo / Subtipo | Offset | Tamanho | Uso |
|---|---|---:|---:|---|
| `app` | `app / ota_0` | `0x010000` | `3,94 MB` | Código do firmware (`pio run -t upload`) |
| `enc_mod` | `data / spiffs` | `0x400000` | `3,00 MB` | `enc_esp32s3_w8a8.espdl` (ou `w8a16`) |
| `dec_mod` | `data / spiffs` | `0x700000` | `3,00 MB` | `dec_esp32s3_w8a8.espdl` (ou `w8a16`) |
| `littlefs` | `data / littlefs` | `0xA00000` | `5,94 MB` | `data/tokenizer.json` (`542 KB`) + `data/emb_table.bin` (`1,00 MB`) |

Os modelos são gravados uma única vez em `enc_mod` e `dec_mod` e carregados via `fbs::MODEL_LOCATION_IN_FLASH_PARTITION` (`param_copy=true`). Recompilar/subir o código (`pio run -t upload`) não regrava os `.espdl` nem o LittleFS, e alternar `w8a8` ↔ `w8a16` exige apenas regravar `0x400000` e `0x700000`.

## Otimizações Implementadas

- **KV-cache 1-token em `INT8`/`INT16` sem requantização na CPU:** fast-path `memcpy` para `cross_k/v` (`16 KiB` em INT8) e escrita incremental de `256 B/passo` (`new_self_k/v → past_self_k/v`); fallback automático com rescaling se expoentes divergirem.
- **Proteção contra `MEMORY_MANAGER_GREEDY`:** buffers persistentes de `cross_kv` e `past_self_kv` em PSRAM (alinhados a 16 B) recopiados antes de cada passo do decoder.
- **`self_attn_bias` em `O(1)` por passo** e **`argmax` direto em `int8_t`/`int16_t`** quando `repetition_penalty <= 1.0`.
- **Dual-core configurável em runtime:** parâmetro `"runtime_mode": "multi" | "auto" | "single"` em `/translate` e `/translate_ids` (padrão `multi`).
- **Auto-teste e profiling:** `model->test()` no boot + endpoint `GET /profile` (`profile_memory()` e `profile_module(true)` na serial).

## Passos de Build e Gravação (VS Code PlatformIO ou CLI)

No VS Code (`Project Tasks → esp32s3`):
1. **General → Upload** (compila e grava tabela de partições + firmware).
2. **Platform → Upload Filesystem Image** (grava `data/tokenizer.json` + `data/emb_table.bin` 1×).
3. **Custom → Upload Models W8A8** (grava `assets/enc_esp32s3_w8a8.espdl` em `0x400000` e `assets/dec_esp32s3_w8a8.espdl` em `0x700000` 1×). Para testar `w8a16`, clique em **Custom → Upload Models W8A16**.
4. **General → Monitor** (conferir IP, `self-test: OK` e PSRAM livre).

Via CLI em `firmware/esp-dl-firmware/esp_dl_dgx_v08_kvcache/`:
```bash
pio run -t upload
pio run -t uploadfs
pio run -t upload_models_w8a8
pio device monitor
```

### Nas recompilações seguintes (só altera o código)
Clique em **Upload** (ou `pio run -t upload`).

### Trocar para `v08 QAT w8a16` (sem recompilar o firmware)
Clique em **Custom → Upload Models W8A16** (ou `pio run -t upload_models_w8a16`).

## Testes via HTTP

```bash
ESP32_IP=192.168.10.12 python3 python/teste_inferencia.py
ESP32_IP=192.168.10.12 python3 python/teste_inferencia.py --runtime-mode single
ESP32_IP=192.168.10.12 python3 python/teste_inferencia.py --runtime-mode auto
curl http://192.168.10.12/profile
```

### Paridade contra PC (`.venv_espdl` ativo)
```bash
ESP32_IP=192.168.10.12 python3 python/check_parity.py --mode onnx_fp32
ESP32_IP=192.168.10.12 python3 python/check_parity.py --mode w8a8
```

## Resultados Medidos em Hardware (ESP32-S3 N16R8, `v08 QAT w8a8`, `mode=multi`)

- **Auto-teste (`dl::Model::test()`):** Decoder **`Test Pass!` bit-exact** (`code=0` nas 5 saídas, incluindo `logits [1, 8192]`); Encoder com diferença máxima de `1 LSB` (`-11` vs `-10` após 6 camadas).
- **Memória:** **`3,85 MB` PSRAM livre** (`3.856.156 B`, maior bloco `3,80 MB`, zero leak entre chamadas) + `53–56 KB` RAM interna livre.
- **Velocidade:**
  - **Encoder (`6` camadas, `L=64`):** **`266 – 274 ms`** (vs `370 ms` do TFLM `v6` com `2` camadas).
  - **Decoder (`2` camadas, KV-cache 1-token):** **`39,1 – 43,8 ms/token` (`22,8 – 25,6 tok/s`)** — **`~15×` mais rápido** que o TFLM `v6-len64` (`635 ms/token`, `1,57 tok/s`), com modelo `58%` maior (`2,72M` vs `1,72M` params).
  - **Latência total:** `0,71 – 0,91 s` em frases simples (`10–15` tokens); `2,23 s` em parágrafo de 3 frases (`48 → 48` tokens, vs `25,1 s` no TFLM `v6`).
- **Qualidade:** `4/4` frases padrão idênticas à simulação `w8a8` do ESP-PPQ no PC.
