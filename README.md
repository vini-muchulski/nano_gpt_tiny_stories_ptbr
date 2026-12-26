# nanoGPT — TinyStories PT-BR

Repositório organizado para experimentos de NLP (tradução EN ↔ PT-BR, embarque em ESP32-S3 e futura modelagem de linguagem autoregressiva) usando o dataset [`DominuZ/TinyStories-pt-BR`](https://huggingface.co/datasets/DominuZ/TinyStories-pt-BR), com separação entre **TensorFlow** (`tensorflow_exp/`, subdividido em `local/` e `dgx/`), **PyTorch** (`pytorch_exp/`) e **Exportação embarcada** (`export/`).

- **Repositório GitHub:** [`vini-muchulski/nano_gpt_tiny_stories_ptbr`](https://github.com/vini-muchulski/nano_gpt_tiny_stories_ptbr)

## Dataset

- **Fonte:** `DominuZ/TinyStories-pt-BR` (~2,11M histórias em `train`, 21.990 em `validation`)
- **Colunas:** `text_en` (EN) e `text` (PT-BR)
- **Download:** [dataset/download_dataset_tiny_stories_ptbr.ipynb](dataset/download_dataset_tiny_stories_ptbr.ipynb) ou via CLI [dataset/script_download_dataset_tiny_stories_ptbr.py](dataset/script_download_dataset_tiny_stories_ptbr.py) (`--parquet-only`, pronto para Colab/terminal), salvando os Parquets em `dataset/raw/TinyStories-pt-BR/`.
- **Volume de tokens no split `train` completo (`2.106.738` pares válidos):**
  - BPE 4k antigo (`Whitespace` separado): `~221` tokens/história → **~466M EN + ~466M PT (~932M total)**.
  - BPE 8k novo (`ByteLevel` bilíngue): `~229,8` EN / `~227,6` PT (`p95 ≈ 470`) → **~484M EN + ~480M PT (~964M total)**, com **0 `[UNK]`** e round-trip 100% lossless.
- **Protocolo de Splits (Opção B — sem vazamento):**
  - Validação por época: `5k` amostras disjuntas retiradas de `train-*.parquet` (`4.950` após remoção de `50` sobreposições com o teste).
  - Teste final intocado: split oficial `validation-*.parquet` completo (`21.990` pares).
  - Deduplicação estrita com `assert` de zero sobreposição textual entre `train`, `validation` e `test`.

## Estrutura do Repositório

```text
nano_gpt_tiny_stories_ptbr/
├── dataset/                                                      # Compartilhado entre TensorFlow e PyTorch
│   ├── download_dataset_tiny_stories_ptbr.ipynb                  # Download do Hugging Face (Jupyter)
│   ├── script_download_dataset_tiny_stories_ptbr.py              # Download CLI/módulo (ideal para Colab/terminal)
│   ├── raw/TinyStories-pt-BR/                                    # Parquets originais (ignorado no Git)
│   └── processed/                                                # Dados pré-processados (ignorado no Git)
├── docs/                                                         # Guias técnicos reutilizáveis
│   ├── MODELS.md                                                 # Diagramas e detalhes das arquiteturas (treino vs. TFLM)
│   └── OPTIMIZE_BATCH.md                                         # Guia universal de batch size, steps e GPUs
├── tokenizers/                                                   # Tokenizadores canônicos compartilhados (ex.: ByteLevel 8k)
├── tensorflow_exp/                                               # Experimentos em TensorFlow/Keras 2.18
│   ├── local/                                                    # Rodados localmente (RTX 3090 24 GB)
│   │   ├── 01_translate_tinystories_200k/                        # Baseline FP32 (B=8, 5 épocas)
│   │   └── 07_translate_tinystories_2M_expanded_model/           # Réplica local do dgx_06 (BF16+XLA, B=64, 200k steps)
│   ├── dgx/                                                      # Rodados no servidor DGX (H100 80 GB)
│   │   ├── dgx_01_translate_tinystories_200k/                    # Baseline FP32 (B=128, 20 épocas)
│   │   ├── dgx_02_translate_tinystories_200k_batch_optimization/ # BF16 + XLA (B=64, 40 épocas) — Campeão 958k
│   │   ├── dgx_03_translate_tinystories_2M_batch_optimization/   # 2,11M amostras, BF16 + XLA (B=128, 12 épocas)
│   │   ├── dgx_04_translate_tinystories_2M_new_tokenizer/        # 2,11M + ByteLevel BPE 8k bilíngue
│   │   ├── dgx_05_translate_tinystories_2M_weight_tying/         # 2,11M + ByteLevel 8k + Weight Tying 3-way + loop por steps
│   │   └── dgx_06_translate_tinystories_2M_expanded_model/       # 2,11M + d=128 + Weight Tying (Sweet Spot ESP32-S3) — Campeão 🏆
│   └── colab/                                                    # Scripts CLI prontos para Google Colab (T4/L4/A100)
│       ├── TRAIN_COLAB.md                                        # Passo a passo para rodar e retomar via Google Drive
│       └── colab_06_translate_tinystories_2M_expanded_model/     # train.py + utils.py + model.py (auto-GPU/RAM + ETA)
├── pytorch_exp/                                                  # Reservado para futuros experimentos em PyTorch
├── export/                                                       # Pipelines autocontidas de exportação (TFLite / ESP32-S3)
│   └── dgx_tensorflow_exp_mini_model/
│       ├── dgx_02_translate_tinystories_200k_batch_optimization/ # Exportação d=64 (4k BPE) — melhor Full INT8 (1,13 MB)
│       │   ├── export_tflite.ipynb                               # Restauração FP32, conversão & quantização TFLite
│       │   ├── evaluate_tflite.ipynb                             # Auditoria ESP32-S3, métricas, traduções & relatório
│       │   └── artifacts_tflite/                                 # .tflite, export_manifest.json e evaluation_report.json
│       └── dgx_06_translate_tinystories_2M_expanded_model/       # Exportação d=128 (8k ByteLevel Tied) — melhor qualidade (3,95 MB W8A32)
│           ├── export_tflite.ipynb
│           ├── evaluate_tflite.ipynb
│           └── artifacts_tflite/
├── firmware/                                                     # Firmware ESP32-S3 N16R8 (ESP-IDF / PlatformIO / TFLM v1.4.4 / ESP-NN)
│   ├── components/                                               # Submódulos (tflite-lib, esp-nn, esp_littlefs) + patches versionados
│   ├── docs/                                                     # Playbook de debug TFLM, proveniência e guias de deploy
│   ├── esp32-s3-code-v2/                                         # dgx_02 len64_w8a8_safe (Full INT8, 1,14 MB, ~3,1 tok/s)
│   ├── esp32-s3-code-v2-dynamic_int8/                            # dgx_02 len64_dynamic_int8 (W8A32 + SIMD FC, 1,09 MB, ~3,0 tok/s)
│   ├── esp32-s3-code-v6-len64_dynamic_int8/                      # dgx_06 len64_dynamic_int8 (W8A32 + ByteLevel 8k, 3,95 MB, 4/4 paridade)
│   └── esp32-s3-code-v6-len128_dynamic_int8/                     # dgx_06 len128_dynamic_int8 (W8A32 + ByteLevel 8k, 4,06 MB, 4/4 paridade)
├── archive/                                                      # Códigos e estudos anteriores preservados
├── README.md
└── AGENTS.md
```

## Registro de Experimentos (Treinamento)

Arquitetura base inicial (`local/01`–`dgx_05`): Encoder–Decoder Transformer (`d_model=64, num_layers=2, num_heads=4, ffn_units=128`, `max_len=512`); em `dgx_06`, expandido para o *sweet spot* do ESP32-S3 (`d_model=128, num_layers=2, num_heads=4, ffn_units=256`, `tie_weights=True`). Todos avaliados exatamente no mesmo teste intocado de **`21.990` pares**.

| Experimento | Dados / Vocab / Arq. | Params | GPU / Precisão | Batch | Épocas (melhor) | Steps | Tempo / Época | Val Loss | Test Loss | Test PPL | Test Acc |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `local/01` | 199k / 4k sep. / `d=64` | 957.952 | RTX 3090 (FP32) | 8 | 5 (5) | 124.500 | 475,0s | 0.9582 | 0.9877 | 2.6851 | 77.97% |
| `dgx/dgx_01` | 199k / 4k sep. / `d=64` | 957.952 | H100 (FP32) | 128 | 20 (19) | 31.140 | 93,6s | 0.9955 | 1.0140 | 2.7565 | 76.53% |
| `dgx/dgx_02` | 199k / 4k sep. / `d=64` | 957.952 | H100 (BF16 + XLA) | 64 | 40 (39) | 121.368 | **46,7s** | 0.7676 | 0.7957 | 2.2159 | 81.45% |
| `dgx/dgx_03` | 2,11M / 4k sep. / `d=64` | 957.952 | H100 (BF16 + XLA) | 128 | 12 (12) | 197.496 | 464,0s | 0.8544* | 0.8144 | 2.2579 | 80.92% |
| `dgx/dgx_04` | 2,11M / 8k ByteLevel / `d=64` | 1.748.480 | H100 (BF16 + XLA) | 128 | 12 (12) | 197.496 | 1045s | 0.6771* | 0.6430 | 1.9023 | 84.35% |
| `dgx/dgx_05` | 2,11M / 8k Tied / `d=64` | **699.904** | H100 (BF16 + XLA) | 128 | 12,15† (200k) | 200.000 | ~539s† | 0.8546* | 0.8135 | 2.2557 | 81.16% |
| **`dgx/dgx_06` 🏆** | **2,11M / 8k Tied / `d=128`** | **1.719.296** | **H100 (BF16 + XLA)** | **128** | **12,15† (200k)** | **200.000** | **~636s†** | **0.4125*** | **0.3871** | **1.4727** | **89.89%** |
| `local/07` | 2,11M / 8k Tied / `d=128` | 1.719.296 | RTX 3090 (BF16 + XLA) | 64 | 6,08† (200k) | 200.000 | ~3009s† | 0.4323* | 0.4059 | 1.5007 | 89.52% |

*\*`val_loss` de `dgx_03`–`dgx_06` e `local/07` veio dos primeiros 5k do `train` (ligeiramente mais difíceis que os 5k da posição 200k do `dgx_02`); o `test` (`21.990` pares) é idêntico.*
*†`dgx_05`, `dgx_06` e `local/07` usaram loop orientado a **steps** (`MAX_STEPS=200k`, `EVAL_EVERY_STEPS=5k`, `best_step=200k`): **1h 49min** (`~162s/5k`) no `dgx_05`, **2h 09min** (`~191s/5k`) no `dgx_06` e **5h 05min** (`~456s/5k`) no `local/07` (RTX 3090).*

### Principais Achados de Treinamento
- **Batch Size × Steps × Hardware (`local/01` vs `dgx_01` vs `dgx_02`):** o que move os pesos são os **steps** ($\lceil N/B \rceil$ por época), não apenas as épocas. No `dgx_02`, combinar `mixed_bfloat16` + XLA (`jit_compile=True`) + `BATCH_SIZE=64` (abaixo do *critical batch size*) manteve a H100 rápida (`46,7s/época`, 10,2× mais rápida que a RTX 3090) **com ~121k steps**, reduzindo o `test_loss` em **-19,4%** (`0.9877 → 0.7957`) sem alterar 1 parâmetro.
- **Gargalo de capacidade (`dgx_02` vs `dgx_03`):** o pipeline de 2,11M rodou perfeitamente (`int16` 4,31 GB + `from_generator` + `encode_batch` Rust), mas mostrou que a rede de **958k params já satura em ~200k histórias (~44M tokens)**. Para aproveitar os **~466M tokens** por idioma do dataset completo, o próximo passo pós-`dgx_04` é escalar o modelo para `15M–30M` parâmetros (`d_model=256, L=4..6`).
- **Salto gigante com o novo tokenizador (`dgx_04` — Campeão):** trocar para o **`ByteLevel` BPE 8.192 bilíngue** (com `WARMUP_STEPS=2000` nos 2,11M, mantendo a mesma arquitetura `d=64, L=2, H=4, FFN=128`, `1,75M` params) derrubou o `test_loss` para **`0.6430`**, `test_perplexity` para **`1.9023`** e elevou a `test_accuracy` para **`84.35%`** (**+2,90 pp** sobre `dgx_02` e **+3,43 pp** sobre `dgx_03`), mesmo com o dobro de classes (`8.192`). Qualitativamente, eliminou 100% dos espaços quebrados, preservou parágrafos `\n\n`, pontuação e nomes próprios (`Bubbles`, `Spot`, `Kitty`) e passou a traduzir palavras mais difíceis (`"soaking" → "encharcado"`). O tokenizador canônico está salvo em [`tokenizers/bpe_bytelevel_8k_bilingual/tokenizer.json`](tokenizers/bpe_bytelevel_8k_bilingual/tokenizer.json) (`541.9 KB`, 0 `[UNK]`, 100% lossless).
- **Weight Tying 3-way, Pipeline por Steps & Limite de Capacidade em `d_model=64` (`dgx_05`):** compartilhar a matriz de embedding (`8192 × 64`) entre Encoder, Decoder e projeção de saída (`TiedEmbeddingOutput`) cortou **-60% dos parâmetros** (`1.748.480 → 699.904`) e reduziu o tempo total pela metade (**1h 49min** vs **3h 42min** no `dgx_04`), validando a nova pipeline orientada a **steps** e o silenciamento do flood de `ptxas warning` (`TF_CPP_MIN_LOG_LEVEL=2`). Mesmo sendo **27% menor** que `dgx_03` (`958k` params) e classificando o dobro de classes (`8.192`), o `dgx_05` **superou o `dgx_03`** (`test_loss 0.8135` vs `0.8144`; `acc 81.16%` vs `80.92%`), mas caiu frente ao `dgx_04` por *underfitting* no corpo de apenas `167k` params.
- **Realocação de Parâmetros & *Sweet Spot* ESP32-S3 (`dgx_06` — Campeão Absoluto 🏆 & `local/07`):** realocar os parâmetros economizados pelo Weight Tying 3-way para quadruplicar o corpo do Transformer (**`d_model=128, L=2, H=4, FFN=256`** → `663k` no corpo vs `167k` nos anteriores) resultou em **`1.719.296` parâmetros** (**29k a menos** que o `dgx_04`!), derrubando a `test_loss` em **-39,8%** (`0.6430 → 0.3871`), a perplexidade para **`1.4727`** e a `test_accuracy` para **`89.89%`** (**+5,54 pp** sobre o `dgx_04`), em **2h 09min** na H100. Na réplica local **`local/07`** (RTX 3090 24 GB, `B=64`, `BF16+XLA`, `5h 05min`), mantendo os mesmos `200k` steps (vendo apenas metade dos tokens: `6,08` épocas equiv.), o modelo chegou a **`89.52%`** (`test_loss=0.4059`, `PPL=1.5007`) — apenas `-0,37 pp` da H100 e sem nenhuma repetição no greedy em `"Mrs. Miller"`. A versão `dynamic_int8` (W8A32) ocupa **`3,95 MB`** (Encoder + Decoder) para embarque no **ESP32-S3 via LittleFS**.

---

## Exportação & Quantização TFLite para ESP32-S3 (`dgx_02`)

Pipeline autocontida em [`export/dgx_tensorflow_exp_mini_model/dgx_02_translate_tinystories_200k_batch_optimization/`](export/dgx_tensorflow_exp_mini_model/dgx_02_translate_tinystories_200k_batch_optimization/) separada em **`export_tflite.ipynb`** (conversão + quantização) e **`evaluate_tflite.ipynb`** (auditoria de grafo, métricas no teste oficial e traduções).

**Estratégia de deploy no ESP32-S3:** carregar os `.tflite` (Encoder + Decoder) e vocabulários BPE direto de uma partição **LittleFS** na Flash.

| Variante | L | Quant | Decoder | Mask | Flash (KB) | Arena est. (KB) | Test Loss | PPL | Acc | BLEU | chrF | Host (enc / dec) |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `keras_fp32_L64` *(ref)* | 64 | FP32 | keras | `-1e9` | 3.742 | — | 1.0026 | 2.73 | 81.06% | 65.68 | 78.96 | — |
| `len64_fp32` | 64 | FP32 | step | `-20` | 3.827 | 192 | 1.0030 | 2.73 | 81.02% | 65.68 | 78.97 | 0.18 / 0.31 ms |
| `len64_dynamic_int8` | 64 | W8A32 | step | `-20` | 1.120 | 192 | **1.0125** | **2.75** | **80.63%** | **64.78** | **78.01** | 0.22 / 0.37 ms |
| **`len64_w8a8_safe` ⭐** | **64** | **Full INT8** | **step** | **`-20`** | **1.164** | **72** | **1.3167** | **3.73** | **73.65%** | **51.06** | **68.99** | **0.48 / 0.79 ms** |
| `len64_w8a8_naive_1e9` | 64 | Full INT8 | step | `-1e9` | 1.164 | 72 | 4.4449 | 85.19 | 31.52% | 19.98 | 43.83 | 0.47 / 0.79 ms |
| `len64_fullseq_w8a8` | 64 | Full INT8 | fullseq | `-20` | 1.163 | 2.592 | 1.3650 | 3.92 | 73.33% | 50.35 | 68.01 | 0.47 / 1.17 ms |
| `len128_w8a8_safe` | 128 | Full INT8 | step | `-20` | 1.184 | 192 | 1.5029 | 4.49 | 68.49% | 41.75 | 63.91 | 1.08 / 1.97 ms |
| `len64_w8a16_safe` *(colapsou)* | 64 | W8A16 | step | `-20` | 1.771 | 112 | 13.9157 | 1.1M | 1.38% | 0.04 | 1.95 | 2.52 / 4.08 ms |

### Achados da Quantização & Compatibilidade ESP32-S3
- **Alvo principal para LittleFS (`len64_w8a8_safe`):** `367 KB` (Encoder) + `797 KB` (Decoder) = **`1,13 MB` Flash**, maior ativação **`16 KB`** (arena est. `~72 KB`), apenas **13 opcodes limpos** (`ADD`, `BATCH_MATMUL`, `DEQUANTIZE`, `FULLY_CONNECTED`, `GATHER`, `MEAN`, `MUL`, `QUANTIZE`, `RESHAPE`, `RSQRT`, `SOFTMAX`, `SUB`, `TRANSPOSE`).
- **Máscara `-20.0` vs. `-1e9`:** trocar `-1e9 → -20.0` elevou o Full INT8 de `31.52% → 73.65%` de acurácia e `+31` pontos de BLEU.
- **`DecoderStep` (`gather(axis=0)` antes do `Dense(4096)`):** reduziu a arena de `2.592 KB → 72 KB` (**36× menos RAM**) e acelerou ~32% vs. `FullSeq`.
- **`W8A16` descartado:** ativações `INT16` simétricas (`zero_point=0`) causaram colapso no `LayerNorm`/`RSQRT`/`BatchMatMul`.

---

## Exportação & Quantização TFLite para ESP32-S3 (`dgx_06`)

Pipeline autocontida em [`export/dgx_tensorflow_exp_mini_model/dgx_06_translate_tinystories_2M_expanded_model/`](export/dgx_tensorflow_exp_mini_model/dgx_06_translate_tinystories_2M_expanded_model/), carregando `best_model.weights.h5` direto com suporte a `TiedEmbeddingOutput` (`_freeze_output_projection`) e tokenizador único `ByteLevel` BPE 8k.

| Variante | L | Quant | Flash (KB) | Arena est. (KB) | Ops | Test Loss | PPL | Acc | BLEU | chrF | Host (enc / dec) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `keras_fp32_L64` *(ref)* | 64 | FP32 | 6.716 | — | — | 0.7234 | 2.06 | 86.64% | 73.27 | 82.24 | — |
| `len64_fp32` | 64 | FP32 | 10.929 | 192 | 11 | 0.7233 | 2.06 | 86.64% | 73.27 | 82.24 | 0.45 / 0.78 ms |
| **`len64_dynamic_int8` 🏆** | **64** | **W8A32** | **4.041** | **192** | **12** | **0.7231** | **2.06** | **86.47%** | **72.96** | **82.16** | **0.45 / 0.77 ms** |
| `len64_w8a8_safe` | 64 | Full INT8 | 4.132 | 112 | 13 | 3.1037 | 22.28 | 44.80% | 20.70 | 46.66 | 0.86 / 1.40 ms |
| **`len128_dynamic_int8`** | **128** | **W8A32** | **4.153** | **672** | **12** | **0.5697** | **1.77** | **87.97%** | **73.77** | **83.77** | **1.03 / 1.75 ms** |
| `len128_w8a8_safe` | 128 | Full INT8 | 4.160 | 192 | 13 | 3.5748 | 35.69 | 37.72% | 12.65 | 41.88 | 1.90 / 3.21 ms |

### Achados do `dgx_06` Exportado (Escolha para ESP32-S3 LittleFS)
- **Melhor qualidade embarcada (`dgx_06 / len64_dynamic_int8`):** `1,36 MB (Enc) + 2,68 MB (Dec)` = **`3,95 MB` Flash**, arena est. **`~192 KB`**, **12 opcodes TFLM limpos**, **`BLEU 72.96` / `chrF 82.16` / `Acc 86.47%`** (praticamente zero perda frente ao FP32; `+21,9 BLEU` sobre o `dgx_02` W8A8). Para frases mais longas em PSRAM 8 MB, `len128_dynamic_int8` entrega `BLEU 73.77` em `4,06 MB`.
- **Por que `w8a8` (Full INT8 estático) degradou no `dgx_06` (`BLEU 73 → 20.7`):** em modelos mais capazes (`d_model=128`, `loss 0.38`, `8.192` classes), outliers de ativação nas residuais/`LayerNorm` estouram a resolução do quantizador INT8 *per-tensor*. Para Full INT8 puro (ESP-NN SIMD) e mínima Flash (`1,13 MB`), o **`dgx_02 / len64_w8a8_safe`** (`BLEU 51.06`) segue como melhor opção; para recuperar `w8a8` no `dgx_06`, o caminho seria **SmoothQuant** ou quantização seletiva (mantendo `LayerNorm`/`Softmax` em FP32).

---

## Firmware ESP32-S3 (Inferência Embarcada Validada em Hardware)

Quatro aplicações ESP-IDF/PlatformIO em [`firmware/`](firmware/) validadas em **ESP32-S3 DevKitC-1 N16R8** (16 MB Flash QIO, 8 MB PSRAM OPI, TFLM `v1.4.4`, `esp-nn`, LittleFS, tokenizador BPE on-device em C++ e API HTTP `GET /status`, `POST /translate`, `POST /translate_ids`, com streaming serial token a token):

| Firmware | Modelo / Quant | Modelos (Flash) | Arena usada (Enc / Dec) | PSRAM livre | Latência (Enc / Dec) | Paridade vs. PC `BUILTIN_REF` |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| [`esp32-s3-code-v2`](firmware/esp32-s3-code-v2/README.md) | `dgx_02` W8A8 (`vocab 4k` sep.) | `1,14 MB` | `67,8` / `137,7 KB` | `6,01 MB` | `177 ms` / `325 ms/tok` (`3,1 tok/s`) | `source_ids 4/4`; `op=0..3` exato; `op=4` `±1 LSB` double vs. single rounding |
| [`esp32-s3-code-v2-dynamic_int8`](firmware/esp32-s3-code-v2-dynamic_int8/README.md) | `dgx_02` W8A32 (`vocab 4k` sep.) | `1,09 MB` | `204,6` / `340,5 KB` | `5,79 MB` | `181 ms` / `335 ms/tok` (`3,0 tok/s`) | `source_ids 4/4`; `target_ids 1/4` (quantização dinâmica simétrica vs. assimétrica) |
| **[`esp32-s3-code-v6-len64_dynamic_int8`](firmware/esp32-s3-code-v6-len64_dynamic_int8/README.md) 🏆** | **`dgx_06` `L=64` W8A32 (`ByteLevel 8k`)** | **`3,95 MB`** | **`272,1` / `538,0 KB`** | **`2,55 MB`** | **`370 ms` / `635 ms/tok` (`1,57 tok/s`)** | **`source_ids 4/4` e `target_ids 4/4` idênticos ao PC** |
| [`esp32-s3-code-v6-len128_dynamic_int8`](firmware/esp32-s3-code-v6-len128_dynamic_int8/README.md) | `dgx_06` `L=128` W8A32 (`ByteLevel 8k`) | `4,06 MB` | `784,4` / `1274,2 KB` | `1,14 MB` | `970 ms` / `1705 ms/tok` (`0,59 tok/s`) | `source_ids 4/4` e `target_ids 4/4` idênticos ao PC |

### Achados de Engenharia Embarcada (`firmware/docs/`)
- **Suporte W8A32 SIMD (`hybrid-fc-f32-i8-esp-nn.patch`):** `esp-tflite-micro v1.4.4` stock não suporta `FULLY_CONNECTED` híbrido (`F32 × I8 → F32`). O patch versionado em [`firmware/components/patches/tflite-lib/`](firmware/components/patches/tflite-lib/) executa os produtos internos com `esp_nn_dot_s8_unaligned_esp32s3` (PIE 128-bit), mantendo o W8A32 dentro de `+3%` da latência do Full INT8 no `dgx_02` e rodando o `dgx_06` (`d=128`, `V=8192`) com paridade 4/4 na placa.
- **Reuso de arena no Decoder (`GreedyMemoryPlanner`):** todos os 4 inputs do Decoder são mantidos fora da arena e recopiados com `memcpy` antes de cada `Invoke()` autoregressivo (evita falha em `GATHER` no `step=1`).
- **Tokenizador `ByteLevel` BPE 8k on-device:** [`bpe_tokenizer.cpp`](firmware/esp32-s3-code-v6-len64_dynamic_int8/src/bpe_tokenizer.cpp) carrega `tokenizer.json` único uma única vez em PSRAM (via `cJSON_InitHooks`), converte o alfabeto GPT-2 para bytes crus no carregamento e executa pre-tokenização regex GPT-2 + BPE merges com `100%` de paridade frente ao `tokenizers<1.0.0`.
- Detalhes completos em [`firmware/docs/PROVENANCE.md`](firmware/docs/PROVENANCE.md) e [`firmware/docs/TFLM_DEBUG_PLAYBOOK.md`](firmware/docs/TFLM_DEBUG_PLAYBOOK.md).
