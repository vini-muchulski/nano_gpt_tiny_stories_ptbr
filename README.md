# nanoGPT — TinyStories PT-BR

Repositório organizado para experimentos de NLP (tradução EN ↔ PT-BR e futura modelagem de linguagem autoregressiva) usando o dataset [`DominuZ/TinyStories-pt-BR`](https://huggingface.co/datasets/DominuZ/TinyStories-pt-BR), com separação entre **TensorFlow** (`tensorflow_exp/`, subdividido em `local/` e `dgx/`) e **PyTorch** (`pytorch_exp/`).

- **Repositório GitHub:** [`vini-muchulski/nano_gpt_tiny_stories_ptbr`](https://github.com/vini-muchulski/nano_gpt_tiny_stories_ptbr)

## Dataset

- **Fonte:** `DominuZ/TinyStories-pt-BR` (~2,11M histórias em `train`, 21.990 em `validation`)
- **Colunas:** `text_en` (EN) e `text` (PT-BR)
- **Download:** [dataset/download_dataset_tiny_stories_ptbr.ipynb](dataset/download_dataset_tiny_stories_ptbr.ipynb) salva os Parquets em `dataset/raw/TinyStories-pt-BR/`.
- **Protocolo de Splits (Opção B — sem vazamento):**
  - **Treino:** 200k amostras iniciais de `train-*.parquet` (`199.200` após remoção de `800` sobreposições com val/teste).
  - **Validação (por época):** 5k amostras disjuntas de `train-*.parquet` (`skip_samples=200_000`; `4.950` após remoção de `50` sobreposições).
  - **Teste final intocado:** split oficial `validation-*.parquet` completo (`21.990` pares).

## Estrutura do Repositório

```text
nano_gpt_tiny_stories_ptbr/
├── dataset/                                                      # Compartilhado entre TensorFlow e PyTorch
│   ├── download_dataset_tiny_stories_ptbr.ipynb                  # Download do Hugging Face
│   ├── raw/TinyStories-pt-BR/                                    # Parquets originais (ignorado no Git)
│   └── processed/                                                # Dados pré-processados (ignorado no Git)
├── tensorflow_exp/                                               # Experimentos em TensorFlow/Keras 2.18
│   ├── local/                                                    # Rodados localmente (RTX 3090 24 GB)
│   │   └── 01_translate_tinystories_200k/                        # Baseline FP32 (B=8, 5 épocas)
│   └── dgx/                                                      # Rodados no servidor DGX (H100 80 GB)
│       ├── dgx_01_translate_tinystories_200k/                    # Baseline FP32 (B=128, 20 épocas)
│       └── dgx_02_translate_tinystories_200k_batch_optimization/ # BF16 + XLA (B=64, até 40 épocas)
├── pytorch_exp/                                                  # Reservado para futuros experimentos em PyTorch
├── export/                                                       # Pipelines autocontidas de exportação (TFLite / ESP32-S3)
│   └── dgx_tensorflow_exp_mini_model/
│       └── dgx_02_translate_tinystories_200k_batch_optimization/
│           ├── export_tflite.ipynb                               # Restauração FP32, conversão & quantização TFLite
│           ├── evaluate_tflite.ipynb                             # Auditoria ESP32-S3, métricas, traduções & relatório
│           └── artifacts_tflite/                                 # .tflite, export_manifest.json e evaluation_report.json
├── archive/                                                      # Códigos e estudos anteriores preservados
│   ├── cursos/
│   └── translate_tinystories_200k/
├── README.md
└── AGENTS.md
```

Cada pasta de experimento é autocontida com `model.py`, `tokenizers/` (notebook + `artifacts/*.json`), `transformer_training_notebook.ipynb`, `results.json` e `checkpoints/` (ignorado no Git).

## Registro de Experimentos

Arquitetura base atual: Encoder–Decoder Transformer (`d_model=64, num_layers=2, num_heads=4, ffn_units=128`, `vocab=4096`, `957.952` parâmetros, `max_len=512`).

| Experimento | GPU / Precisão | Batch | Épocas | Steps Totais | Tempo / Época | Val Loss | Test Loss | Test PPL | Test Acc |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `local/01_translate_tinystories_200k` | RTX 3090 (FP32) | 8 | 5 (5) | 124.500 | 475,0s | 0.9582 | 0.9877 | 2.6851 | 77.97% |
| `dgx/dgx_01_translate_tinystories_200k` | H100 80GB (FP32) | 128 | 20 (19) | 31.140 | 93,6s | 0.9955 | 1.0140 | 2.7565 | 76.53% |
| `dgx/dgx_02_translate_tinystories_200k_batch_optimization` | H100 80GB (BF16 + XLA) | 64 | 40 (39) | 121.368 | **46,7s** | **0.7676** | **0.7957** | **2.2159** | **81.45%** |

## Principais Achados até Agora

- **Generalização consistente:** nos dois experimentos concluídos, a diferença entre `validation_loss` e `test_loss` (21.990 pares intocados) ficou entre `0.018` e `0.030`, sem sinais de overfitting.
- **Efeito de Batch Size × Número de Steps (`local/01` vs. `dgx_01`):** subir o batch de `8 → 128` acelerou a época em **5,1×** (`475s → 93,6s`), mas reduziu o total de atualizações de gradiente em **4×** (`124.500 → 31.140` steps), explicando por que 20 épocas no `dgx_01` ficaram ligeiramente atrás de 5 épocas no `local/01`.
- **Resultado do `dgx_02` (hipótese confirmada):** ativar `mixed_bfloat16` + XLA (`jit_compile=True`) + `drop_remainder=True` na H100 com `BATCH_SIZE=64`, `WARMUP_STEPS=2000` e 40 épocas derrubou o tempo para **46,7s/época** (10,2× mais rápido que a RTX 3090 e ~4× mais steps/s que o `dgx_01`) e reduziu o `test_loss` em **-19,4%** (`0.9877 → 0.7957`, `test_accuracy` `77.97% → 81.45%`) com a **mesma arquitetura de 958k parâmetros**. Já na época 5 (~4 min), o `dgx_02` superava o `local/01` completo (40 min).
- **Próximas melhorias (pós-`dgx_02`):**
  1. Embarcar no **ESP32-S3 via LittleFS** os arquivos `.tflite` + tokenizadores da variante `len64_w8a8_safe` (e opcionalmente comparar em hardware contra `len64_dynamic_int8`).
  2. Trocar o tokenizador BPE `Whitespace()` por `ByteLevel` ou `Metaspace` (pre-tokenizer + decoder) para eliminar espaços extras em subpalavras na decodificação.
  3. Escalar a arquitetura na H100 (`d_model=256`, `num_layers=4..6`, `num_heads=8`, `ffn_units=1024`, `vocab=8192+`) e adicionar métricas de tradução (`BLEU`/`chrF` via `sacrebleu`).
  4. Iniciar experimentos modernos em `pytorch_exp/` (nanoGPT).

## Exportação & Quantização TFLite para ESP32-S3 (`dgx_02`)

Pipeline autocontida em [`export/dgx_tensorflow_exp_mini_model/dgx_02_translate_tinystories_200k_batch_optimization/`](export/dgx_tensorflow_exp_mini_model/dgx_02_translate_tinystories_200k_batch_optimization/) separada em **`export_tflite.ipynb`** (conversão + quantização) e **`evaluate_tflite.ipynb`** (auditoria de grafo, métricas no teste oficial e traduções).

**Estratégia de deploy no ESP32-S3:** carregar os arquivos `.tflite` (Encoder + Decoder) e vocabulários BPE direto de uma partição **LittleFS** na Flash, sem embutir arrays `.h` no firmware.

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
- **Alvo principal para LittleFS (`len64_w8a8_safe`):** `367 KB` (Encoder) + `797 KB` (Decoder) = **`1,13 MB` na Flash**, maior tensor de ativação **`16 KB`** (arena estimada **`~72 KB`**, cabendo até na SRAM interna), apenas **13 opcodes limpos** (`ADD`, `BATCH_MATMUL`, `DEQUANTIZE`, `FULLY_CONNECTED`, `GATHER`, `MEAN`, `MUL`, `QUANTIZE`, `RESHAPE`, `RSQRT`, `SOFTMAX`, `SUB`, `TRANSPOSE`).
- **Alternativa máxima qualidade (`len64_dynamic_int8`):** **`1,09 MB` na Flash** (pesos INT8 + ativações FP32), mantendo **99,5% da qualidade do FP32** (`BLEU 64.78`, `Acc 80.63%`) caso a latência sem SIMD INT8 seja aceitável no ESP32-S3.
- **Máscara `-20.0` vs. `-1e9`:** trocar apenas a constante da máscara de atenção de `-1e9` para `-20.0` elevou o Full INT8 de `31.52% → 73.65%` de acurácia e `+31` pontos de BLEU (`19.98 → 51.06`).
- **`DecoderStep` (`gather(axis=0)` antes do `Dense(4096)`):** reduziu a arena estimada de `2.592 KB → 72 KB` (**36× menos RAM**) e acelerou o decoder em ~32% vs. `FullSeq`.
- **`W8A16` descartado:** ativações `INT16` simétricas (`zero_point=0`) no TFLite causaram colapso numérico no `LayerNorm`/`RSQRT`/`BatchMatMul`.
