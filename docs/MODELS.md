# Arquiteturas do Repositório — Treinamento vs. Inferência Embarcada (ESP32-S3)

Este documento descreve em detalhes as **duas arquiteturas** utilizadas neste projeto:

1. **Arquitetura de Treinamento (Transformer Encoder–Decoder):** usada na GPU (RTX 3090 / H100) em duas variantes — **Padrão (sem Weight Tying)** e **3-way Weight Tying** (`dgx_05` e `dgx_06`).
2. **Arquitetura de Inferência Embarcada (`ExportEncoder` + `ExportDecoderStep`):** grafo refatorado **sem retreinar** (mesmos pesos) para rodar em microcontroladores (**ESP32-S3** via **ESP-TFLite-Micro + LittleFS**).

---

## 1. Arquitetura de Treinamento — Transformer Encoder–Decoder

Baseada no Transformer original (*Attention Is All You Need*, Vaswani et al., 2017) com normalização **Post-LN**, implementado em `model.py` (TensorFlow / Keras 3).

### 1.1 Diagrama da Arquitetura (com 3-way Weight Tying)

```mermaid
flowchart TD
    SRC["Entrada EN (source_ids: B x L)"] --> EMB_ENC["Embedding (V x d_model) * sqrt(d_model)"]
    EMB_ENC --> POS_ENC["+ Positional Encoding Senoidal"]
    POS_ENC --> DROP_ENC["Dropout (0.1)"]

    subgraph ENC ["Encoder (x N camadas)"]
        direction TB
        E_MHA["Multi-Head Self-Attention (bidirecional + padding mask)"]
        E_LN1["Add & LayerNorm (Post-LN)"]
        E_FFN["FFN: Dense(ffn_units, ReLU) -> Dense(d_model)"]
        E_LN2["Add & LayerNorm (Post-LN)"]
        E_MHA --> E_LN1 --> E_FFN --> E_LN2
    end

    DROP_ENC --> E_MHA
    E_LN2 --> ENC_OUT["encoder_outputs (B x L x d_model)"]

    TGT["Alvo PT deslocado (decoder_inputs: B x L-1)"] --> EMB_DEC["Embedding (V x d_model) * sqrt(d_model)"]
    EMB_DEC --> POS_DEC["+ Positional Encoding Senoidal"]
    POS_DEC --> DROP_DEC["Dropout (0.1)"]

    subgraph DEC ["Decoder (x N camadas)"]
        direction TB
        D_MHA1["Masked Self-Attention (causal + padding mask)"]
        D_LN1["Add & LayerNorm (Post-LN)"]
        D_MHA2["Cross-Attention (Q=Decoder, K/V=Encoder)"]
        D_LN2["Add & LayerNorm (Post-LN)"]
        D_FFN["FFN: Dense(ffn_units, ReLU) -> Dense(d_model)"]
        D_LN3["Add & LayerNorm (Post-LN)"]
        D_MHA1 --> D_LN1 --> D_MHA2 --> D_LN2 --> D_FFN --> D_LN3
    end

    DROP_DEC --> D_MHA1
    ENC_OUT -->|"Keys e Values"| D_MHA2

    D_LN3 --> PROJ["Output Projection (Dense ou TiedEmbeddingOutput: x @ W^T + b)"]
    PROJ --> LOGITS["Logits (B x L-1 x V) -> Masked Sparse Cross-Entropy (FP32)"]

    WT["Matriz Compartilhada W (V x d_model) — 3-way Weight Tying"]
    WT -.->|"compartilha pesos"| EMB_ENC
    WT -.->|"compartilha pesos"| EMB_DEC
    WT -.->|"usa W^T na saida"| PROJ
```

### 1.2 Conceitos-Chave dos Blocos

- **Embeddings + Escala ($\sqrt{d_{\text{model}}}$):** converte IDs inteiros em vetores densos de dimensão `d_model`. A multiplicação por $\sqrt{d_{\text{model}}}$ (`8.0` em `d=64`; `11.31` em `d=128`) garante que a norma dos embeddings não seja ofuscada ao somar o *Positional Encoding*.
- **Positional Encoding Senoidal:** injeção determinística de posição (sem parâmetros treináveis), usando senos nas dimensões pares e cossenos nas ímpares. Permite que o modelo treinado em `L=512` seja truncado para `L=64` ou `L=128` na inferência sem alterar os pesos.
- **Scaled Dot-Product Attention & Multi-Head Attention:**
  $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M\right) V$$
  onde $d_k = d_{\text{model}} / H$ (`head_depth`: `16` em `d=64, H=4`; `32` em `d=128, H=4`) e $M$ é a máscara aditiva (`-1e9` no treino).
  - **Encoder Self-Attention:** cada token em inglês enxerga toda a frase (exceto posições `PAD`).
  - **Decoder Masked Self-Attention:** combina *padding mask* + *look-ahead mask* triangular superior, impedindo que a posição $t$ veja tokens futuros $> t$ durante o *teacher forcing*.
  - **Decoder Cross-Attention:** ponte entre os dois idiomas — as *Queries* ($Q$) vêm do português já gerado e consultam as *Keys* ($K$) e *Values* ($V$) vindas da saída final do Encoder em inglês.
- **Position-wise FFN:** MLP de duas camadas aplicada independentemente a cada token (`Dense(ffn_units, ReLU) → Dense(d_model)`), responsável por grande parte da capacidade não-linear e memória factual da rede.
- **Post-LN (`LayerNormalization`, $\epsilon = 10^{-6}$):** aplica a normalização **após** a soma residual (`LayerNorm(x + Dropout(SubLayer(x)))`).
- **3-way Weight Tying (`tie_weights=True`, `dgx_05` e `dgx_06`):**
  - Exige um **vocabulário compartilhado bilíngue** (`ByteLevel BPE 8.192`, `0 [UNK]`).
  - Reutiliza **uma única matriz `W` (`[8192, d_model]`)** no `encoder.embedding`, `decoder.embedding` e na camada de saída (`TiedEmbeddingOutput`: `logits = x @ W^T + bias`).
  - **Por que funcionou tão bem no `dgx_06`:** em vez de gastar 90% dos parâmetros em 3 tabelas redundantes (`dgx_04`: `1,57M` em embeddings + `167k` no corpo), o Weight Tying liberou orçamento para **quadruplicar o corpo** (`d=64→128`, `FFN=128→256`, `663k` no corpo) mantendo **menos parâmetros totais** (`1,72M` vs `1,75M`), elevando a acurácia no teste de **`84,35% → 89,89%`**.

### 1.3 Comparativo das Variantes de Treinamento

| Variante | Experimentos | `d_model` | `L` (camadas) | `H` (heads) | `FFN` | Vocab | Weight Tying | Params Corpo | Params Vocab | **Total Params** | Melhor Test Acc |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| **Mini 4k (Untied)** | `local/01`, `dgx_01`–`03` | 64 | 2 | 4 | 128 | 4.096 sep. | Não | 167.424 | 790.528 | **957.952** | 81,45% (`dgx_02`) |
| **Mini 8k (Untied)** | `dgx_04` | 64 | 2 | 4 | 128 | 8.192 bil. | Não | 167.424 | 1.581.056 | **1.748.480** | 84,35% |
| **Mini 8k (Tied)** | `dgx_05` | 64 | 2 | 4 | 128 | 8.192 bil. | **Sim (3-way)** | 167.424 | 532.480 | **699.904** | 81,16% |
| **Sweet Spot 8k (Tied)** 🏆 | **`dgx_06`** | **128** | **2** | **4** | **256** | **8.192 bil.** | **Sim (3-way)** | **662.528 (4×)** | **1.056.768** | **1.719.296** | **89,89%** |

---

## 2. Arquitetura de Inferência Embarcada — TFLite Micro (`ExportEncoder` + `ExportDecoderStep`)

No treinamento, o Transformer processa entrada e alvo juntos em paralelo (`L=512`), usa operações dinâmicas (`RANGE`, `SIN`, `COS`, `MATRIX_BAND_PART`), máscara `-1e9` e projeta **todos** os `L` tokens na saída (`[1, L, V]`). Isso é inviável em um microcontrolador como o **ESP32-S3** (SRAM de 512 KB, PSRAM de 8 MB, Flash de 8–16 MB).

A arquitetura de exportação (`export_tflite.ipynb`) reescreve o grafo **preservando matematicamente 100% dos pesos treinados** (erro máximo FP32 $< 10^{-5}$):

### 2.1 Diagrama da Arquitetura Embarcada (2 Modelos `.tflite` + Loop no Firmware)

```mermaid
flowchart LR
    subgraph HOST_C ["Firmware ESP32-S3 (C/C++ + LittleFS)"]
        TXT["Texto EN"] --> TOK["ByteLevel BPE Tokenizer"]
        TOK --> SRC_IDS["source_ids (1 x L, int32)"]
        TOK --> BIAS["attn_bias (1 x 1 x 1 x L, float32: 0 ou -20.0)"]
    end

    subgraph ENC_TFL ["1. encoder.tflite (roda 1x por frase)"]
        direction TB
        E_IN["GATHER emb_table * sqrt(d) + const_pos_enc"]
        E_BLK["2x EncoderLayer (FULLY_CONNECTED + BATCH_MATMUL + TFLM LayerNorm)"]
        E_IN --> E_BLK
    end

    SRC_IDS --> E_IN
    BIAS --> E_BLK
    E_BLK --> ENC_MEM["encoder_outputs em RAM (1 x L x d_model)"]

    subgraph DEC_TFL ["2. decoder.tflite (roda 1x por token gerado)"]
        direction TB
        D_IN["GATHER emb_table * sqrt(d) + const_pos_enc"]
        D_BLK["2x DecoderLayer (const look_ahead -20.0 + Cross-Attn + TFLM LayerNorm)"]
        D_GATH["GATHER apenas step_idx (1 x d_model) — corta arena 36x!"]
        D_OUT["FULLY_CONNECTED (1 x V) -> logits do proximo token"]
        D_IN --> D_BLK --> D_GATH --> D_OUT
    end

    ENC_MEM -->|"reutilizado a cada step"| D_BLK
    BIAS --> D_BLK

    subgraph LOOP ["Loop Autorregressivo no Firmware"]
        direction TB
        ARGMAX["Argmax (+ repetition_penalty opcional)"]
        BUF["Atualiza decoder_ids[step+1] e incrementa step_idx"]
        DETOK["Para em [END] ou L-1 -> Detokenizer PT-BR"]
        ARGMAX --> BUF
        ARGMAX --> DETOK
    end

    D_OUT --> ARGMAX
    BUF -->|"decoder_ids (1 x L) + step_idx (1)"| D_IN
```

### 2.2 As 5 Transformações Estruturais para ESP32-S3 (TFLite Micro)

1. **Separação `ExportEncoder` + `ExportDecoderStep`:**
   - O Encoder roda **apenas 1 vez** por frase e grava `encoder_outputs` (`[1, L, d_model]`) na RAM.
   - O Decoder reutiliza `encoder_outputs` em todos os passos do loop autorregressivo, evitando recomputar o Encoder a cada novo token gerado.
2. **Comprimento fixo (`L=64` ou `L=128`) + `gather(step_idx)` antes da saída:**
   - Reduz a atenção $O(L^2)$ em **16×–64×** frente a `L=512`.
   - Em vez de multiplicar `[L, d_model] × [d_model, V]` (que exige `[1, 64, 8192]` na RAM), o `ExportDecoderStep` faz `tf.gather(x_2d, step_idx, axis=0)` e projeta **apenas 1 vetor `[1, d_model] → [1, V]`** — reduzindo a Tensor Arena em **36×** (`2.592 KB → 72 KB` medido no `dgx_02`).
3. **Grafo 100% estático e TFLM-Friendly (12–13 opcodes limpos):**
   - **Pesos em `tf.constant`:** elimina `READ_VARIABLE` do Keras 3 (`_freeze_output_projection` transpõe `shared_embedding` automaticamente quando há Weight Tying).
   - **Constantes pré-computadas:** `PositionalEncoding` e `look_ahead_bias` viram tensores constantes no FlatBuffer (elimina `RANGE`, `SIN`, `COS`, `POW`, `MATRIX_BAND_PART`).
   - **`LayerNorm` reescrita (`diff = x - mean; diff * diff`):** elimina `SQUARED_DIFFERENCE`, usando apenas `MEAN`, `SUB`, `MUL`, `ADD`, `RSQRT`.
   - **`Dense` 2D:** projeções 3D são achatadas para 2D (`Reshape → MatMul + Bias → Reshape`), garantindo fusão em `FULLY_CONNECTED` (acelerado pelo `ESP-NN`).
4. **Máscara de atenção INT8-safe (`-20.0` em vez de `-1e9`):**
   - Como $e^{-20} \approx 2 \times 10^{-9} \approx 0$ após o `Softmax`, `-20.0` produz o mesmo efeito lógico de `-1e9` em FP32, mas **não destrói o range dinâmico do quantizador INT8** (no `dgx_02`, trocar `-1e9 → -20.0` elevou o W8A8 de `31,5% → 73,7%` de acurácia e `+31 BLEU`).
5. **Estratégia de Quantização & Trade-off Flash × Qualidade (LittleFS):**
   - **Full INT8 estático (`W8A8`):** pesos e ativações em `int8` (máxima velocidade via SIMD `ESP-NN`, menor arena). Funcionou muito bem no modelo compacto `dgx_02` (`d=64`, `1,13 MB`, arena `~72 KB`, `BLEU 51,06`), mas degradou no `dgx_06` (`d=128`, `8.192` classes) devido a **outliers de ativação** nas residuais/`LayerNorm` em quantização *per-tensor*.
   - **Dynamic Range INT8 (`W8A32`):** pesos em `int8` (4× menos Flash) e ativações em `float32` via `DEQUANTIZE` (zero colapso de outliers). No `dgx_06`, preservou **99,6% da qualidade FP32** (`BLEU 72,96`, `Acc 86,47%`, `3,95 MB` Flash, arena `~192 KB`, apenas 12 opcodes TFLM).

### 2.3 Resumo dos Dois Modelos Prontos para ESP32-S3 (LittleFS)

| Modelo Exportado | Arquitetura Base | Quantização | Flash (Enc + Dec) | Arena est. | Opcodes TFLM | Test Acc (`L=64`) | BLEU | Perfil de Uso |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`dgx_02 / len64_w8a8_safe`** | `d=64, L=2`, 4k sep. | Full INT8 (`W8A8`) | **1,13 MB** | **~72 KB** | 13 | 73,65% | 51,06 | Máxima velocidade (`ESP-NN` INT8) e menor Flash. |
| **`dgx_06 / len64_dynamic_int8`** 🏆 | `d=128, L=2`, 8k Tied | Dynamic (`W8A32`) | **3,95 MB** | **~192 KB** | **12** | **86,47%** | **72,96** | **Qualidade máxima** (tradução quase nativa, ~0% perda vs FP32). |

**Inventário completo dos 12–13 opcodes exigidos no `MicroMutableOpResolver`:**
`ADD`, `BATCH_MATMUL`, `DEQUANTIZE`, `FULLY_CONNECTED`, `GATHER`, `MEAN`, `MUL`, `RESHAPE`, `RSQRT`, `SOFTMAX`, `SUB`, `TRANSPOSE` *(+ `QUANTIZE` no `W8A8`)*. **Zero operadores não suportados.**
