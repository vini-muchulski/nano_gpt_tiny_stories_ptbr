# AGENTS.md — Guia, Estado Atual e Convenções do Repositório

Repositório de experimentos de NLP sobre o dataset [`DominuZ/TinyStories-pt-BR`](https://huggingface.co/datasets/DominuZ/TinyStories-pt-BR) (colunas `text_en` e `text`, em Parquet), versionado em `https://github.com/vini-muchulski/nano_gpt_tiny_stories_ptbr.git` (branch `main`).

---

## 1. Estrutura e Responsabilidades
- `dataset/raw/TinyStories-pt-BR/data/`: 9 shards Parquet originais (`train-00000..00007` ~2,11M linhas; `validation-00000` 21.990 linhas), compartilhados entre `tensorflow_exp/`, `pytorch_exp/` e `export/` (baixáveis via `dataset/download_dataset_tiny_stories_ptbr.ipynb` ou `dataset/script_download_dataset_tiny_stories_ptbr.py --parquet-only`). **Nunca versionar no Git.**
  - Volume medido (`2.106.738` pares válidos de treino): BPE 4k antigo ≈ ~466M EN + ~466M PT (~932M); **ByteLevel BPE 8k bilíngue** ≈ **~484M EN + ~480M PT (~964M total)** (`~229` tokens/história).
- `docs/`: guias técnicos reutilizáveis (`docs/MODELS.md` com diagramas/arquiteturas e `docs/OPTIMIZE_BATCH.md` com guia universal de batch/steps/GPUs).
- `dataset/processed/`: dados pré-processados/tokenizados compartilhados. **Nunca versionar no Git.**
- `tokenizers/`: pasta raiz para tokenizadores canônicos compartilhados — já contém [`tokenizers/bpe_bytelevel_8k_bilingual/tokenizer.json`](tokenizers/bpe_bytelevel_8k_bilingual/tokenizer.json) (`541.9 KB`, 0 `[UNK]`, round-trip 100% lossless, pronto para reuso em TF, PyTorch/nanoGPT e ESP32-S3).
- `tensorflow_exp/local/`: experimentos TensorFlow/Keras executados localmente (**RTX 3090 24 GB**).
- `tensorflow_exp/dgx/`: experimentos TensorFlow/Keras executados em servidor remoto **DGX (6× H100 80GB HBM3)**.
- `tensorflow_exp/colab/`: scripts CLI prontos para **Google Colab** (`train.py`, `utils.py`, `model.py` + `TRAIN_COLAB.md`), com auto-detecção de GPU/RAM (T4/L4/A100/H100), progresso/ETA em tempo real e retomada automática via Google Drive.
  - **Atenção:** o agente **não tem acesso direto** ao servidor DGX. Fluxo: editar localmente → usuário dá push no GitHub Desktop e `git fetch origin && git reset --hard origin/main` (ou `git pull`) no DGX → após treino, usuário baixa `.zip` do DGX e atualiza `tensorflow_exp/dgx/`.
- `export/`: pipelines **100% autocontidas** de exportação e quantização para embarque (ESP32-S3). Não deve buscar código/pesos/tokenizers fora da própria pasta de exportação (apenas o dataset compartilhado em `dataset/raw/`). Separar sempre em `export_tflite.ipynb` (conversão + manifesto) e `evaluate_tflite.ipynb` (auditoria, benchmarks e traduções).
- `firmware/`: aplicações ESP32-S3 N16R8 (ESP-IDF 5.5 via PlatformIO), submódulos compartilhados em `firmware/components/` (`tflite-lib` `v1.4.4`, `esp-nn`, `esp_littlefs` `v1.23.4` + patches versionados aplicados via `apply_patches.sh`) e documentação em `firmware/docs/`.
- `pytorch_exp/`: experimentos em PyTorch (`dgx_v06`, `dgx_v07`, `dgx_v08` + resumo em [`pytorch_exp/ARCHITECHTURES.md`](pytorch_exp/ARCHITECHTURES.md)), reutilizando `tokenizers/bpe_bytelevel_8k_bilingual/tokenizer.json` e o cache `memmap` em `dataset/processed/`.
- `archive/`: tentativas e notebooks antigos preservados apenas como referência histórica; nunca importar em experimentos ativos.

---

## 2. Ambientes de Execução
- **Máquina Local:** containers Docker separados para TensorFlow+CUDA (`tf 2.18.1`) e PyTorch+CUDA em GPU **NVIDIA RTX 3090 (24 GB, CC 8.6)**. O Python do host não possui necessariamente `tensorflow`, `torch`, `pyarrow` ou `tokenizers`.
- **Servidor DGX remoto:** ambiente Conda `tf218_gpu` (`Python 3.11`, `tensorflow[and-cuda]==2.18.*`, `tokenizers==0.23.3`, `pyarrow`, `sacrebleu`, `ipywidgets`, kernel Jupyter `Python 3.11 (tf218_gpu)`) sobre **6× NVIDIA H100 80GB HBM3** compartilhadas.
- Manter `tensorflow_exp/` e `pytorch_exp/` 100% isolados em dependências.

---

## 3. Estado Atual e Handoff (onde paramos)
1. **`tensorflow_exp/local/01_translate_tinystories_200k/` — CONCLUÍDO**
   - Baseline EN→PT (`957.952` params, vocab 4k sep.), RTX 3090 FP32, `B=8`, `5` épocas (`124.500` steps, `475s/época`): `Val 0.9582`, `Test Loss 0.9877`, `Test PPL 2.6851`, `Test Acc 77.97%`.
2. **`tensorflow_exp/dgx/dgx_01_translate_tinystories_200k/` — CONCLUÍDO**
   - H100 FP32 (sem BF16/XLA), `B=128`, `20` épocas (`31.140` steps, `93.6s/época`): `Val 0.9955`, `Test Loss 1.0140`, `Test PPL 2.7565`, `Test Acc 76.53%`.
3. **`tensorflow_exp/dgx/dgx_02_translate_tinystories_200k_batch_optimization/` — CONCLUÍDO (Campeão 958k)**
   - H100 `mixed_bfloat16` + XLA, `B=64`, `WARMUP=2000`, `40` épocas (`best_epoch=39`, `121.368` steps, `46.7s/época`): `Val 0.7676`, **`Test Loss 0.7957`**, **`Test PPL 2.2159`**, **`Test Acc 81.45%`**.
4. **`export/dgx_tensorflow_exp_mini_model/dgx_02_translate_tinystories_200k_batch_optimization/` — CONCLUÍDO (Pronto para ESP32-S3 via LittleFS)**
   - `export_tflite.ipynb` + `evaluate_tflite.ipynb` validados.
   - **Vencedor Full INT8 (`len64_w8a8_safe`):** `367 KB + 797 KB = 1,13 MB` Flash, maior ativação `16 KB` (arena est. `~72 KB`), 13 opcodes TFLM limpos, `Test Loss 1.3167`, `Acc 73.65%`, `BLEU 51.06`, `chrF 68.99`.
   - **Alternativa W8A32 (`len64_dynamic_int8`):** `1,09 MB` Flash, arena est. `~192 KB`, `Acc 80.63%`, `BLEU 64.78` (99,5% do FP32).
   - **Decisão de deploy:** subir os `.tflite` (+ tokenizadores) no **ESP32-S3 via partição LittleFS** (`EXPORT_C_HEADERS = False`).
5. **`tensorflow_exp/dgx/dgx_03_translate_tinystories_2M_batch_optimization/` — CONCLUÍDO**
   - Mesma arquitetura (`957.952` params) nos **2.106.738 pares** (`int16` 4,31 GB + `from_generator` + `encode_batch` Rust), `B=128`, `WARMUP=4000`, `12` épocas (`197.496` steps, `464s/época`): `Val 0.8544`, `Test Loss 0.8144`, `Test PPL 2.2579`, `Test Acc 80.92%` + `best_model.weights.h5`.
   - *Conclusão:* provou **gargalo de capacidade** — 958k params já saturam em ~200k histórias (~44M tokens).
6. **`tensorflow_exp/dgx/dgx_04_translate_tinystories_2M_new_tokenizer/` — CONCLUÍDO**
   - Novo tokenizador compartilhado **`ByteLevel` BPE 8.192 bilíngue** (treinado em `26.2s`, `541.9 KB`, **0 `[UNK]`**, round-trip 100% lossless; copiado para `tokenizers/bpe_bytelevel_8k_bilingual/tokenizer.json`).
   - Mesma arquitetura base (`d=64, L=2, H=4, FFN=128`, `1.748.480` params sem weight tying) nos **2.106.738 pares**, `B=128`, `WARMUP_STEPS=2000`, `12` épocas (`197.496` steps, `~1045s/época`, `3h 42min` total na H100 BF16+XLA), `best_model.weights.h5` salvo.
   - Resultado (`results.json`): `best_epoch=12`, `Val 0.6771`, `Test Loss 0.6430`, `Test PPL 1.9023`, `Test Acc 84.35%` (+2,90 pp sobre `dgx_02` e +3,43 pp sobre `dgx_03`).
7. **`tensorflow_exp/dgx/dgx_05_translate_tinystories_2M_weight_tying/` — CONCLUÍDO**
   - Testou **3-way Weight Tying** (`tie_weights=True` via `TiedEmbeddingOutput` em `model.py`: `1.748.480 → 699.904` params, `-60%`), **treinamento orientado a steps** (`MAX_STEPS=200_000`, `EVAL_EVERY_STEPS=5_000`, `EARLY_STOPPING_PATIENCE=6`, `train_dataset.repeat()`) e `TF_CPP_MIN_LOG_LEVEL="2"` (zerou flood de `ptxas warning`).
   - Executado na H100 BF16+XLA em **1h 49min** (`6.546s`, `~162s/5k steps`), salvando `best_model.weights.h5` (`2,92 MB`).
   - Resultado (`results.json`): `best_step=200.000`, `Val 0.8546`, `Test Loss 0.8135`, `Test PPL 2.2557`, `Test Acc 81.16%`. Superou o `dgx_03` com 27% menos params, mas provou que cortar embeddings sem reforçar o corpo (`167k` params) gera *underfitting*.
8. **`tensorflow_exp/dgx/dgx_06_translate_tinystories_2M_expanded_model/` — CONCLUÍDO (Campeão Absoluto 🏆 — *Sweet Spot* ESP32-S3)**
   - Expandiu o corpo para **`d_model=128, L=2, H=4, FFN=256`** (`662.528` params no corpo — **4×** maior) mantendo **3-way Weight Tying** (`[8192, 128]`): **`1.719.296` params totais** (**29k a menos** que `dgx_04`!), `B=128`, `WARMUP_STEPS=2000`, `MAX_STEPS=200_000`, `EVAL_EVERY_STEPS=5_000`, H100 BF16+XLA.
   - Executado em **2h 09min** (`7.730,6s`, `~191s/5k steps`, **-42%** vs `dgx_04`), salvando `best_model.weights.h5` (`6,90 MB` FP32).
   - Resultado (`results.json`): `best_step=200.000`, **`Val 0.4125`**, **`Test Loss 0.3871`** (**-39,8%** vs `dgx_04`), **`Test PPL 1.4727`**, **`Test Acc 89.89%`** (**+5,54 pp** vs `dgx_04`). Já superou o `dgx_04` final no `step 10.000` (~7 min).
9. **`export/dgx_tensorflow_exp_mini_model/dgx_06_translate_tinystories_2M_expanded_model/` — CONCLUÍDO (Pronto para ESP32-S3 via LittleFS)**
   - `export_tflite.ipynb` + `evaluate_tflite.ipynb` validados (carregando `best_model.weights.h5` direto, `_freeze_output_projection` para `TiedEmbeddingOutput`, `ByteLevel 8k`). `len64_fp32` empatou 100% com Keras FP32 (`BLEU 73.27`, `Acc 86.64%`).
   - **Vencedor em qualidade (`len64_dynamic_int8`, W8A32):** `1,36 MB + 2,68 MB = 3,95 MB` Flash, arena est. `~192 KB`, **12 opcodes TFLM limpos**, **`Test Loss 0.7231`, `Acc 86.47%`, `BLEU 72.96`, `chrF 82.16`** (~0% de perda vs FP32). Em `L=128`, `len128_dynamic_int8` atinge `BLEU 73.77` / `Acc 87.97%` em `4,06 MB` (arena est. `~672 KB`).
   - **Achado crítico no `w8a8` estático:** no `dgx_06` (`d=128`, `8.192` classes), o `w8a8` per-tensor degradou (`BLEU 20.70`, `Acc 44.80%`) por outliers de ativação em residuais/`LayerNorm`. Assim, temos dois candidatos complementares para LittleFS no ESP32-S3: **`dgx_06 / len64_dynamic_int8`** (qualidade máxima, `3,95 MB`, W8A32) e **`dgx_02 / len64_w8a8_safe`** (Full INT8 SIMD, `1,13 MB`, `BLEU 51.06`).
10. **`tensorflow_exp/local/07_translate_tinystories_2M_expanded_model/` — CONCLUÍDO (Réplica local do `dgx_06` na RTX 3090)**
   - Mesma arquitetura (`1.719.296` params, `d=128`, Weight Tying 3-way), `mixed_bfloat16` + XLA, `B=64`, `EVAL_B=128`, `MAX_STEPS=200_000` (`6,08` épocas equiv.), `del train_pairs, validation_pairs` após tokenizar.
   - Executado em **5h 05min** (`18.292s`, `~456s/5k steps`, zero OOM), salvando `best_model.weights.h5` (`6,90 MB`).
   - Resultado (`results.json`): `best_step=200.000`, `Val 0.4323`, **`Test Loss 0.4059`**, **`Test PPL 1.5007`**, **`Test Acc 89.52%`** (apenas `-0,37 pp` da H100 vendo metade dos tokens, e sem repetição no greedy em `"Mrs. Miller"`).
11. **`tensorflow_exp/colab/colab_06_translate_tinystories_2M_expanded_model/` & `dataset/script_download_dataset_tiny_stories_ptbr.py` — PRONTO PARA USO**
   - Pipeline 100% CLI (`train.py` + `utils.py` + `model.py`) + guia `tensorflow_exp/colab/TRAIN_COLAB.md`: auto-detecção GPU/RAM (`BF16` em L4/A100/H100; `FP32` na T4 porque `-1e9` dá `NaN` em `fp16`), proteção de `sys.path` contra shadowing da pasta local `tokenizers/`, progresso/ETA limpo e retomada automática via Google Drive.
12. **`firmware/` (ESP32-S3 N16R8 — ESP-IDF 5.5 / TFLM `v1.4.4` / `esp-nn` / LittleFS) — VALIDADO EM HARDWARE:**
   - **`firmware/esp32-s3-code-v2/` (`dgx_02` W8A8):** `1,14 MB` modelos, arenas `67,8 / 137,7 KB`, `6,01 MB` PSRAM livre, `enc ~177 ms`, `dec ~325 ms/tok` (`3,1 tok/s`), `BpeEncoder` 4/4 exato; `OPTRACE` comprovou `op=0..3` bit-exact e `±1 LSB` em `op=4` por double-rounding (`esp-nn`) vs. single-rounding (LiteRT x86_64).
   - **`firmware/esp32-s3-code-v2-dynamic_int8/` (`dgx_02` W8A32):** `1,09 MB` modelos, arenas `204,6 / 340,5 KB`, `5,79 MB` PSRAM livre, `enc ~181 ms`, `dec ~335 ms/tok` (`3,0 tok/s`, `+3%` vs. W8A8) usando `hybrid-fc-f32-i8-esp-nn.patch` (`esp_nn_dot_s8_unaligned_esp32s3`); `source_ids` 4/4, `target_ids` 1/4 (quantização dinâmica simétrica vs. assimétrica do LiteRT).
   - **`firmware/esp32-s3-code-v6-len64_dynamic_int8/` (`dgx_06` `L=64` W8A32 — Campeão Embarcado 🏆):** `3,95 MB` modelos + `542 KB` `tokenizer.json` único (`BpeTokenizer` ByteLevel 8k lossless em C++), arenas `272,1 / 538,0 KB`, `2,55 MB` PSRAM livre (zero leak), `enc ~370 ms`, `dec ~635 ms/tok` (`1,57 tok/s`), **`source_ids 4/4 True` e `target_ids 4/4 True`** contra LiteRT `BUILTIN_REF` (parágrafo de 3 frases `39→38` tokens em `25,1 s` mantendo concordância de gênero).
   - **`firmware/esp32-s3-code-v6-len128_dynamic_int8/` (`dgx_06` `L=128` W8A32):** `4,06 MB` modelos + `542 KB` `tokenizer.json`, arenas `784,4 / 1274,2 KB`, `1,14 MB` PSRAM livre (zero leak), `enc ~970 ms`, `dec ~1705 ms/tok` (`0,59 tok/s`), **`source_ids 4/4 True` e `target_ids 4/4 True`** contra LiteRT `BUILTIN_REF`.
13. **`pytorch_exp/dgx/dgx_v06_pth_tinystories/` & `export/dgx_pytorch/export_esp_dl_dgx_v06_pth_tinystories/` — CONCLUÍDO**
   - Paridade 1:1 com TF `dgx_06` (`1.719.296` params, `2E/2D`, `200k` steps em `79,8 min` — `-38%` vs TF): `Val 0.4180`, `Test Loss 0.3927`, `PPL 1.4810`, `Test Acc 89.77%`.
   - Exportação **ESP-DL (`L=64`, `esp-ppq 1.3.18`)** validada: `onnx_fp32` (`BLEU 72.78`), **`w8a8` (`3,84 MB`, `BLEU 72.76`, `Acc 85.63%`)**, **`w8a16` (`5,93 MB`, `BLEU 72.77`, `Acc 85.60%`)**.
14. **`pytorch_exp/dgx/dgx_v07_pth_tinystories_modern/` & `export/dgx_pytorch/export_esp_dl_dgx_v07_pth_tinystories_full/` — CONCLUÍDO**
   - Arquitetura moderna `4E/2D`, `d=128`, `H=4`, `SwiGLU=256`, Pre-Norm `RMSNorm`, `RoPE`, `QK-Norm`, sem bias, 3-way tying (`2.165.248` params), `AdamW(fused)` + Cosine (`100k` steps, `42,9 min`): `Val 0.3542`, **`Test Loss 0.3344`**, **`PPL 1.3971`**, **`Test Acc 92.03%`**, `BLEU 68.59 / chrF 79.01` (`200` amostras).
   - **QAT PoT `w8a8`** (`+8k` steps, `13,3 min`): `Test Loss 0.2945`, `PPL 1.3425`, `Test Acc 91.95%`, `BLEU 67.86 / chrF 78.49`.
   - Exportação **ESP-DL (`L=64`, `opset 23` com `RMSNormalization` nativo + embedding `INT8` em `w8a16`)** validada:
     - **`v07` base `w8a16` (`4,43 MB`):** `Loss 0.6686`, **`Acc 87.62%`**, **`BLEU 77.24`**, **`chrF 84.30`** (melhor qualidade embarcada).
     - **`v07` QAT `w8a8` (`4,34 MB`):** `Loss 0.7032`, **`Acc 86.43%`**, **`BLEU 74.75`**, **`chrF 82.73`** (`+6,44` BLEU sobre PTQ puro `68.31`, superando `v06 onnx_fp32`).
15. **`pytorch_exp/dgx/dgx_v08_pth_tinystories_jin_hf/`, `export/dgx_pytorch/export_esp_dl_dgx_v08_kvcache/` & `firmware/esp-dl-firmware/esp_dl_dgx_v08_kvcache/` — CONCLUÍDO (Campeão Embarcado ESP32-S3 🏆)**
   - `6E/2D`, `d=128`, **GQA 2:1 (`H=4, kv_heads=2`)**, `SwiGLU=384`, `RMSNorm`, `RoPE`, `QK-Norm`, contrato nativo de KV-cache (`encode_kv` + `decode_step`), **`2.722.944` params**.
   - **Base (`100k` steps, `56,2 min`):** `Val 0.3343`, `Test Loss 0.3154`, `PPL 1.3708`, `Test Acc 92.46%`, `BLEU 69.28 / chrF 79.38` (`200` amostras via KV-cache).
   - **QAT PoT `w8a8` (`+8k` steps, `16,6 min`):** `Val 0.2960`, `Test Loss 0.2774`, `PPL 1.3197`, `Test Acc 92.34%`, `BLEU 68.77 / chrF 79.02`.
   - **Exportação ESP-DL `3.3.18` (KV-cache explícito, `L=64`, `opset 23`, sem `Gather`/`Split`, `emb_table.bin` externo único de `1,00 MB`, `RMSNorm scale FP32`):**
     - **`v08` QAT `w8a8` (`3,89 MB` totais):** `Loss 0.6338`, `Acc 86.83%`, `BLEU 74.83`, `chrF 83.63`.
     - **`v08` QAT `w8a16` (`3,95 MB` totais):** `Loss 0.5832`, `Acc 88.41%`, `BLEU 75.86`, `chrF 83.38`.
     - **`v08` base `w8a8` (`3,89 MB` totais):** `Loss 0.6568`, `Acc 87.70%`, `BLEU 75.89`, `chrF 83.84`.
   - **Validado em hardware no ESP32-S3 N16R8 (`firmware/esp-dl-firmware/esp_dl_dgx_v08_kvcache/`, `v08 QAT w8a8`, partições dedicadas `enc_mod`/`dec_mod` + LittleFS `tokenizer.json` + `emb_table.bin`):**
     - **`Decoder self-test: OK` bit-exact** (`code=0` nas 5 saídas, incluindo `logits [1, 8192]`), `4/4` frases padrão idênticas ao ESP-PPQ no PC.
     - **Velocidade (`mode=multi`):** Encoder `~269 ms`, Decoder **`39,1 – 43,8 ms/tok` (`22,8 – 25,6 tok/s`, `~15×` mais rápido que TFLM `v6`)**, frase completa em `0,71 – 0,91 s`, parágrafo de 3 frases (`48→48` tokens) em `2,23 s`.
     - **Memória:** **`3,85 MB` PSRAM livre** (`3.856.156 B`, zero leak).
16. **`pytorch_exp/dgx/dgx_v09_pth_tinystories_m_teacher/` — CONCLUÍDO (Modelo Professor / Campeão Absoluto 🏆)**
   - Arquitetura Chinchilla p/ `TinyStories-pt-BR`: **`6E/6D`, `d=384`, GQA 2:1 (`H=6, kv_heads=3, D=64`), `SwiGLU=1024`, `RMSNorm`, `RoPE`, `QK-Norm`, sem bias, 3-way tying, `25.278.720` params (`~25,3M`)**.
   - Treinado na H100 (`BF16` + `torch.compile`, `B=128`, `peak_lr=8e-4 → 3e-5`, `warmup=4k`, `dropout=0.1`, `wd=0.05`, **`label_smoothing=0.0`** p/ preservar *dark knowledge* em KD, `100k` steps em `4h 15m`):
     - `20/20` validações com `best=SIM`, zero overfitting (`train 0.1245 / val 0.1381 / test 0.1284`).
     - **`Val Loss 0.1381`**, **`Test Loss 0.1284`** (`-59,3%` vs `v08`), **`Test PPL 1.1370`**, **`Test Acc 95.70%`** (`+3,24 pp`), **`BLEU 74.40 / chrF 82.38`** (`200` histórias greedy, `+5,12` BLEU).
17. **Próximos passos:**
   - **Destilação (`v09-M` → `v10` embarcado ESP32-S3):** aplicar **Sequence-Level KD** (`beam=4` sobre o conjunto de treino) e/ou **Online Logit KD** (`BF16`) + QAT `w8a8` para transferir o salto de qualidade do `v09-M` (`95.70%` Acc) para a arquitetura embarcada (`2,7M` params, `~25 tok/s`).
   - **Benchmark `w8a16` e modos `single`/`auto` no ESP32-S3:** testar `Upload Models W8A16` e `/profile` no firmware `v08` (e opcionalmente `esp_wifi_set_ps(WIFI_PS_NONE)` para eliminar latência de modem sleep).

---

## 4. Diretrizes de Otimização de Batch Size, Steps e GPU
- **O que ajusta os pesos são os *steps*, não as épocas:** $\text{steps/época} = \lceil N / B \rceil$. Aumentar $B$ reduz proporcionalmente os steps/época — sem compensar com mais épocas e/ou LR maior, a convergência piora (como visto no `dgx_01`: `B=128`, `31k` steps vs `local/01`: `B=8`, `124k` steps).
- **Como buscar o batch ideal (maximizar GPU + ter muitos steps):**
  1. Primeiro extrair a velocidade real do hardware **sem** inflar o batch à toa: ativar **`mixed_bfloat16`** (Hopper/Ampere) + **XLA (`jit_compile=True`)** + `drop_remainder=True`.
  2. Escolher o **menor `BATCH_SIZE` que já sature bem a GPU** sem ultrapassar o ***critical batch size*** (acima dele há retorno decrescente e *large-batch generalization gap*).
     - Referência validada neste repo (H100 + BF16 + XLA): **`B=64`** para `200k` amostras (~3.112 steps/época, 40 épocas = ~124k steps em ~31 min); **`B=128`** para `2,1M` amostras (~16.458 steps/época, 12 épocas = ~197k steps).
  3. Ao escalar $B$ por $k\times$, ajustar o **LR** (regra prática no Adam: $\text{LR} \propto \sqrt{k}$) e recalibrar **`WARMUP_STEPS`** (no Noam schedule, `WARMUP_STEPS` muito alto reduz o pico de LR — por isso `WARMUP_STEPS=2000` rendeu melhor que `4000`).
  4. **Capacidade × Dados (Chinchilla) & Weight Tying:** sempre equilibrar parâmetros e tokens (~20 tokens/parâmetro). Modelos de ~1M saturam em ~200k histórias (~44M tokens); para ~480M tokens/idioma (2,1M histórias), aumentar a capacidade do **corpo** traz ganhos massivos. **Weight Tying** funciona melhor quando os parâmetros economizados nas embeddings são **realocados para um corpo maior** (`dgx_06`: `d=128` + tying → `89.89%` com `1,72M` params vs `dgx_04`: `d=64` sem tying → `84.35%` com `1,75M` params); apenas cortar embeddings mantendo `d=64` (`dgx_05`) gera *underfitting*.
  5. **Treinamento orientado a Steps (padrão a partir do `dgx_05`):** preferir `MAX_STEPS` + `EVAL_EVERY_STEPS` com `train_dataset.repeat()` em vez de `EPOCHS` — garante orçamento exato de updates independentemente do tamanho do dataset, validação frequente em corpora grandes (ex.: a cada 5k steps) e retomada precisa via `completed_steps`.
  6. **Orçamento prático de Steps (retorno decrescente medido em `dgx_06` e `local/07`):** com Noam, `0 → 50k` steps já entrega ~98,8% da acurácia final (`88,3%`/`87,9%`), `50k → 100k` ganha `+0,60 pp` e dobrar de `100k → 200k` (+100% do tempo) rende apenas `+0,47 pp` (`-0.023` na `val_loss`). **Regra prática:** usar **`50k` steps** para ablações rápidas, **`80k–100k` steps** para treinos padrão (especialmente no Colab/3090, idealmente com **Cosine Decay** para espremer o polimento final sem ir a 200k), e reservar **`200k` steps** apenas para o treino final de produção.

---

## 5. Protocolo Científico Obrigatório (Opção B)
- **Splits sem vazamento:** `validation` (`5k` disjuntos do `train`), `train` (restante do `train-*.parquet`), `test` (`validation-*.parquet` completo `21.990` pares, mantido **intocado** até a avaliação final).
- **Deduplicação:** remover sobreposições textuais entre `train`, `validation` e `test` e validar com `assert` antes de treinar.
- **Tokenizadores:** treinar **exclusivamente** no conjunto de treino; validar round-trip lossless (`assert decode(encode(text)) == text`) e `[UNK] == 0` no `ByteLevel`.
- **Registro:** salvar `results.json` padronizado + `best_model.weights.h5` e atualizar `README.md`.

---

## 6. Armadilhas Conhecidas (Lições Aprendidas)
- **`tokenizers >= 1.0.0`:** omitiu `tokenizers.trainers` (`BpeTrainer`). Fixar `"tokenizers<1.0.0"` em notebooks de treino de tokenizador e usar lazy import dentro de `SubwordTokenizer.train()`.
- **Shadowing da pasta local `tokenizers/`:** sempre usar `sys.path.append(...)` (nunca `sys.path.insert(0, ...)`).
- **Datasets grandes (2M+ amostras) no TF:** `tf.data.Dataset.from_tensor_slices` falha acima de **2 GB** (limite do Protobuf). Usar `np.int16` (quando `vocab <= 32767`), tokenização em chunks com `encode_batch` (Rust) e `tf.data.Dataset.from_generator` com `rng.permutation` global por época e `output_signature` estática.
- **Resolução dinâmica de diretórios:** `REPO_ROOT` busca `dataset/raw/TinyStories-pt-BR/data`; `MODEL_DIRECTORY` busca `model.py` nos pais (exceto em `export/`, que é 100% autocontido).
- **XLA (`jit_compile=True`) + `mixed_bfloat16` no TF 2.18 / H100:** `tf.cast(logits, tf.float32)` em `masked_loss`, `step + 1.0` no Noam schedule (evita `rsqrt(0)`), `optimizer.build(transformer.trainable_variables)` antes do XLA, `drop_remainder=True` só no treino, e `os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"` **antes** de importar o TF (silencia o flood de `ptxas warning: Registers are spilled...`). No `TiedEmbeddingOutput`, fazer cast explícito de `embedding_layer.embeddings` e `bias` para `inputs.dtype`.
- **Sincronização Git no DGX:** sempre rodar `git fetch origin` **antes** de `git reset --hard origin/main` (nesta ordem, sem `git pull`) para atualizar o DGX após commits vindos do PC local — isso substitui arquivos `untracked` que passaram a ser versionados no remoto sem apagar `dataset/raw/` nem `checkpoints/` (ignorados no `.gitignore`).
- **Exportação TFLite / TFLite Micro (Keras 3 / TF 2.18 → ESP32-S3):**
  - *Restore `tf.train.Checkpoint` Keras 3:* pesos ficam em `optimizer/_trainable_variables/...`; sempre restaurar com `optimizer.build(...)` + `assert sanity_loss < 1.5` (ou carregar `best_model.weights.h5` direto).
  - *Pesos em `tf.constant`:* extrair via `layer.get_weights()` (elimina `READ_VARIABLE` vazios do Keras 3) e usar `Dense` 2D para fundir em `FULLY_CONNECTED`.
  - *Máscara INT8:* usar **`-20.0`** (nunca `-1e9`, que colapsa o W8A8 de `73.7%` → `31.5%`).
  - *`LayerNorm` & `W8A16`:* usar `diff = x - mean; diff * diff` (elimina `SQUARED_DIFFERENCE`); evitar `W8A16` neste Transformer (colapso de `INT16` simétrico em `LayerNorm`/`RSQRT`/`BatchMatMul`).
  - *`DecoderStep`:* `tf.gather(..., axis=0)` antes de `output_projection` reduz arena de `2.592 KB → 72 KB` (36×).
  - *`TiedEmbeddingOutput` & `int16`:* usar `_freeze_output_projection()` (extrai `embedding.T` + `bias` como `tf.constant`) e sempre dar `.astype(np.int32)` em arrays vindos de `encode_parallel_pairs` (que retorna `np.int16` no `dgx_03+`) antes de passar para `tf.function` / `Interpreter`.
  - *Outliers em `W8A8` per-tensor (`d_model >= 128`):* modelos mais capazes acumulam outliers de ativação nas residuais/`LayerNorm`, degradando `w8a8` estático (`dgx_06`: `BLEU 73 → 20.7`). Usar **`dynamic_int8` (W8A32)** para preservar 99,6% do FP32 (`BLEU 72.96`) ou aplicar SmoothQuant/QAT se precisar de Full INT8.
- **Firmware ESP32-S3 (`esp-tflite-micro v1.4.4` / LittleFS / `esp-nn`):**
  - *`LFS_NAME_MAX = 32`:* `mklittlefs` limita nomes em `data/` a ≤ 31 chars (usar nomes curtos: `enc_dyn8.tflite`, `dec_dyn8.tflite`, `tokenizer.json`).
  - *`cJSON_Parse` em RAM interna:* com `CONFIG_SPIRAM_MALLOC_ALWAYSINTERNAL=16384`, redirecionar `cJSON_InitHooks` para PSRAM ao carregar `tokenizer*.json` (`~260–542 KB`), liberando a árvore JSON antes de carregar os `.tflite`.
  - *`GreedyMemoryPlanner` no loop autoregressivo:* recopiar todos os inputs do Decoder (`decoder_ids`, `cross_attn_bias`, `encoder_outputs`, `step_idx`) antes de **cada** `Invoke()` — sem isso, `step=1` falha em `GATHER` (`status 1`).
  - *`FULLY_CONNECTED` híbrido (`F32 × I8 → F32`):* stock TFLM `v1.4.4` rejeita `dynamic_int8`; requer `firmware/components/patches/tflite-lib/hybrid-fc-f32-i8-esp-nn.patch` (SIMD `esp_nn_dot_s8_unaligned_esp32s3` para `accum_depth % 16 == 0`).
  - *`esp-nn` suporta apenas `INT8`:* não possui kernels `FP16`/`FP32` (ESP32-S3 só tem FPU escalar `FP32` e PIE 128-bit `INT8`/`INT16`).
  - *Arredondamento W8A8 (`esp-nn` vs. LiteRT x86_64):* double-rounding vs. single-rounding gera diferença legal de `±1 LSB` no 1º `FULLY_CONNECTED` (`op=4`), que pode inverter `argmax` em modelos `w8a8`.
- **Firmware ESP32-S3 (`espressif/esp-dl ==3.3.18` / `esp-ppq 1.3.18`):**
  - *`Gather` dinâmico (`dl_module_gather.hpp:45`):* exige `indices` constante; externalizar embeddings em `emb_table.bin` único (`1,00 MB` INT8) e passar `rope_cos`/`rope_sin` como entradas no decoder (também economiza `~1 MB` PSRAM).
  - *`Split` sem vetor `m_split` (`dl_module_split.hpp:65-71`):* trata `num_outputs` como tamanho da fatia; substituir `torch.split` por slicing explícito (`0:16` / `16:32` → `Slice` constante).
  - *`RMSNormalization` `scale` (`dl_module_rms_normalization.hpp:71`):* `esp-dl 3.3.18` lê `scale` como `float*` (`rmsnorm_*_f32w`), mas `esp-ppq 1.3.18` quantiza para `INT8` por padrão; manter `input_quantization_config[1].state = QuantizationStates.FP32` em `RMSNormalization`.
  - *`MODEL_LOCATION_IN_FLASH_PARTITION`:* partições em `partitions.csv` precisam usar `Type=data, SubType=spiffs`.
- **Download do Hugging Face (`httpx2` + `brotli`):** passar `headers={"Accept-Encoding": "gzip, deflate"}` se der `TypeError: process() takes no keyword arguments`. Dataset público (sem `HF_TOKEN`).

---

## 7. Boas Práticas de Código e Git
- **GPU:** em `local/`, nunca fixar `CUDA_VISIBLE_DEVICES`; em `dgx/` (6× H100 compartilhadas), definir `os.environ["CUDA_VISIBLE_DEVICES"] = "<gpu_livre>"` antes de `import tensorflow`. Sempre habilitar `set_memory_growth(gpu, True)`.
- Ler Parquets em streaming (`pyarrow.parquet.ParquetFile.iter_batches`).
- Nunca commitar tokens (`HF_TOKEN`), checkpoints (`**/checkpoints/`), Parquets (`*.parquet`), `.tflite`, `.zip` ou binários pesados.
- Sempre validar JSON de `.ipynb` e sintaxe Python (AST) após qualquer edição.
