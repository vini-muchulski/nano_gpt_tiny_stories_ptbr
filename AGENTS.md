# AGENTS.md — Guia, Estado Atual e Convenções do Repositório

Repositório de experimentos de NLP sobre o dataset [`DominuZ/TinyStories-pt-BR`](https://huggingface.co/datasets/DominuZ/TinyStories-pt-BR) (colunas `text_en` e `text`, em Parquet), versionado em `https://github.com/vini-muchulski/nano_gpt_tiny_stories_ptbr.git` (branch `main`).

---

## 1. Estrutura e Responsabilidades
- `dataset/raw/TinyStories-pt-BR/data/`: 9 shards Parquet originais (`train-00000..00007` ~2,11M linhas; `validation-00000` 21.990 linhas), compartilhados entre `tensorflow_exp/`, `pytorch_exp/` e `export/`. **Nunca versionar no Git.**
  - Volume medido (BPE 4k): `2.106.738` pares válidos de treino ≈ **~466M tokens EN + ~466M tokens PT (~932M total)** (`~221` tokens/história por idioma).
- `dataset/processed/`: dados pré-processados/tokenizados compartilhados. **Nunca versionar no Git.**
- `tokenizers/`: pasta raiz para tokenizadores canônicos compartilhados (ex.: `tokenizers/bpe_bytelevel_8k_bilingual/tokenizer.json`, ~400 KB, versionável no Git para reuso em TF, PyTorch e ESP32-S3).
- `tensorflow_exp/local/`: experimentos TensorFlow/Keras executados localmente (**RTX 3090 24 GB**).
- `tensorflow_exp/dgx/`: experimentos TensorFlow/Keras executados em servidor remoto **DGX (6× H100 80GB HBM3)**.
  - **Atenção:** o agente **não tem acesso direto** ao servidor DGX. Fluxo: editar localmente → usuário dá push no GitHub Desktop e `git fetch origin && git reset --hard origin/main` (ou `git pull`) no DGX → após treino, usuário baixa `.zip` do DGX e atualiza `tensorflow_exp/dgx/`.
- `export/`: pipelines **100% autocontidas** de exportação e quantização para embarque (ESP32-S3). Não deve buscar código/pesos/tokenizers fora da própria pasta de exportação (apenas o dataset compartilhado em `dataset/raw/`). Separar sempre em `export_tflite.ipynb` (conversão + manifesto) e `evaluate_tflite.ipynb` (auditoria, benchmarks e traduções).
- `pytorch_exp/`: reservado para futuros experimentos em PyTorch (nanoGPT / modelos modernos). **Não criar arquivos ali sem solicitação explícita.**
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
6. **`tensorflow_exp/dgx/dgx_04_translate_tinystories_2M_new_tokenizer/` — PRONTO PARA RODAR NO DGX**
   - `model.py`, `tokenizers/tokenizer_training_notebook.ipynb` e `transformer_training_notebook.ipynb` já atualizados e validados (JSON + AST OK).
   - Novo tokenizador compartilhado **`ByteLevel` BPE 8.192 bilíngue** (`mode="bytelevel"`, `initial_alphabet=ByteLevel.alphabet()`, `decoder=ByteLevel()`, zero `[UNK]`, round-trip lossless) salvo localmente e em `REPO_ROOT/tokenizers/bpe_bytelevel_8k_bilingual/tokenizer.json`.
   - Mesmo modelo base (`d=64, L=2, H=4, FFN=128`, ~1,75M params sem weight tying), `B=128`, `WARMUP_STEPS=2000`, `12` épocas, `BF16 + XLA`, `best_model.weights.h5`.
   - **Próxima ação imediata:** rodar no DGX `tokenizers/tokenizer_training_notebook.ipynb` → `transformer_training_notebook.ipynb` → baixar `.zip` e registrar resultados no `README.md`.
7. **Próximos passos pós-`dgx_04`:**
   - **Firmware ESP32-S3:** ESP-IDF + `esp-tflite-micro` + LittleFS + tokenizador BPE em C carregando `len64_w8a8_safe_{encoder,decoder}.tflite` (e depois testar o modelo do `dgx_04` com `ByteLevel` 8k / Weight Tying).
   - **`dgx_05` (Escala de modelo):** aproveitar os ~466M tokens/idioma escalando para `d_model=256`, `L=4..6`, `H=8`, `FFN=1024` (~15M–30M params) + `AdamW` / Cosine Decay + `sacrebleu` (BLEU/chrF).
   - **`pytorch_exp/`:** iniciar experimentos de nanoGPT/PyTorch quando o usuário solicitar.

---

## 4. Diretrizes de Otimização de Batch Size, Steps e GPU
- **O que ajusta os pesos são os *steps*, não as épocas:** $\text{steps/época} = \lceil N / B \rceil$. Aumentar $B$ reduz proporcionalmente os steps/época — sem compensar com mais épocas e/ou LR maior, a convergência piora (como visto no `dgx_01`: `B=128`, `31k` steps vs `local/01`: `B=8`, `124k` steps).
- **Como buscar o batch ideal (maximizar GPU + ter muitos steps):**
  1. Primeiro extrair a velocidade real do hardware **sem** inflar o batch à toa: ativar **`mixed_bfloat16`** (Hopper/Ampere) + **XLA (`jit_compile=True`)** + `drop_remainder=True`.
  2. Escolher o **menor `BATCH_SIZE` que já sature bem a GPU** sem ultrapassar o ***critical batch size*** (acima dele há retorno decrescente e *large-batch generalization gap*).
     - Referência validada neste repo (H100 + BF16 + XLA): **`B=64`** para `200k` amostras (~3.112 steps/época, 40 épocas = ~124k steps em ~31 min); **`B=128`** para `2,1M` amostras (~16.458 steps/época, 12 épocas = ~197k steps).
  3. Ao escalar $B$ por $k\times$, ajustar o **LR** (regra prática no Adam: $\text{LR} \propto \sqrt{k}$) e recalibrar **`WARMUP_STEPS`** (no Noam schedule, `WARMUP_STEPS` muito alto reduz o pico de LR — por isso `WARMUP_STEPS=2000` rendeu melhor que `4000`).
  4. **Capacidade × Dados (Chinchilla):** sempre equilibrar parâmetros e tokens (~20 tokens/parâmetro). Modelos de ~1M saturam em ~200k histórias (~44M tokens); para ~466M tokens (2,1M histórias), escalar para `15M–30M` parâmetros.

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
- **XLA (`jit_compile=True`) + `mixed_bfloat16` no TF 2.18 / H100:** `tf.cast(logits, tf.float32)` em `masked_loss`, `step + 1.0` no Noam schedule (evita `rsqrt(0)`), `optimizer.build(transformer.trainable_variables)` antes do XLA, `drop_remainder=True` só no treino.
- **Exportação TFLite / TFLite Micro (Keras 3 / TF 2.18 → ESP32-S3):**
  - *Restore `tf.train.Checkpoint` Keras 3:* pesos ficam em `optimizer/_trainable_variables/...`; sempre restaurar com `optimizer.build(...)` + `assert sanity_loss < 1.5` (ou carregar `best_model.weights.h5` direto).
  - *Pesos em `tf.constant`:* extrair via `layer.get_weights()` (elimina `READ_VARIABLE` vazios do Keras 3) e usar `Dense` 2D para fundir em `FULLY_CONNECTED`.
  - *Máscara INT8:* usar **`-20.0`** (nunca `-1e9`, que colapsa o W8A8 de `73.7%` → `31.5%`).
  - *`LayerNorm` & `W8A16`:* usar `diff = x - mean; diff * diff` (elimina `SQUARED_DIFFERENCE`); evitar `W8A16` neste Transformer (colapso de `INT16` simétrico em `LayerNorm`/`RSQRT`/`BatchMatMul`).
  - *`DecoderStep`:* `tf.gather(..., axis=0)` antes de `output_projection` reduz arena de `2.592 KB → 72 KB` (36×).
- **Download do Hugging Face (`httpx2` + `brotli`):** passar `headers={"Accept-Encoding": "gzip, deflate"}` se der `TypeError: process() takes no keyword arguments`. Dataset público (sem `HF_TOKEN`).

---

## 7. Boas Práticas de Código e Git
- **GPU:** em `local/`, nunca fixar `CUDA_VISIBLE_DEVICES`; em `dgx/` (6× H100 compartilhadas), definir `os.environ["CUDA_VISIBLE_DEVICES"] = "<gpu_livre>"` antes de `import tensorflow`. Sempre habilitar `set_memory_growth(gpu, True)`.
- Ler Parquets em streaming (`pyarrow.parquet.ParquetFile.iter_batches`).
- Nunca commitar tokens (`HF_TOKEN`), checkpoints (`**/checkpoints/`), Parquets (`*.parquet`), `.tflite`, `.zip` ou binários pesados.
- Sempre validar JSON de `.ipynb` e sintaxe Python (AST) após qualquer edição.
