# AGENTS.md — Guia, Estado Atual e Convenções do Repositório

Repositório de experimentos de NLP sobre o dataset [`DominuZ/TinyStories-pt-BR`](https://huggingface.co/datasets/DominuZ/TinyStories-pt-BR) (colunas `text_en` e `text`, em Parquet), versionado em `https://github.com/vini-muchulski/nano_gpt_tiny_stories_ptbr.git` (branch `main`).

---

## 1. Estrutura e Responsabilidades
- `dataset/raw/TinyStories-pt-BR/data/`: 9 shards Parquet originais (`train-00000..00007` ~2,11M linhas; `validation-00000` 21.990 linhas), compartilhados entre `tensorflow_exp/` e `pytorch_exp/`. **Nunca versionar no Git.**
- `dataset/processed/`: dados pré-processados/tokenizados compartilhados. **Nunca versionar no Git.**
- `tensorflow_exp/local/`: experimentos TensorFlow/Keras executados na máquina local do usuário (**RTX 3090 24 GB**).
- `tensorflow_exp/dgx/`: experimentos TensorFlow/Keras executados em servidor remoto **DGX (6× H100 80GB HBM3)**.
  - **Atenção:** o agente **não tem acesso direto** ao servidor DGX. O fluxo de trabalho é: editar/preparar o código localmente → usuário faz commit/push via GitHub Desktop e `git pull` no DGX → após o treino, o usuário baixa esporadicamente um `.zip` do DGX e atualiza os arquivos em `tensorflow_exp/dgx/`.
- `pytorch_exp/`: reservado para futuros experimentos em PyTorch (nanoGPT / modelos modernos). **Não criar arquivos ali sem solicitação explícita.**
- `export/`: pipelines **100% autocontidas** de exportação e quantização para embarque (ex.: `export/dgx_tensorflow_exp_mini_model/dgx_02_translate_tinystories_200k_batch_optimization/`). Não deve buscar código/pesos/tokenizers fora da própria pasta de exportação (apenas o dataset compartilhado em `dataset/raw/`). Separar sempre em `export_tflite.ipynb` (conversão + manifesto) e `evaluate_tflite.ipynb` (auditoria, benchmarks e traduções).
- `archive/`: tentativas e notebooks antigos preservados apenas como referência histórica; nunca importar em experimentos ativos.

---

## 2. Ambientes de Execução
- **Máquina Local:** containers Docker separados para TensorFlow+CUDA (`tf 2.18.1`) e PyTorch+CUDA em GPU **NVIDIA RTX 3090 (24 GB, CC 8.6)**. O Python do host não possui necessariamente `tensorflow`, `torch`, `pyarrow` ou `tokenizers`.
- **Servidor DGX remoto:** ambiente Conda `tf218_gpu` (`Python 3.11`, `tensorflow[and-cuda]==2.18.*`, `tokenizers==0.23.3`, `pyarrow`, `sacrebleu`, `ipywidgets`, kernel Jupyter `Python 3.11 (tf218_gpu)`) sobre **6× NVIDIA H100 80GB HBM3** compartilhadas com outros usuários.
- Manter `tensorflow_exp/` e `pytorch_exp/` 100% isolados em dependências.

---

## 3. Estado Atual e Handoff (onde paramos)
1. **`tensorflow_exp/local/01_translate_tinystories_200k/` — CONCLUÍDO**
   - Baseline EN→PT (`d=64, L=2, H=4, FFN=128`, `vocab=4096`, `957.952` params), RTX 3090, FP32, `BATCH_SIZE=8`, `5` épocas (`124.500` steps, `475s/época`).
   - Resultado (`results.json`): `best_val_loss=0.9582`, `test_loss=0.9877`, `test_perplexity=2.6851`, `test_accuracy=0.7797`.
   - *Nota:* foi movido de `tensorflow_exp/01_...` para `tensorflow_exp/local/01_...`; caso seja re-executado, atualizar `MODEL_DIRECTORY` nos notebooks para busca dinâmica por `model.py`.
2. **`tensorflow_exp/dgx/dgx_01_translate_tinystories_200k/` — CONCLUÍDO**
   - Mesma arquitetura na H100 80GB, FP32 (sem BF16 e sem XLA), `BATCH_SIZE=128`, `WARMUP_STEPS=1000`, `20` épocas (`31.140` steps, `93.6s/época`).
   - Resultado (`results.json`): `best_val_loss=0.9955` (ép. 19), `test_loss=1.0140`, `test_perplexity=2.7565`, `test_accuracy=0.7653`.
   - *Conclusão:* ficou 5,1× mais rápido por época que o local, mas com 4× menos steps (`31k` vs `124,5k`).
3. **`tensorflow_exp/dgx/dgx_02_translate_tinystories_200k_batch_optimization/` — CONCLUÍDO**
   - Mesma arquitetura (`957.952` params) na H100 80GB com `mixed_bfloat16`, `@tf.function(jit_compile=True)`, `drop_remainder=True`, `optimizer.build(...)`, `masked_loss` em FP32, `step + 1.0` no Noam schedule, `BATCH_SIZE=64`, `EVAL_BATCH_SIZE=256`, `WARMUP_STEPS=2000`, `EPOCHS=40`, `EARLY_STOPPING_PATIENCE=5`.
   - Resultado (`results.json`): `best_epoch=39` (`121.368` steps até o melhor checkpoint; `46.7s/época`, ~31 min nas 40 épocas), `best_val_loss=0.7676`, `test_loss=0.7957`, `test_perplexity=2.2159`, `test_accuracy=0.8145`.
   - *Conclusão:* superou amplamente `local/01` (`-19,4%` na `test_loss`, `+3,48 pp` na acurácia) e `dgx_01` (4× mais steps/s na H100), com zero overfitting (`val 0.7676` vs `test 0.7957`).
4. **`export/dgx_tensorflow_exp_mini_model/dgx_02_translate_tinystories_200k_batch_optimization/` — CONCLUÍDO (Pronto para ESP32-S3 via LittleFS)**
   - Separado em `export_tflite.ipynb` (exporta 8 variantes + `transformer_ckpt39_fp32.weights.h5` + `export_manifest.json`) e `evaluate_tflite.ipynb` (auditoria ESP32-S3, métricas no teste oficial, traduções e `evaluation_report.json`).
   - **Vencedor Full INT8 (`len64_w8a8_safe`):** `367 KB` (Encoder) + `797 KB` (Decoder) = **`1,13 MB` Flash**, maior ativação **`16 KB`** (arena est. `~72 KB`), **13 opcodes TFLM limpos**, `Test Loss 1.3167`, `Acc 73.65%`, `BLEU 51.06`, `chrF 68.99`.
   - **Alternativa W8A32 (`len64_dynamic_int8`):** **`1,09 MB` Flash**, arena est. `~192 KB`, `Test Loss 1.0125`, `Acc 80.63%`, `BLEU 64.78` (99,5% do FP32).
   - **Decisão de deploy:** subir os `.tflite` (+ tokenizadores) no **ESP32-S3 via partição LittleFS** (headers `.h` desabilitados por padrão em `evaluate_tflite.ipynb`).
5. **Próximos passos planejados:**
   - Firmware ESP32-S3 (ESP-IDF + `esp-tflite-micro` + LittleFS + tokenizador BPE leve em C) carregando `len64_w8a8_safe_{encoder,decoder}.tflite`.
   - `dgx_03`: corrigir decoder do tokenizador BPE (`ByteLevel` ou `Metaspace`), escalar modelo (`d_model=256`, `L=4..6`, `H=8`, `FFN=1024`, `vocab=8192+`) e incluir métrica `BLEU`/`chrF` (`sacrebleu`).
   - `pytorch_exp/`: iniciar experimentos de nanoGPT/PyTorch quando o usuário solicitar.

---

## 4. Protocolo Científico Obrigatório (Opção B)
- **Splits sem vazamento:**
  - `train`: fatia inicial de `train-*.parquet` (ex.: `200_000` amostras).
  - `validation`: fatia disjunta de `train-*.parquet` via `skip_samples` (ex.: `5_000` amostras), usada apenas para monitoramento e seleção de checkpoint.
  - `test`: split oficial `validation-*.parquet` completo (`21.990` amostras), mantido **intocado** até a avaliação final do melhor checkpoint.
- **Deduplicação:** remover sobreposições textuais entre `train`, `validation` e `test` e validar com `assert` antes de treinar.
- **Tokenizadores:** treinar **exclusivamente** no conjunto de treino.
- **Registro:** salvar `results.json` padronizado (arquitetura, parâmetros, hiperparâmetros de batch/steps/precisão, splits, métricas finais) e atualizar a tabela em `README.md`.

---

## 5. Armadilhas Conhecidas (Lições Aprendidas)
- **`tokenizers >= 1.0.0`:** a reescrita v1 do Hugging Face `tokenizers` omitiu `tokenizers.trainers` (`BpeTrainer`). Fixar `"tokenizers<1.0.0"` em notebooks que treinam tokenizadores e manter imports de `BPE`, `Whitespace` e `BpeTrainer` dentro de `SubwordTokenizer.train()` (lazy import).
- **Shadowing da pasta local `tokenizers/`:** sempre usar `sys.path.append(str(MODEL_DIRECTORY))` (nunca `sys.path.insert(0, ...)`) para que a subpasta local `tokenizers/` não sombreie a biblioteca externa `tokenizers`.
- **Resolução dinâmica de diretórios (nunca hardcodar subpastas):**
  - `REPO_ROOT`: procurar `dataset/raw/TinyStories-pt-BR/data` em `(Path.cwd().resolve(), *Path.cwd().resolve().parents)`.
  - `MODEL_DIRECTORY`: procurar `model.py` em `(Path.cwd().resolve(), *Path.cwd().resolve().parents)` — funciona em `local/`, `dgx/` e dentro de `tokenizers/`.
- **XLA (`jit_compile=True`) + `mixed_bfloat16` no TF 2.18 / H100:**
  - Usar `tf.cast(logits, tf.float32)` dentro de `masked_loss`.
  - Usar `step = tf.cast(step, tf.float32) + 1.0` no Noam schedule para evitar `rsqrt(0.0)` sob XLA.
  - Chamar `optimizer.build(transformer.trainable_variables)` antes do primeiro `train_step` compilado em XLA.
  - Usar `drop_remainder=True` apenas no `train_dataset` (evita recompilação XLA no último batch parcial, preservando 100% dos exemplos na validação/teste).
- **Download do Hugging Face (`httpx2` + `brotli`):** em containers com `brotli` antigo, `snapshot_download` falha com `TypeError: process() takes no keyword arguments`; passar `headers={"Accept-Encoding": "gzip, deflate"}` ou atualizar `brotli`. O dataset é público e pode ser baixado sem `HF_TOKEN`.
- **Decodificação BPE atual:** `Whitespace()` sem decoder BPE produz espaços artificiais entre subpalavras (`"desco brin do"`, `"estátua ."`). Usar `ByteLevel` ou `Metaspace` (pre-tokenizer + decoder) a partir dos próximos tokenizadores.
- **Exportação TFLite / TFLite Micro (Keras 3 / TF 2.18 → ESP32-S3):**
  - **Restauração de `tf.train.Checkpoint` no Keras 3:** o checkpoint do `dgx_02` gravou os pesos treináveis sob `optimizer/_trainable_variables/...`; sempre construir `Adam` + `optimizer.build(transformer.trainable_variables)` antes do `.restore()`, validar com `assert sanity_loss < 1.5` e salvar uma cópia limpa em `.weights.h5`.
  - **Pesos congelados em `tf.constant`:** referenciar camadas Keras 3 em `tf.Module` gera `READ_VARIABLE` vazios no `SavedModel`/TFLite; extrair pesos via `layer.get_weights()` como `tf.constant` e usar `Dense` 2D para fundir em `FULLY_CONNECTED`.
  - **Máscara de atenção em Full INT8:** **nunca** usar `-1e9` (colapsa a quantização para `acc=31.5%`, `BLEU=20`); usar `-20.0` (`acc=73.7%`, `BLEU=51.1`).
  - **`LayerNorm` e `W8A16`:** substituir `tf.math.squared_difference` por `diff = x - mean; diff * diff` (elimina `SQUARED_DIFFERENCE`). Evitar `W8A16` (`INT16X8`) neste Transformer — ativações INT16 simétricas (`zero_point=0`) colapsam numericamente no `LayerNorm`/`RSQRT`/`BatchMatMul`.
  - **Decoder Step (`gather(axis=0)` antes do `Dense(4096)`):** reduz a Tensor Arena estimada de `2.592 KB → 72 KB` (36× menos RAM) e elimina `MATRIX_BAND_PART`/ops dinâmicos.

---

## 6. Boas Práticas de Código e Git
- **GPU:** em notebooks de `local/`, nunca fixar `CUDA_VISIBLE_DEVICES`; em notebooks de `dgx/` (6× H100 compartilhadas), definir `os.environ["CUDA_VISIBLE_DEVICES"] = "<gpu_livre>"` antes de `import tensorflow`. Sempre habilitar `set_memory_growth(gpu, True)`.
- Ler Parquets em streaming (`pyarrow.parquet.ParquetFile.iter_batches`) para não estourar RAM.
- Nunca commitar tokens/segredos (`HF_TOKEN`), checkpoints (`**/checkpoints/`), Parquets (`*.parquet`), arquivos `.zip` ou binários pesados.
- Sempre validar JSON de `.ipynb` e sintaxe Python (AST) após qualquer edição em notebooks ou `.py`.
