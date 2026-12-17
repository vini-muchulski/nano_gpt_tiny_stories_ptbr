# AGENTS.md — Guia e Convenções do Repositório

Repositório de experimentos de NLP sobre o dataset [`DominuZ/TinyStories-pt-BR`](https://huggingface.co/datasets/DominuZ/TinyStories-pt-BR) (colunas `text_en` e `text`, em Parquet), organizado para manter experimentos em **TensorFlow** e **PyTorch** completamente isolados e reprodutíveis.

## Estrutura e Responsabilidades
- `dataset/raw/TinyStories-pt-BR/data/`: Parquets originais baixados do Hugging Face (`train-*.parquet` ~2,11M linhas; `validation-*.parquet` ~21.990 linhas), compartilhados entre `tensorflow_exp/` e `pytorch_exp/`. **Nunca versionar no Git.**
- `dataset/processed/`: dados pré-processados/tokenizados compartilhados. **Nunca versionar no Git.**
- `tensorflow_exp/`: experimentos em TensorFlow/Keras, autocontidos em pastas numeradas (ex.: `tensorflow_exp/01_translate_tinystories_200k/` contendo `model.py`, `tokenizers/`, notebook de treino e `results.json`).
- `pytorch_exp/`: reservado para experimentos em PyTorch (nanoGPT e arquiteturas modernas). Não criar arquivos de exemplo ali sem solicitação explícita.
- `archive/`: códigos e notebooks antigos preservados apenas como referência histórica; não misturar nem importar em experimentos ativos.

## Ambiente de Execução
- Os experimentos rodam em **containers Docker separados** (um para TensorFlow+CUDA e outro para PyTorch+CUDA) sobre GPU NVIDIA RTX 3090 (24 GB, compute capability 8.6).
- O Python do host não possui necessariamente `tensorflow`, `torch`, `pyarrow` ou `tokenizers` instalados — não assumir disponibilidade de libs de ML fora do container.
- Manter cada experimento autocontido nas dependências do seu framework (não misturar imports de TensorFlow em `pytorch_exp/` nem de PyTorch em `tensorflow_exp/`).

## Protocolo Científico dos Experimentos
- **Splits sem vazamento (Opção B):**
  - `train`: fatia inicial de `train-*.parquet` (ex.: `200_000` amostras).
  - `validation`: fatia disjunta de `train-*.parquet` via `skip_samples` (ex.: `5_000` amostras), usada apenas para monitoramento por época e seleção de checkpoint.
  - `test`: split oficial `validation-*.parquet` completo (`~21.990` amostras), mantido **intocado** até a avaliação final do melhor checkpoint.
- **Deduplicação obrigatória:** remover qualquer sobreposição textual entre `train`, `validation` e `test` e validar com `assert` antes de treinar.
- **Tokenizadores:** treinar **exclusivamente** no conjunto de treino (nunca incluir validação ou teste).
- **Registro de resultados:** ao final da avaliação no teste completo, salvar `results.json` na pasta do experimento (configuração, contagem de parâmetros, tamanhos dos splits, métricas finais) e atualizar a tabela de **Registro de Experimentos** em `README.md`.

## Armadilhas Conhecidas (Lições Aprendidas)
- **`tokenizers >= 1.0.0`:** a reescrita v1 da biblioteca `tokenizers` do Hugging Face removeu temporariamente `tokenizers.trainers` (`BpeTrainer`). Fixar `"tokenizers<1.0.0"` em notebooks que treinam tokenizadores e manter imports de `tokenizers.trainers` dentro do método de treino (lazy import) para não quebrar o carregamento em v1+.
- **Shadowing de pasta local `tokenizers/`:** ao adicionar o diretório do experimento ao `sys.path`, usar `sys.path.append(...)` em vez de `sys.path.insert(0, ...)` para evitar que uma subpasta local `tokenizers/` sombreie o pacote `tokenizers` instalado em `site-packages`.
- **Download do Hugging Face (`httpx2` + `brotli`):** em containers com `brotli` antigo, `snapshot_download` pode falhar com `TypeError: process() takes no keyword arguments`; passar `headers={"Accept-Encoding": "gzip, deflate"}` ou atualizar `brotli`.
- **Decodificação BPE:** evitar `Whitespace()` sem decoder BPE em novos experimentos (gera espaços extras em subpalavras na decodificação); preferir `ByteLevel` ou `Metaspace` (pre-tokenizer + decoder).
- **Performance na RTX 3090:** em novos experimentos, habilitar precisão mista (`mixed_float16` no TF / `bfloat16` no PyTorch) e ajustar `batch_size` para aproveitar os Tensor Cores.

## Boas Práticas de Código e Git
- Resolver `REPO_ROOT` dinamicamente procurando `dataset/raw/TinyStories-pt-BR/data` nos diretórios pais; nunca usar caminhos absolutos hardcoded (como `/home/jovyan/...`).
- Nunca fixar `CUDA_VISIBLE_DEVICES` no código dos notebooks; habilitar `set_memory_growth(gpu, True)` no TensorFlow.
- Ler arquivos Parquet em streaming (`pyarrow.parquet.ParquetFile.iter_batches`) em vez de carregar todos os shards na RAM.
- Nunca commitar tokens/segredos (`HF_TOKEN`), checkpoints (`**/checkpoints/`), Parquets (`*.parquet`) ou artefatos binários pesados.
- Sempre validar JSON de `.ipynb` e sintaxe Python (AST) após modificar notebooks ou módulos `.py`.
