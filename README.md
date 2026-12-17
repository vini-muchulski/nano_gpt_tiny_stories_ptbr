# nanoGPT — TinyStories PT-BR

Repositório organizado para experimentos de NLP (tradução EN ↔ PT-BR e modelagem de linguagem autoregressiva) usando o dataset [`DominuZ/TinyStories-pt-BR`](https://huggingface.co/datasets/DominuZ/TinyStories-pt-BR), com separação clara entre experimentos em **TensorFlow** (`tensorflow_exp/`) e **PyTorch** (`pytorch_exp/`).

## Dataset

- **Fonte:** `DominuZ/TinyStories-pt-BR` (~2,11M histórias em `train`, ~22k em `validation`)
- **Colunas:** `text` (PT-BR) e `text_en` (EN)
- **Download:** [dataset/download_dataset_tiny_stories_ptbr.ipynb](dataset/download_dataset_tiny_stories_ptbr.ipynb) salva os Parquets em `dataset/raw/TinyStories-pt-BR/`.

## Estrutura do Repositório

```text
nano_gpt_tiny_stories_ptbr/
├── dataset/                                    # Compartilhado entre TensorFlow e PyTorch
│   ├── download_dataset_tiny_stories_ptbr.ipynb # Download do Hugging Face
│   ├── raw/TinyStories-pt-BR/                  # Parquets originais (ignorado no Git)
│   └── processed/                              # Dados pré-processados (ignorado no Git)
├── tensorflow_exp/                             # Experimentos em TensorFlow/Keras
│   └── 01_translate_tinystories_200k/          # Experimento 01 (200k treino, 5k val, ~22k teste)
│       ├── model.py
│       ├── tokenizers/
│       │   ├── tokenizer_training_notebook.ipynb
│       │   └── artifacts/                      # Tokenizers treinados (.json)
│       ├── transformer_training_notebook.ipynb
│       ├── results.json                        # Gerado ao final da avaliação
│       └── checkpoints/                        # Ignorado no Git
├── pytorch_exp/                                # Reservado para futuros experimentos em PyTorch
└── archive/                                    # Códigos e estudos anteriores preservados
    ├── cursos/
    └── translate_tinystories_200k/
```

## Registro de Experimentos

| Experimento | Framework | Tarefa / Arquitetura | Vocab | Params | Épocas | Treino / Val / Teste | Val Loss | Test Loss | Test PPL | Test Acc |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| `01_translate_tinystories_200k` | TF 2.18 | EN→PT Transformer (`d=64, L=2, H=4, FFN=128`) | 4096 | 957.952 | 5 | 199.200 / 4.950 / 21.990 | 0.9582 | 0.9877 | 2.6851 | 77.97% |

### Observações do Experimento 01 (Baseline)
- **Generalização:** diferença mínima entre validação (`0.9582` / `78.47%`) e teste completo intocado (`0.9877` / `77.97%`), sem sinais de overfitting (`800` sobreposições removidas do treino e `50` da validação).
- **Convergência:** a `validation_loss` caiu em todas as 5 épocas (`1.4049 → 1.1097 → 1.0302 → 0.9867 → 0.9582`, ~8 min/época na RTX 3090 com `batch_size=8` em FP32); há margem para continuar treinando a partir do `ckpt-5`.
- **Pontos de melhoria para próximos experimentos:** usar `ByteLevel` ou `Metaspace` no tokenizador BPE (para eliminar espaços extras em subpalavras na decodificação), ativar `mixed_float16` + `batch_size` maior na RTX 3090 e incluir métricas de tradução (BLEU/chrF).
