# Passo a Passo — Treinamento no Google Colab (`colab_06`)

Guia rápido para clonar o repositório, baixar o dataset e rodar o treinamento do Transformer EN-PTBR (`d=128, L=2, H=4, FFN=256`, 3-way Weight Tying, `1,72M` params) direto no **Google Colab** (navegador ou extensão do VS Code) usando [`train.py`](colab_06_translate_tinystories_2M_expanded_model/train.py) — sem depender de notebook gigante e com **retomada automática via Google Drive**.

---

## 1. Escolher o Runtime de GPU
- **No navegador (Google Colab):** `Ambiente de execução → Alterar tipo de ambiente de execução → GPU` (`T4`, `L4` ou `A100`).
- **No VS Code (extensão oficial Google Colab):** abra um notebook → `Select Kernel → Colab → New Colab Server` → escolha a GPU.

---

## 2. Célula 1 — Montar Google Drive, Clonar Repo e Baixar Dataset

Rode esta célula sempre que abrir uma nova sessão do Colab (os arquivos ficam no SSD rápido `/content/`, enquanto os checkpoints vão para o Google Drive):

```python
from pathlib import Path
from google.colab import drive

# 1. Monta o Google Drive (salva checkpoints se o Colab desconectar)
drive.mount("/content/drive")

# 2. Clona ou atualiza o repositório no SSD local da VM (/content)
repo_dir = Path("/content/nano_gpt_tiny_stories_ptbr")
if not repo_dir.exists():
    !git clone https://github.com/vini-muchulski/nano_gpt_tiny_stories_ptbr.git {repo_dir}
else:
    !git -C {repo_dir} fetch origin && git -C {repo_dir} reset --hard origin/main

# 3. Instala dependências leves (TensorFlow + CUDA já vêm instalados no Colab)
!pip install -q "tokenizers<1.0.0" tqdm matplotlib pyarrow huggingface_hub hf_xet brotli

# 4. Baixa os 9 shards Parquet do dataset (~2 GB, leva ~20-30s na rede do Colab)
!python {repo_dir}/dataset/script_download_dataset_tiny_stories_ptbr.py --parquet-only
```

---

## 3. Célula 2 — Iniciar (ou Retomar) o Treinamento

Use **`python -u`** (stdout sem buffer) para ver o progresso, `step/s`, tempo decorrido e **ETA** em tempo real:

```bash
!python -u /content/nano_gpt_tiny_stories_ptbr/tensorflow_exp/colab/colab_06_translate_tinystories_2M_expanded_model/train.py \
  --output-dir /content/drive/MyDrive/nano_gpt_runs/colab_06
```

### Se o Colab desconectar no meio
Basta abrir uma nova sessão, rodar a **Célula 1** e rodar a **mesma Célula 2**: o script detecta automaticamente o último checkpoint em `--output-dir` e **retoma exatamente do `completed_steps` seguinte**, preservando também o `history.json` e o gráfico contínuo.

---

## 4. O que o script ajusta automaticamente para cada GPU do Colab

O [`utils.py`](colab_06_translate_tinystories_2M_expanded_model/utils.py) detecta GPU, *Compute Capability* e RAM de CPU automaticamente:

| Runtime Colab | Precisão (auto) | `BATCH_SIZE` | `EVAL_BATCH_SIZE` | Amostras de Treino (auto) |
| :--- | :--- | :---: | :---: | :--- |
| **A100 / H100 (40–80 GB)** | `mixed_bfloat16` + XLA | `128` | `256` | Todos (`2,1M` pares) |
| **L4 (24 GB)** | `mixed_bfloat16` + XLA | `64` | `128` | Todos (`2,1M`) se RAM ≥ 20 GB |
| **T4 (16 GB, gratuito)** | `float32` + XLA* | `32` | `64` | `300.000` pares se RAM < 20 GB† |

*\*A T4 (Turing, CC 7.5) não tem BF16 nativo e o `model.py` usa máscara `-1e9` (que causa `NaN` em `float16`), por isso o modo automático usa `float32` com segurança.*
*†No Colab gratuito (~12,7 GB RAM), limitar a `300k` evita crash de RAM na carga inicial; em Colab High-RAM (≥ 20 GB) usa automaticamente os `2,1M` pares completos.*

---

## 5. Flags úteis (opcionais)

Você pode sobrescrever qualquer configuração pela linha de comando:

```bash
# Exemplo: teste rápido de 10.000 steps validando a cada 2.000
!python -u /content/nano_gpt_tiny_stories_ptbr/tensorflow_exp/colab/colab_06_translate_tinystories_2M_expanded_model/train.py \
  --output-dir /content/drive/MyDrive/nano_gpt_runs/colab_06_smoke \
  --max-steps 10000 \
  --eval-every 2000 \
  --log-every 200
```

Principais argumentos:
- `--output-dir`: pasta onde ficam checkpoints, gráficos, `results.json` e traduções (recomendado: Google Drive).
- `--max-steps`: total de steps (padrão: `200000`).
- `--eval-every`: frequência de validação e checkpoint (padrão: `5000`).
- `--log-every`: frequência da linha de progresso/ETA no terminal (padrão: `250`).
- `--batch-size` / `--eval-batch-size`: sobrescreve o batch automático.
- `--train-max-samples`: limite de amostras (`0` força todos os `2,1M` pares).
- `--precision`: `auto`, `mixed_bfloat16` ou `float32`.
- `--no-xla`: desativa `jit_compile=True` se necessário.
- `--skip-test`: pula a avaliação final nos `21.990` pares de teste.

---

## 6. Arquivos salvos no Google Drive & Visualização do Gráfico

Dentro de `/content/drive/MyDrive/nano_gpt_runs/colab_06/`:
- `checkpoints/ckpt-*`: último checkpoint completo para retomada (`max_to_keep=1`, ~20 MB).
- `checkpoints/best_model.weights.h5`: pesos limpos do melhor step (~6,9 MB, pronto para exportação TFLite).
- `history.json` e `training_curves.png`: histórico e gráfico atualizados a cada validação.
- `results.json`: métricas finais no conjunto de teste oficial (`21.990` pares).
- `sample_translations.txt`: 10 exemplos de tradução EN → PT-BR.

Para exibir o gráfico atualizado direto em uma célula do Colab:

```python
from IPython.display import Image, display
display(Image("/content/drive/MyDrive/nano_gpt_runs/colab_06/training_curves.png"))
```
