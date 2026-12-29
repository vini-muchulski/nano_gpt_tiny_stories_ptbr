# DGX v06 (PyTorch) — Transformer TinyStories EN→PT-BR

Reimplementação modular em **PyTorch** com paridade 1:1 da arquitetura e protocolo do experimento TensorFlow [`dgx_06_translate_tinystories_2M_expanded_model`](../../../tensorflow_exp/dgx/dgx_06_translate_tinystories_2M_expanded_model/).

## Arquitetura e Hiperparâmetros (Paridade 1:1 com `dgx_06`)

- **Modelo:** Encoder–Decoder Transformer (`d_model=128`, `num_layers=2`, `num_heads=4`, `ffn_units=256`, `dropout=0.1`, Post-LN `LayerNorm(eps=1e-6)`, `ReLU`, Positional Encoding sinusoidal, **3-way Weight Tying**).
- **Parâmetros exatos:** `1.719.296` (inicialização alinhada ao Keras: `xavier_uniform_` em `Linear`, `uniform_(-0.05, 0.05)` em `Embedding`, zeros em bias).
- **Tokenizador:** compartilhado em [`tokenizers/bpe_bytelevel_8k_bilingual/tokenizer.json`](../../../tokenizers/bpe_bytelevel_8k_bilingual/tokenizer.json) (`ByteLevel` BPE `8.192`, `0 [UNK]`).
- **Otimização:** `Adam(betas=(0.9, 0.98), eps=1e-9)` + Noam LR schedule (`warmup_steps=2000`), `batch_size=128`, `eval_batch_size=256`, `max_steps=200_000`, `eval_every_steps=5_000`, `early_stopping_patience=6`, `bfloat16` autocast + `F.scaled_dot_product_attention` + `torch.compile`.
- **Splits (sem vazamento):** `4.950` validação (separada do split de treino), `2.106.738` treino e `21.990` teste oficial intocado, com remoção de sobreposições textuais (`assert`) e cache `np.memmap` (`int16`) em `dataset/processed/`.

## Estrutura dos Arquivos

| Arquivo | Responsabilidade |
|---|---|
| `config.py` | Dataclasses de configuração (`ModelConfig`, `DataConfig`, `TrainConfig`, `ExperimentConfig`), resolução de caminhos e parser CLI |
| `tokenizer.py` | Wrapper `SubwordTokenizer` reutilizando o `tokenizer.json` da raiz (sem shadowing de pacote) |
| `data.py` | Streaming Parquet, splits deduplicados sem vazamento, cache `memmap` `.npy`, `ParallelTokenDataset` e `DataLoader` |
| `model.py` | `Transformer` puro em PyTorch (`SDPA`, 3-way Weight Tying), `masked_loss_stats` e `translate_greedy` (encode único) |
| `engine.py` | Noam LR, `RunningTokenMetrics` em GPU, loop por steps com BF16/`torch.compile`, retomada (`latest.pt` / `best_model.pt`), `history.jsonl` e gráfico |
| `evaluate.py` | Avaliação final no teste completo, gravação de `results.json`, amostras traduzidas e CLI standalone |
| `train.py` | Entrypoint CLI para treino + avaliação sem depender de Jupyter |
| `tests/test_sanity.py` | Validação rápida em CPU (`1.719.296` params, weight tying, máscaras causal/padding, Noam LR, overfit 1 batch, tokenizador) |
| `training_notebook.ipynb` | Notebook enxuto para execução interativa no DGX importando os módulos `.py` |

## Execução

### 1. Sanity check pré-treino (CPU, `< 5s`)
```bash
python3 pytorch_exp/dgx/dgx_v06_pth_tinystories/tests/test_sanity.py
```

### 2. Treinamento via Jupyter (DGX)
Abra `training_notebook.ipynb`, ajuste `CUDA_VISIBLE_DEVICES` na célula 1 conforme `nvidia-smi` e execute as células em ordem.

### 3. Treinamento via CLI (DGX ou local)
```bash
python3 -u pytorch_exp/dgx/dgx_v07_pth_tinystories_modern/train.py --gpu 1
```
TensorBoard fica ativo por padrão em `checkpoints/<subdir>/tb_logs/` (para desativar, passe `--no-tensorboard` na CLI ou `use_tensorboard=False` em `TrainConfig`).

### 4. Reavaliação standalone do `best_model.pt`
```bash
python3 -u pytorch_exp/dgx/dgx_v06_pth_tinystories/evaluate.py --gpu 1
```

## Otimizações Futuras (Gargalos Identificados na H100)

### Preservando paridade matemática 1:1 com `dgx_06` TF
1. **SDPA / FlashAttention-2 (`model.py`):** no self-attention do Decoder, usar `is_causal=True` com `attn_mask=None` (gradientes idênticos porque `[PAD]` só ocorre após `[END]`, onde a loss é zerada) para ativar FlashAttention-2 nativo; no Encoder e Cross-Attention, usar máscara `float` (`0.0` / `-inf`) para ativar `EFFICIENT_ATTENTION` em vez do fallback `MATH`.
2. **DataLoader vetorizado + transferência `int16` (`data.py`):** substituir `__getitem__` por amostra individual por leitura em bloco (`BatchSampler` / `__getitems__`), transferir tensores `torch.int16` (`4×` menos tráfego PCIe) e converter com `.long()` na GPU.
3. **`Adam` fundido (`engine.py`):** passar `fused=True` em CUDA para fundir a atualização dos ~50 tensores de parâmetros em 1 único kernel CUDA (reduz overhead de lançamento de kernels em modelos pequenos).
4. **Compilar `forward + masked_loss_stats` juntos (`engine.py`):** evita materializar o tensor `logits.float()` (`128 × 511 × 8192` ≈ `2.14 GB` em FP32) fora do grafo do `torch.compile`, permitindo fusão pelo Inductor.

### Otimização estrutural (altera dinâmica de batch vs. `dgx_06` TF)
5. **Sequence packing / bucketing de comprimento:** a média do dataset é `~229` tokens/história, logo `~55%` dos tokens computados em `L=512` fixo são `[PAD]`. Empacotar sequências ou agrupar por buckets de comprimento elimina esse desperdício de FLOPs.
