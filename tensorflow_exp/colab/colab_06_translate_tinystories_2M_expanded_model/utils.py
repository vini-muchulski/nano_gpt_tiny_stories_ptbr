"""Utilitários de ambiente, progresso/ETA, gráficos e artefatos para treino no Colab/Local."""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

DATA_MARKER = Path("dataset/raw/TinyStories-pt-BR/data")
SHARED_TOKENIZER_REL = Path("tokenizers/bpe_bytelevel_8k_bilingual/tokenizer.json")
LOCAL_TOKENIZER_REL = Path("tokenizers/artifacts/bpe_bytelevel_8k_bilingual/tokenizer.json")


@dataclass
class HardwareProfile:
    gpu_name: str
    compute_capability: tuple[int, int] | None
    cpu_ram_gb: float | None
    in_colab: bool
    recommended_precision: str
    recommended_batch_size: int
    recommended_eval_batch_size: int
    recommended_train_max_samples: int | None
    recommended_jit_compile: bool
    notes: list[str]


def get_cpu_ram_gb() -> float | None:
    """Lê a RAM total do sistema em GiB a partir de /proc/meminfo (Linux/Colab)."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    try:
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                return round(kb / (1024 * 1024), 1)
    except (OSError, ValueError, IndexError):
        return None
    return None


def is_running_in_colab() -> bool:
    return "COLAB_GPU" in os.environ or "COLAB_RELEASE_TAG" in os.environ or Path("/content").is_dir()


def detect_hardware_profile(tf_module) -> HardwareProfile:
    """Detecta GPU, Compute Capability e RAM de CPU para sugerir defaults seguros no Colab/local."""
    gpus = tf_module.config.list_physical_devices("GPU")
    ram_gb = get_cpu_ram_gb()
    in_colab = is_running_in_colab()
    notes: list[str] = []

    if not gpus:
        notes.append("Nenhuma GPU detectada: usando CPU com float32 e XLA desativado.")
        return HardwareProfile(
            gpu_name="CPU",
            compute_capability=None,
            cpu_ram_gb=ram_gb,
            in_colab=in_colab,
            recommended_precision="float32",
            recommended_batch_size=16,
            recommended_eval_batch_size=32,
            recommended_train_max_samples=200_000 if (ram_gb is not None and ram_gb < 20.0) else None,
            recommended_jit_compile=False,
            notes=notes,
        )

    for gpu in gpus:
        try:
            tf_module.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass

    details = {}
    try:
        details = tf_module.config.experimental.get_device_details(gpus[0]) or {}
    except Exception:
        details = {}

    gpu_name = str(details.get("device_name", gpus[0].name))
    cc_raw = details.get("compute_capability")
    cc = (int(cc_raw[0]), int(cc_raw[1])) if cc_raw and len(cc_raw) == 2 else None
    upper_name = gpu_name.upper()

    if any(tag in upper_name for tag in ("H100", "H200", "A100", "B100", "B200")):
        precision = "mixed_bfloat16"
        batch_size = 128
        eval_batch_size = 256
    elif cc is not None and cc >= (8, 0):
        # Ampere / Ada / Hopper / Blackwell (ex.: L4 24GB, RTX 3090 24GB, RTX 4090, 5060 Ti)
        precision = "mixed_bfloat16"
        batch_size = 64
        eval_batch_size = 128
        if any(tag in upper_name for tag in ("3060", "4060", "T4")):
            batch_size = 32
            eval_batch_size = 64
    else:
        # Turing / Volta (ex.: T4 16GB no Colab gratuito): sem BF16 nativo e model.py usa -1e9 (overflow em fp16)
        precision = "float32"
        batch_size = 32
        eval_batch_size = 64
        notes.append(
            f"GPU {gpu_name} (CC {cc}) sem BF16 nativo: usando float32 "
            "(model.py usa máscara -1e9 que causa NaN em float16)."
        )

    if ram_gb is not None and ram_gb < 20.0:
        train_max_samples: int | None = 300_000
        notes.append(
            f"RAM de CPU limitada ({ram_gb:.1f} GB): limitando treino padrão a 300.000 pares "
            "para evitar OOM de RAM (use --train-max-samples 0 para forçar os 2,1M completos)."
        )
    else:
        train_max_samples = None

    return HardwareProfile(
        gpu_name=gpu_name,
        compute_capability=cc,
        cpu_ram_gb=ram_gb,
        in_colab=in_colab,
        recommended_precision=precision,
        recommended_batch_size=batch_size,
        recommended_eval_batch_size=eval_batch_size,
        recommended_train_max_samples=train_max_samples,
        recommended_jit_compile=True,
        notes=notes,
    )


def resolve_paths(
    script_dir: Path,
    output_dir: Path | None = None,
    dataset_dir: Path | None = None,
    tokenizer_path: Path | None = None,
) -> dict[str, Path]:
    """Resolve caminhos do dataset, tokenizador e diretório de saída/checkpoints."""
    script_dir = script_dir.resolve()
    search_roots = (script_dir, *script_dir.parents, Path.cwd().resolve(), *Path.cwd().resolve().parents)

    if dataset_dir is None:
        repo_root = next((p for p in search_roots if (p / DATA_MARKER).is_dir()), None)
        if repo_root is None:
            raise FileNotFoundError(
                f"Dataset '{DATA_MARKER}' não encontrado a partir de {script_dir}.\n"
                "Baixe primeiro com:\n"
                "  python dataset/script_download_dataset_tiny_stories_ptbr.py --parquet-only"
            )
        resolved_dataset_dir = repo_root / DATA_MARKER
    else:
        resolved_dataset_dir = dataset_dir.expanduser().resolve()
        if (resolved_dataset_dir / "data").is_dir():
            resolved_dataset_dir = resolved_dataset_dir / "data"
        repo_root = next((p for p in search_roots if (p / SHARED_TOKENIZER_REL).is_file()), script_dir)

    if tokenizer_path is None:
        local_tok = script_dir / LOCAL_TOKENIZER_REL
        shared_tok = repo_root / SHARED_TOKENIZER_REL
        if local_tok.is_file():
            resolved_tok = local_tok
        elif shared_tok.is_file():
            resolved_tok = shared_tok
        else:
            raise FileNotFoundError(
                f"Tokenizador não encontrado em {local_tok} nem em {shared_tok}."
            )
    else:
        resolved_tok = tokenizer_path.expanduser().resolve()
        if not resolved_tok.is_file():
            raise FileNotFoundError(f"Tokenizador não encontrado em {resolved_tok}")

    resolved_out = (
        output_dir.expanduser().resolve()
        if output_dir is not None
        else script_dir / "runs" / "colab_06_d128_bpe8k_tied"
    )
    ckpt_dir = resolved_out / "checkpoints"
    resolved_out.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    return {
        "script_dir": script_dir,
        "repo_root": repo_root,
        "dataset_dir": resolved_dataset_dir,
        "tokenizer_path": resolved_tok,
        "output_dir": resolved_out,
        "checkpoint_dir": ckpt_dir,
        "best_weights_path": ckpt_dir / "best_model.weights.h5",
        "history_path": resolved_out / "history.json",
        "plot_path": resolved_out / "training_curves.png",
        "results_path": resolved_out / "results.json",
        "samples_path": resolved_out / "sample_translations.txt",
    }


def set_global_seeds(seed: int, tf_module) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf_module.random.set_seed(seed)


def format_duration(seconds: float) -> str:
    """Formata segundos em string compacta e legível (ex.: 2h 14m, 18m 05s, 42s)."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m"
    if minutes > 0:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


class ProgressTracker:
    """Monitora velocidade (step/s), tempo decorrido e ETA limpos para stdout do Colab."""

    def __init__(self, start_step: int, max_steps: int) -> None:
        self.start_step = start_step
        self.max_steps = max_steps
        self.session_start = time.perf_counter()
        self.last_log_time = self.session_start
        self.last_log_step = start_step
        self.ema_steps_per_sec: float | None = None
        self._first_window = True

    def format_step_line(self, step: int, train_loss: float, train_acc: float) -> str:
        now = time.perf_counter()
        delta_steps = max(1, step - self.last_log_step)
        delta_time = max(1e-6, now - self.last_log_time)
        inst_speed = delta_steps / delta_time

        # O 1o bloco inclui compilação XLA; usa velocidade real a partir do 2o bloco para ETA preciso
        if self._first_window:
            self._first_window = False
            speed_for_eta = inst_speed
        elif self.ema_steps_per_sec is None:
            self.ema_steps_per_sec = inst_speed
            speed_for_eta = inst_speed
        else:
            self.ema_steps_per_sec = 0.7 * self.ema_steps_per_sec + 0.3 * inst_speed
            speed_for_eta = self.ema_steps_per_sec

        self.last_log_time = now
        self.last_log_step = step

        elapsed = now - self.session_start
        remaining_steps = max(0, self.max_steps - step)
        eta_sec = remaining_steps / max(speed_for_eta, 1e-6)
        pct = 100.0 * step / max(1, self.max_steps)

        return (
            f"[{step:>7,}/{self.max_steps:,} | {pct:5.1f}%] "
            f"loss={train_loss:.4f} acc={train_acc:.4f} | "
            f"{inst_speed:5.1f} step/s | "
            f"decorrido={format_duration(elapsed)} | "
            f"ETA={format_duration(eta_sec)}"
        )


def load_history(history_path: Path, max_valid_step: int) -> dict[str, list[Any]]:
    empty: dict[str, list[Any]] = {
        "step": [],
        "lr": [],
        "train_loss": [],
        "train_accuracy": [],
        "validation_loss": [],
        "validation_accuracy": [],
    }
    if not history_path.is_file():
        return empty
    try:
        data = json.loads(history_path.read_text(encoding="utf-8"))
        steps = data.get("step", [])
        keep_n = sum(1 for s in steps if int(s) <= max_valid_step)
        return {k: list(data.get(k, []))[:keep_n] for k in empty}
    except Exception:
        return empty


def save_history_and_plot(
    history: dict[str, list[Any]],
    history_path: Path,
    plot_path: Path,
    best_step: int,
) -> None:
    """Persiste history.json e salva o gráfico Loss/Accuracy vs. Steps (backend Agg)."""
    history_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    if not history.get("step"):
        return

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps_k = [s / 1000.0 for s in history["step"]]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(steps_k, history["train_loss"], label="treino (janela)")
    axes[0].plot(steps_k, history["validation_loss"], label="validação")
    if best_step:
        axes[0].axvline(best_step / 1000.0, color="gray", linestyle="--", alpha=0.6, label=f"melhor ({best_step:,})")
    axes[0].set_title("Loss mascarada vs. Steps")
    axes[0].set_xlabel("Steps (milhares)")
    axes[0].legend()

    axes[1].plot(steps_k, history["train_accuracy"], label="treino (janela)")
    axes[1].plot(steps_k, history["validation_accuracy"], label="validação")
    if best_step:
        axes[1].axvline(best_step / 1000.0, color="gray", linestyle="--", alpha=0.6, label=f"melhor ({best_step:,})")
    axes[1].set_title("Accuracy mascarada vs. Steps")
    axes[1].set_xlabel("Steps (milhares)")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(plot_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def hardware_profile_to_dict(profile: HardwareProfile) -> dict[str, Any]:
    data = asdict(profile)
    if data["compute_capability"] is not None:
        data["compute_capability"] = list(data["compute_capability"])
    return data
