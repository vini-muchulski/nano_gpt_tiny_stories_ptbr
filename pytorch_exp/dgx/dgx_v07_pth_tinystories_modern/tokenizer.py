from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable, Sequence

from tokenizers import Tokenizer


PAD_TOKEN = "[PAD]"
UNK_TOKEN = "[UNK]"
START_TOKEN = "[START]"
END_TOKEN = "[END]"
SPECIAL_TOKENS = (PAD_TOKEN, UNK_TOKEN, START_TOKEN, END_TOKEN)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


class SubwordTokenizer:
    def __init__(self, tokenizer: Tokenizer):
        self._tokenizer = tokenizer
        self._validate_special_tokens()

    @classmethod
    def train(
        cls,
        corpus: Iterable[str],
        vocab_size: int = 8192,
        min_frequency: int = 2,
        mode: str = "bytelevel",
    ) -> "SubwordTokenizer":
        if vocab_size <= len(SPECIAL_TOKENS):
            raise ValueError("vocab_size deve comportar os tokens especiais")

        from tokenizers import decoders
        from tokenizers.models import BPE
        from tokenizers.pre_tokenizers import ByteLevel, Whitespace
        from tokenizers.trainers import BpeTrainer

        tokenizer = Tokenizer(BPE(unk_token=UNK_TOKEN))
        if mode == "bytelevel":
            tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
            tokenizer.decoder = decoders.ByteLevel()
            trainer = BpeTrainer(
                vocab_size=vocab_size,
                min_frequency=min_frequency,
                special_tokens=list(SPECIAL_TOKENS),
                initial_alphabet=ByteLevel.alphabet(),
            )
        elif mode == "whitespace":
            tokenizer.pre_tokenizer = Whitespace()
            trainer = BpeTrainer(
                vocab_size=vocab_size,
                min_frequency=min_frequency,
                special_tokens=list(SPECIAL_TOKENS),
            )
        else:
            raise ValueError(f"mode inválido: {mode} (use 'bytelevel' ou 'whitespace')")

        tokenizer.train_from_iterator(corpus, trainer=trainer)
        return cls(tokenizer)

    @classmethod
    def load(cls, path: str | Path) -> "SubwordTokenizer":
        resolved = Path(path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Tokenizador não encontrado: {resolved}")
        return cls(Tokenizer.from_file(str(resolved)))

    @property
    def vocab_size(self) -> int:
        return self._tokenizer.get_vocab_size()

    @property
    def pad_id(self) -> int:
        return self._token_id(PAD_TOKEN)

    @property
    def unknown_id(self) -> int:
        return self._token_id(UNK_TOKEN)

    @property
    def start_id(self) -> int:
        return self._token_id(START_TOKEN)

    @property
    def end_id(self) -> int:
        return self._token_id(END_TOKEN)

    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        max_length: int | None = None,
    ) -> list[int]:
        token_ids = self._tokenizer.encode(text).ids
        if add_special_tokens:
            token_ids = [self.start_id, *token_ids, self.end_id]

        if max_length is None or len(token_ids) <= max_length:
            return token_ids
        if max_length <= 0:
            raise ValueError("max_length deve ser positivo")
        if add_special_tokens and max_length < 2:
            raise ValueError("max_length deve comportar os tokens de início e fim")

        token_ids = token_ids[:max_length]
        if add_special_tokens:
            token_ids[-1] = self.end_id
        return token_ids

    def encode_batch_ids(self, texts: Sequence[str]) -> list[list[int]]:
        return [enc.ids for enc in self._tokenizer.encode_batch(list(texts))]

    def decode(self, token_ids: Sequence[int]) -> str:
        return self._tokenizer.decode(
            [int(token_id) for token_id in token_ids],
            skip_special_tokens=True,
        )

    def summary(self) -> dict[str, int]:
        return {
            "vocab_size": self.vocab_size,
            "pad_id": self.pad_id,
            "unknown_id": self.unknown_id,
            "start_id": self.start_id,
            "end_id": self.end_id,
        }

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        self._tokenizer.save(str(destination))

    def _token_id(self, token: str) -> int:
        token_id = self._tokenizer.token_to_id(token)
        if token_id is None:
            raise ValueError(f"Token especial ausente: {token}")
        return token_id

    def _validate_special_tokens(self) -> None:
        token_ids = [self._token_id(token) for token in SPECIAL_TOKENS]
        if token_ids != list(range(len(SPECIAL_TOKENS))):
            raise ValueError("Tokens especiais devem possuir IDs de 0 a 3")
