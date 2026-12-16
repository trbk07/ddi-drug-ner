"""Classical Word Embedding + Character-CNN + BiLSTM + Linear-Chain CRF baseline.

Provides a non-Transformer neural sequence labeling baseline (Lample et al., 2016;
Chalapathy et al., 2016) built atop the repository's canonical BIO/BIOES encoder,
linear-chain CRF transition constraints, and strict character-span evaluator.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from typing import Any

from src.data.entity_representation import (
    decode_bio_to_spans,
    encode_sentence_bio,
    get_tag_labels,
)
from src.data.xml_parser import CanonicalSentence
from src.evaluation.strict_span_evaluator import EntitySpanRecord

_WORD_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def tokenize_with_char_spans(text: str) -> tuple[list[str], list[tuple[int, int]]]:
    """Tokenize raw sentence text into words and half-open ``[start, end)`` spans."""
    words: list[str] = []
    spans: list[tuple[int, int]] = []
    for match in _WORD_TOKEN_RE.finditer(text):
        words.append(match.group(0))
        spans.append((match.start(), match.end()))
    return words, spans


def align_sentence_to_word_tags(
    sentence: CanonicalSentence,
    tag_scheme: str = "bioes",
) -> tuple[list[str], list[tuple[int, int]], list[int]]:
    """Project canonical sentence annotations onto regex word tokens."""
    words, char_spans = tokenize_with_char_spans(sentence.text)
    if not words:
        return [], [], []
    encoded = encode_sentence_bio(
        sentence,
        offsets=char_spans,
        word_ids=None,
        tag_scheme=tag_scheme,
    )
    return words, char_spans, list(encoded.label_ids)


class WordVocab:
    """Word vocabulary built strictly from training tokens with case-folding option."""

    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"

    def __init__(self, stoi: dict[str, int] | None = None, *, lowercase: bool = True) -> None:
        self.lowercase = lowercase
        self.stoi: dict[str, int] = dict(stoi) if stoi is not None else {self.PAD_TOKEN: 0, self.UNK_TOKEN: 1}
        self.itos: list[str] = [tok for tok, _ in sorted(self.stoi.items(), key=lambda kv: kv[1])]

    def _norm(self, word: str) -> str:
        return word.lower() if self.lowercase else word

    @classmethod
    def build(
        cls,
        token_sequences: Sequence[Sequence[str]],
        *,
        min_freq: int = 1,
        lowercase: bool = True,
    ) -> "WordVocab":
        counts: Counter[str] = Counter()
        for seq in token_sequences:
            for w in seq:
                key = w.lower() if lowercase else w
                counts[key] += 1
        stoi = {cls.PAD_TOKEN: 0, cls.UNK_TOKEN: 1}
        for tok in sorted(counts):
            if counts[tok] >= min_freq and tok not in stoi:
                stoi[tok] = len(stoi)
        return cls(stoi=stoi, lowercase=lowercase)

    def encode(self, tokens: Sequence[str]) -> list[int]:
        unk_id = self.stoi[self.UNK_TOKEN]
        return [self.stoi.get(self._norm(tok), unk_id) for tok in tokens]

    def __len__(self) -> int:
        return len(self.stoi)

    def to_dict(self) -> dict[str, Any]:
        return {"lowercase": self.lowercase, "stoi": self.stoi}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "WordVocab":
        return cls(stoi=dict(payload["stoi"]), lowercase=bool(payload.get("lowercase", True)))


class CharVocab:
    """Character vocabulary built strictly from training word spellings."""

    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"

    def __init__(self, stoi: dict[str, int] | None = None) -> None:
        self.stoi: dict[str, int] = dict(stoi) if stoi is not None else {self.PAD_TOKEN: 0, self.UNK_TOKEN: 1}

    @classmethod
    def build(cls, token_sequences: Sequence[Sequence[str]], *, min_freq: int = 1) -> "CharVocab":
        counts: Counter[str] = Counter()
        for seq in token_sequences:
            for w in seq:
                for ch in w:
                    counts[ch] += 1
        stoi = {cls.PAD_TOKEN: 0, cls.UNK_TOKEN: 1}
        for ch in sorted(counts):
            if counts[ch] >= min_freq and ch not in stoi:
                stoi[ch] = len(stoi)
        return cls(stoi=stoi)

    def encode_word(self, word: str, max_char_len: int = 24) -> list[int]:
        unk_id = self.stoi[self.UNK_TOKEN]
        return [self.stoi.get(ch, unk_id) for ch in word[:max_char_len]]

    def __len__(self) -> int:
        return len(self.stoi)

    def to_dict(self) -> dict[str, Any]:
        return {"stoi": self.stoi}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CharVocab":
        return cls(stoi=dict(payload["stoi"]))


@dataclass(frozen=True)
class BiLSTMCharCNNConfig:
    """Hyperparameter container for BiLSTMCharCNNCRF."""

    word_vocab_size: int
    char_vocab_size: int
    word_emb_dim: int = 100
    char_emb_dim: int = 30
    char_cnn_filters: int = 50
    char_kernel_sizes: tuple[int, ...] = (3, 4)
    lstm_hidden_dim: int = 256
    lstm_layers: int = 1
    dropout: float = 0.3
    tag_scheme: str = "bioes"
    max_char_len: int = 24


try:
    import torch
    from torch import nn
    import torch.nn.functional as F
    from src.models.crf_token_classifier import LinearChainCRF
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    LinearChainCRF = None  # type: ignore[assignment]


_NN_BASE: type[Any] = nn.Module if nn is not None else object


class CharCNNEncoder(_NN_BASE):  # type: ignore[misc]
    """Multi-kernel 1D CNN with max-over-time pooling over character embeddings."""

    def __init__(
        self,
        char_vocab_size: int,
        char_emb_dim: int = 30,
        filters_per_kernel: int = 50,
        kernel_sizes: Sequence[int] = (3, 4),
        dropout: float = 0.3,
    ) -> None:
        if nn is None or torch is None:
            raise ImportError("PyTorch is required for CharCNNEncoder.")
        super().__init__()
        self.char_emb = nn.Embedding(char_vocab_size, char_emb_dim, padding_idx=0)
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=char_emb_dim,
                    out_channels=filters_per_kernel,
                    kernel_size=k,
                    padding=k // 2,
                )
                for k in kernel_sizes
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.out_dim = filters_per_kernel * len(kernel_sizes)

    def forward(self, char_ids: Any) -> Any:
        """Encode ``(B, W, C_len)`` char IDs to ``(B, W, out_dim)`` representations."""
        bsz, n_words, c_len = char_ids.shape
        flat = char_ids.reshape(bsz * n_words, c_len)
        emb = self.dropout(self.char_emb(flat)).transpose(1, 2)  # (B*W, D_c, C_len)
        pooled = [torch.relu(conv(emb)).max(dim=-1).values for conv in self.convs]
        cat = torch.cat(pooled, dim=-1)
        return cat.reshape(bsz, n_words, self.out_dim)


class BiLSTMCharCNNCRF(_NN_BASE):  # type: ignore[misc]
    """Word + Char-CNN + BiLSTM + constrained LinearChainCRF sequence tagger."""

    def __init__(self, config: BiLSTMCharCNNConfig) -> None:
        if nn is None or torch is None or LinearChainCRF is None:
            raise ImportError("PyTorch and LinearChainCRF are required for BiLSTMCharCNNCRF.")
        super().__init__()
        self.config = config
        self.tag_labels = get_tag_labels(config.tag_scheme)
        num_tags = len(self.tag_labels)

        self.word_emb = nn.Embedding(config.word_vocab_size, config.word_emb_dim, padding_idx=0)
        self.char_encoder = CharCNNEncoder(
            char_vocab_size=config.char_vocab_size,
            char_emb_dim=config.char_emb_dim,
            filters_per_kernel=config.char_cnn_filters,
            kernel_sizes=config.char_kernel_sizes,
            dropout=config.dropout,
        )
        input_dim = config.word_emb_dim + self.char_encoder.out_dim
        self.input_dropout = nn.Dropout(config.dropout)
        self.bilstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=config.lstm_hidden_dim,
            num_layers=config.lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=config.dropout if config.lstm_layers > 1 else 0.0,
        )
        self.output_dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(config.lstm_hidden_dim * 2, num_tags)
        self.crf = LinearChainCRF(
            n_tags=num_tags,
            use_bio_constraints=True,
            scheme=config.tag_scheme,
        )

    def emissions(self, word_ids: Any, char_ids: Any, mask: Any) -> Any:
        """Compute per-word tag emissions ``(B, W, C)`` using packed LSTM sequences."""
        word_repr = self.word_emb(word_ids)
        char_repr = self.char_encoder(char_ids)
        feats = self.input_dropout(torch.cat([word_repr, char_repr], dim=-1))

        lengths = mask.long().sum(dim=1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            feats, lengths, batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.bilstm(packed)
        lstm_out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=word_ids.size(1)
        )
        return self.classifier(self.output_dropout(lstm_out))

    def forward(self, word_ids: Any, char_ids: Any, mask: Any, tags: Any) -> Any:
        """Compute batch-mean constrained CRF negative log-likelihood loss."""
        logits = self.emissions(word_ids, char_ids, mask)
        return self.crf(logits, tags, mask)

    @torch.no_grad()  # type: ignore[misc]
    def decode_batch(
        self,
        word_ids: Any,
        char_ids: Any,
        mask: Any,
    ) -> list[list[int]]:
        """Run Viterbi decoding returning word-level tag ID sequences."""
        logits = self.emissions(word_ids, char_ids, mask)
        return list(self.crf.decode(logits, mask))

    def decode_sentence_spans(
        self,
        sentence: CanonicalSentence,
        word_vocab: WordVocab,
        char_vocab: CharVocab,
        *,
        device: Any | None = None,
    ) -> list[EntitySpanRecord]:
        """Decode a single ``CanonicalSentence`` into canonical ``EntitySpanRecord`` objects."""
        words, char_spans = tokenize_with_char_spans(sentence.text)
        if not words:
            return []
        w_ids, c_ids, m_ids, _ = collate_bilstm_batch(
            [(words, [0] * len(words))],
            word_vocab=word_vocab,
            char_vocab=char_vocab,
            max_char_len=self.config.max_char_len,
        )
        if device is not None:
            w_ids = w_ids.to(device)
            c_ids = c_ids.to(device)
            m_ids = m_ids.to(device)
        pred_tag_seqs = self.decode_batch(w_ids, c_ids, m_ids)
        spans = decode_bio_to_spans(
            sentence_id=sentence.sentence_id,
            text=sentence.text,
            label_ids=pred_tag_seqs[0][: len(char_spans)],
            offsets=char_spans,
            word_ids=None,
            tag_scheme=self.config.tag_scheme,
        )
        return [
            EntitySpanRecord(
                sentence_id=sentence.sentence_id,
                spans=sp.spans,
                type=sp.type,
                source=sentence.source,
            )
            for sp in spans
        ]

    def save_checkpoint(
        self,
        checkpoint_dir: Path,
        word_vocab: WordVocab,
        char_vocab: CharVocab,
        *,
        extra_meta: dict[str, Any] | None = None,
    ) -> None:
        """Persist model weights, config, and vocabularies reproducibly."""
        ckpt = Path(checkpoint_dir)
        ckpt.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), ckpt / "model_state.pt")
        payload = {
            "config": asdict(self.config),
            "word_vocab": word_vocab.to_dict(),
            "char_vocab": char_vocab.to_dict(),
            "meta": extra_meta or {},
        }
        (ckpt / "checkpoint_meta.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )

    @classmethod
    def load_checkpoint(
        cls,
        checkpoint_dir: Path,
        *,
        device: Any | None = None,
    ) -> tuple["BiLSTMCharCNNCRF", WordVocab, CharVocab]:
        """Load saved BiLSTMCharCNNCRF model and vocabularies with ``weights_only=True``."""
        ckpt = Path(checkpoint_dir)
        meta = json.loads((ckpt / "checkpoint_meta.json").read_text(encoding="utf-8"))
        cfg_raw = dict(meta["config"])
        cfg_raw["char_kernel_sizes"] = tuple(int(k) for k in cfg_raw["char_kernel_sizes"])
        cfg = BiLSTMCharCNNConfig(**cfg_raw)
        model = cls(cfg)
        state = torch.load(ckpt / "model_state.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        if device is not None:
            model = model.to(device)
        model.eval()
        return (
            model,
            WordVocab.from_dict(meta["word_vocab"]),
            CharVocab.from_dict(meta["char_vocab"]),
        )


def collate_bilstm_batch(
    examples: Sequence[tuple[Sequence[str], Sequence[int]]],
    *,
    word_vocab: WordVocab,
    char_vocab: CharVocab,
    max_char_len: int = 24,
) -> tuple[Any, Any, Any, Any]:
    """Collate variable-length word/tag examples into padded tensors."""
    if torch is None:
        raise ImportError("PyTorch is required to collate batches.")
    bsz = len(examples)
    max_words = max((len(words) for words, _ in examples), default=1)
    max_words = max(1, max_words)

    word_tensor = torch.zeros((bsz, max_words), dtype=torch.long)
    char_tensor = torch.zeros((bsz, max_words, max_char_len), dtype=torch.long)
    mask_tensor = torch.zeros((bsz, max_words), dtype=torch.bool)
    tag_tensor = torch.zeros((bsz, max_words), dtype=torch.long)

    for b, (words, tags) in enumerate(examples):
        n = len(words)
        if n == 0:
            # Keep 1 masked dummy position so CRF forward does not see empty sequence
            mask_tensor[b, 0] = True
            continue
        w_ids = word_vocab.encode(words)
        word_tensor[b, :n] = torch.tensor(w_ids, dtype=torch.long)
        mask_tensor[b, :n] = True
        tag_tensor[b, :n] = torch.tensor(list(tags[:n]), dtype=torch.long)
        for w_idx, w in enumerate(words):
            c_ids = char_vocab.encode_word(w, max_char_len=max_char_len)
            if c_ids:
                char_tensor[b, w_idx, : len(c_ids)] = torch.tensor(c_ids, dtype=torch.long)

    return word_tensor, char_tensor, mask_tensor, tag_tensor
