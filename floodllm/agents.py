"""Optional LLM-backed components of the two information agents.

Two stages of the paper need a model, not just string formatting:

* the **Relevant Info Agent** rewrites a parcel description with a fixed
  instruction-tuned LLM before it enters the prompt;
* the **Div-max Neighbor Info Agent** embeds neighbour descriptions with the
  *same* model family used for inference, taking an intermediate hidden state as
  the embedding.

Both are optional: the dependency-free renderer and the 8-d feature embedder stay
the default so that the repository runs (and its tests pass) on a CPU with no
model weights.  These classes are only imported when ``--summarizer llm`` or
``--embedder llm`` is requested, and they need ``torch`` + ``transformers``:

    pip install torch transformers

Nothing in this module is exercised by the offline test suite; it is written
against the Hugging Face API but has not been executed in this repository.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

# --------------------------------------------------------------------------- #
# Shared lazy imports
# --------------------------------------------------------------------------- #


def _require_transformers():
    try:
        import torch  # noqa: F401
        from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "LLM-backed agents need torch and transformers:\n"
            "    pip install torch transformers\n"
            "or use the default --summarizer none / --embedder feature"
        ) from exc
    import torch
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    return torch, AutoModel, AutoModelForCausalLM, AutoTokenizer


def _pick_dtype(torch, name: str):
    if name in (None, "", "auto"):
        return torch.float32
    return {"float32": torch.float32, "float16": torch.float16,
            "bfloat16": torch.bfloat16}[name]


# --------------------------------------------------------------------------- #
# Embedding model: intermediate hidden state of the inference model
# --------------------------------------------------------------------------- #


class LLMEmbedder:
    """Embed text with an intermediate layer of a causal LM.

    The paper reports ``d_emb = 1024`` and says the dimension follows the provider
    of the model used at inference.  Because no pooling rule is published, this
    implementation mean-pools the non-padding tokens of one hidden layer; set
    ``layer`` explicitly if you know the layer that was used.
    """

    def __init__(
        self,
        model_name: str,
        *,
        layer: Optional[int] = None,
        pooling: str = "mean",
        dtype: str = "bfloat16",
        device: Optional[str] = None,
        max_length: int = 512,
        batch_size: int = 16,
        cache_path: Optional[Path] = None,
    ):
        torch, _, AutoModel, AutoTokenizer = _require_transformers()
        self._torch = torch
        self.model_name = model_name
        self.pooling = pooling
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModel.from_pretrained(
            model_name,
            torch_dtype=_pick_dtype(torch, dtype),
            trust_remote_code=True,
        ).to(self.device).eval()

        n_layers = self.model.config.num_hidden_layers
        self.layer = n_layers // 2 if layer is None else (layer if layer >= 0 else n_layers + layer + 1)
        if not 0 <= self.layer <= n_layers:
            raise ValueError(f"layer {layer} out of range for a {n_layers}-layer model")
        self.dimension = int(self.model.config.hidden_size)

        self._cache: Dict[str, np.ndarray] = {}
        self._cache_path = Path(cache_path) if cache_path else None
        self._load_cache()

    # -- cache ---------------------------------------------------------- #
    def _key(self, text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def _load_cache(self) -> None:
        if not self._cache_path or not self._cache_path.is_file():
            return
        with open(self._cache_path, encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                self._cache[row["key"]] = np.asarray(row["vector"], dtype=np.float32)

    def _append_cache(self, key: str, vector: np.ndarray) -> None:
        if not self._cache_path:
            return
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._cache_path, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps({"key": key, "vector": vector.tolist()}) + "\n")

    # -- embedding ------------------------------------------------------ #
    def embed_many(self, texts: Sequence[str]) -> np.ndarray:
        torch = self._torch
        pending = [t for t in dict.fromkeys(texts) if self._key(t) not in self._cache]
        for start in range(0, len(pending), self.batch_size):
            batch = pending[start:start + self.batch_size]
            encoded = self.tokenizer(
                list(batch), padding=True, truncation=True,
                max_length=self.max_length, return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                outputs = self.model(**encoded, output_hidden_states=True)
            hidden = outputs.hidden_states[self.layer]  # (batch, tokens, d)
            mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            if self.pooling == "mean":
                vector = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            elif self.pooling == "last":
                lengths = encoded["attention_mask"].sum(dim=1) - 1
                vector = hidden[torch.arange(hidden.size(0)), lengths]
            else:
                raise ValueError(f"unknown pooling {self.pooling!r}")
            vector = vector.float().cpu().numpy()
            for text, row in zip(batch, vector):
                key = self._key(text)
                self._cache[key] = row.astype(np.float32)
                self._append_cache(key, row.astype(np.float32))
        return np.stack([self._cache[self._key(t)] for t in texts])

    def embed(self, text: str) -> np.ndarray:
        return self.embed_many([text])[0]


# --------------------------------------------------------------------------- #
# Summariser: fixed LLM that rewrites a parcel description
# --------------------------------------------------------------------------- #

SUMMARY_SYSTEM = (
    "You summarise cadastral-parcel descriptions used for urban flood-risk "
    "assessment. Rewrite the description as one compact factual paragraph of at "
    "most 90 words. Keep every numeric value with its unit (elevation in metres "
    "AHD, distances in metres, dates). Do not add information, do not speculate "
    "about flood risk, do not use markdown, do not address the reader."
)

SUMMARY_PROMPT = "Description to summarise:\n{text}\n\nSummary:"


class LLMSummarizer:
    """Rewrite ``Rela(e)`` with a fixed instruction-tuned model.

    The summarisation prompt is not published; the one above is reconstructed and
    is intentionally lossless about numbers, because the downstream prompt grades
    risk from them.
    """

    def __init__(
        self,
        model_name: str,
        *,
        dtype: str = "bfloat16",
        device: Optional[str] = None,
        max_new_tokens: int = 220,
        max_input_tokens: int = 1024,
        cache_path: Optional[Path] = None,
    ):
        torch, _, AutoModelForCausalLM, AutoTokenizer = _require_transformers()
        self._torch = torch
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.max_input_tokens = max_input_tokens
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=_pick_dtype(torch, dtype), trust_remote_code=True
        ).to(self.device).eval()

        self._cache: Dict[str, str] = {}
        self._cache_path = Path(cache_path) if cache_path else None
        self._load_cache()

    def _key(self, text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def _load_cache(self) -> None:
        if not self._cache_path or not self._cache_path.is_file():
            return
        with open(self._cache_path, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    self._cache[row["key"]] = row["summary"]

    def _append_cache(self, key: str, summary: str) -> None:
        if not self._cache_path:
            return
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._cache_path, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps({"key": key, "summary": summary}, ensure_ascii=False) + "\n")

    def summarize(self, text: str) -> str:
        key = self._key(text)
        if key in self._cache:
            return self._cache[key]

        torch = self._torch
        messages = [
            {"role": "system", "content": SUMMARY_SYSTEM},
            {"role": "user", "content": SUMMARY_PROMPT.format(text=text.strip())},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        encoded = self.tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=self.max_input_tokens
        ).to(self.device)
        with torch.no_grad():
            generated = self.model.generate(
                **encoded,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                num_beams=1,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        new_tokens = generated[0, encoded["input_ids"].shape[1]:]
        summary = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        if not summary:
            summary = text.strip()
        self._cache[key] = summary
        self._append_cache(key, summary)
        return summary

    __call__ = summarize


__all__ = ["LLMEmbedder", "LLMSummarizer", "SUMMARY_SYSTEM", "SUMMARY_PROMPT"]
