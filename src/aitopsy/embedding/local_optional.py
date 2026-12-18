"""Optional in-process embedder (``sentence-transformers`` or ``fastembed``/ONNX Runtime).

Install with ``uv sync --extra local-embed``. Imports happen lazily inside this
module; when no supported library is present a :class:`MissingDependencyError`
(exit 3) names the exact install command.
"""

from __future__ import annotations

import hashlib
import importlib
from collections.abc import Sequence
from typing import Any

from aitopsy.domain.policy import PrivacyLane
from aitopsy.errors import MissingDependencyError

INSTALL_HINT = "uv sync --extra local-embed"
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SUPPORTED_LIBRARIES = ("sentence_transformers", "fastembed")


def _import_first(names: Sequence[str]) -> tuple[str, Any]:
    missing: list[str] = []
    for name in names:
        try:
            return name, importlib.import_module(name)
        except ImportError:
            missing.append(name)
    raise MissingDependencyError(
        f"local embeddings need one of {', '.join(names)}; install with `{INSTALL_HINT}`",
        details={"missing": missing, "install": INSTALL_HINT},
    )


class LocalOptionalEmbedder:
    lane = PrivacyLane.PRIVATE

    def __init__(
        self,
        model_name: str | None = None,
        *,
        library: str = "auto",
        device: str | None = None,
        batch_size: int = 32,
    ) -> None:
        names = SUPPORTED_LIBRARIES if library == "auto" else (library,)
        if any(n not in SUPPORTED_LIBRARIES for n in names):
            raise MissingDependencyError(
                f"unsupported local embedding library {library!r}",
                details={"supported": list(SUPPORTED_LIBRARIES), "install": INSTALL_HINT},
            )
        self.library, self._module = _import_first(names)
        self.model_name = model_name or DEFAULT_MODEL
        self.device = device
        self.batch_size = batch_size
        self.dimensions = 0
        self.embedder_id = f"local:{self.library}:{self.model_name}"
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            if self.library == "sentence_transformers":
                self._model = self._module.SentenceTransformer(self.model_name, device=self.device)
            else:
                self._model = self._module.TextEmbedding(model_name=self.model_name)
        return self._model

    def fingerprint(self) -> str:
        material = f"local|{self.model_name}|{self.dimensions}"
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    def embed(self, texts: Sequence[str], *, label: Any | None = None) -> list[list[float]]:
        """In-process (``PRIVATE`` lane): ``label`` is accepted for ABI parity only."""
        if not texts:
            return []
        model = self._load()
        if self.library == "sentence_transformers":
            raw = model.encode(list(texts), batch_size=self.batch_size, normalize_embeddings=True)
        else:
            raw = list(model.embed(list(texts), batch_size=self.batch_size))
        vectors = [[float(x) for x in row] for row in raw]
        self.dimensions = len(vectors[0]) if vectors else self.dimensions
        return vectors


__all__ = ["DEFAULT_MODEL", "INSTALL_HINT", "SUPPORTED_LIBRARIES", "LocalOptionalEmbedder"]
