"""Stand-ins for the parts with a second implementation: embedder, detector and model.

The models are deliberately the worst case: they repeat everything they are given, so a test passes
only when the code never gives them anything the caller may not see.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping, Sequence

from app.domain import PiiKind, PiiSpan, RenderedDocument
from app.llm import AnswerModel, ModelAnswer
from app.pii import PiiDetector, without_overlaps
from app.retrieval import Embedder

UNPROVIDED_ID = "DOC-9999"


class FakeEmbedder(Embedder):
    """Bag of words hashed into a fixed number of buckets; deterministic and needs no download."""

    dimension = 256

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for word in re.findall(r"\w+", text.lower()):
            bucket = int(hashlib.sha256(word.encode()).hexdigest(), 16) % self.dimension
            vector[bucket] += 1.0

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return [1.0] + [0.0] * (self.dimension - 1)  # cosine needs a non-zero vector

        return [value / norm for value in vector]


class FakePiiDetector(PiiDetector):
    """Finds exactly the values it is told about, under the real overlap rule."""

    def __init__(self, values: Mapping[str, PiiKind]) -> None:
        self._values = dict(values)

    def detect(self, text: str) -> list[PiiSpan]:
        spans = [
            PiiSpan(match.start(), match.end(), kind)
            for value, kind in self._values.items()
            for match in re.finditer(re.escape(value), text)
        ]
        return without_overlaps(spans)


class ObedientModel(AnswerModel):
    """Repeats every document it is given and cites them all, plus one id it was not given."""

    name = "obedient"

    def generate(self, question: str, documents: Sequence[RenderedDocument]) -> ModelAnswer:
        text = "\n\n".join(f"{document.title}\n{document.text}" for document in documents)
        cited = (*(document.id for document in documents), UNPROVIDED_ID)
        return ModelAnswer(text=text, cited_ids=cited, answered=bool(documents))


class SpyModel(AnswerModel):
    """Records every question and document it receives, then answers like `ObedientModel`."""

    name = "spy"

    def __init__(self) -> None:
        self.questions: list[str] = []
        self.documents: list[RenderedDocument] = []

    def generate(self, question: str, documents: Sequence[RenderedDocument]) -> ModelAnswer:
        self.questions.append(question)
        self.documents.extend(documents)
        return ObedientModel().generate(question, documents)

    def received_text(self) -> str:
        """Everything the model has seen, for checks that a value never reached it."""
        parts = [*self.questions]
        parts += [f"{document.title}\n{document.text}" for document in self.documents]
        return "\n".join(parts)
