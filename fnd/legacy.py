"""Optional scikit-learn fallback.

The original project shipped code for ``model.pkl`` and ``vector.pkl`` but the
files were never published, so the fallback always crashed. This module only
activates when both files exist; ``train.py`` creates them.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

from .text_utils import legacy_preprocess

logger = logging.getLogger(__name__)


class LegacyClassifier:
    """TF-IDF + linear model used when the transformer is unavailable."""

    def __init__(self, model_path: Path, vector_path: Path, allow_download: bool = True) -> None:
        self.model_path = Path(model_path)
        self.vector_path = Path(vector_path)
        self.allow_download = allow_download
        self._model = None
        self._vector = None
        self._load_error: str | None = None

    @property
    def available(self) -> bool:
        return self.model_path.is_file() and self.vector_path.is_file()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._vector is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def load(self) -> bool:
        """Load the pickles. Returns False when the artifacts are absent."""
        if self.is_loaded:
            return True
        if not self.available:
            self._load_error = (
                f"missing artifacts: expected {self.model_path.name} and "
                f"{self.vector_path.name} next to app.py (run `python train.py`)"
            )
            logger.info("Legacy fallback disabled, %s", self._load_error)
            return False

        try:
            with self.model_path.open("rb") as model_file:
                self._model = pickle.load(model_file)
            with self.vector_path.open("rb") as vector_file:
                self._vector = pickle.load(vector_file)
        except Exception as exc:  # noqa: BLE001 - corrupt or wrong-version pickle
            self._load_error = f"artifacts could not be read: {exc}"
            logger.warning("Legacy fallback disabled, %s", self._load_error)
            self._model = self._vector = None
            return False

        logger.info("Legacy fallback ready")
        return True

    def predict(self, text: str) -> tuple[str, float]:
        """Return ``(verdict, confidence_percent)``."""
        if not self.load():
            raise RuntimeError(self._load_error or "the fallback model is unavailable")

        features = self._vector.transform([legacy_preprocess(text, allow_download=self.allow_download)])
        prediction = int(self._model.predict(features)[0])

        raw_score = 0.0
        if hasattr(self._model, "decision_function"):
            raw_score = abs(float(self._model.decision_function(features)[0]))
        elif hasattr(self._model, "predict_proba"):
            probabilities = self._model.predict_proba(features)[0]
            raw_score = abs(float(probabilities.max()) - 0.5) * 2.0

        # Map a raw margin to a 0..100 confidence without overstating it.
        confidence = max(50.0, min(92.0, 50.0 + raw_score * 12.0))
        verdict = "Fake" if prediction == 1 else "Real"
        return verdict, round(confidence, 1)
