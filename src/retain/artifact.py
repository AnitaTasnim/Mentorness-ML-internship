"""Save and load a trained model with its report."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from numpy.typing import NDArray

from .features import FEATURES


@dataclass(frozen=True)
class ChurnModel:
    estimator: Any
    report: dict[str, Any]

    @property
    def horizon_days(self) -> int:
        return int(self.report["config"]["horizon_days"])

    @property
    def active_days(self) -> int:
        return int(self.report["config"]["active_days"])

    def probability(self, features: pd.DataFrame) -> NDArray[np.float64]:
        return np.asarray(self.estimator.predict_proba(features[FEATURES])[:, 1], dtype=np.float64)

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.estimator, folder / "model.joblib")
        report = self.report | {"features": FEATURES, "sklearn": sklearn.__version__}
        (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> ChurnModel:
        """Only load folders you trust: joblib files can run code when opened."""
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        if report["features"] != FEATURES:
            raise ValueError("model was trained with different features; train it again")
        if report["sklearn"] != sklearn.__version__:
            raise ValueError(
                f"model needs scikit-learn {report['sklearn']}, found {sklearn.__version__}"
            )
        return cls(joblib.load(folder / "model.joblib"), report)
