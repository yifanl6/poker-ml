"""MLflow Python flavor for the frozen public-prefix analysis engine."""
import json
from pathlib import Path

from src.analysis_service import AnalysisInput, AnalysisService
from src.model_bundle import manifest


class RegisteredEngine:
    def __init__(self, directory):
        if manifest(directory) != json.loads((directory / "manifest.json").read_text()):
            raise ValueError("Model bundle does not match the registered manifest")
        self.engine = AnalysisService(bundle=directory)

    def predict(self, data):
        # One JSON request per row preserves the ordered, variable-length action list.
        return [
            self.engine.analyze(AnalysisInput.model_validate_json(value)).model_dump(mode="json")
            for value in data["request"]
        ]


def _load_pyfunc(path):
    return RegisteredEngine(Path(path))
