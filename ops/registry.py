"""Register a reproducible local snapshot. Verify the stored version before aliasing it."""
import hashlib
import json
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

os.environ["MLFLOW_ENABLE_TELEMETRY"] = "false"
import mlflow
import pandas as pd

from src.analysis_service import AnalysisInput, AnalysisService
from src.model_bundle import DIRECTORY, FILES, bundle_id, manifest

ROOT = DIRECTORY.parent
STORE = ROOT / ".riverlens" / "registry"
NAME = "RiverLens"
EXAMPLE = dict(
    hero="p4", cards="Ah4h",
    actions=["p3 f", "p4 cbr 210", "p5 f", "p6 f", "p1 cc", "p2 f", "d db 7d5h9d",
             "p1 cc", "p4 cc", "d db 7c", "p1 cc", "p4 cc", "d db Qh", "p1 cbr 230"],
)


def register():
    STORE.mkdir(parents=True, exist_ok=True)
    uri = f"sqlite:///{STORE / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = mlflow.MlflowClient()
    experiment = client.get_experiment_by_name(NAME)
    if experiment is None:
        client.create_experiment(NAME, artifact_location=(STORE / "artifacts").as_uri())
    mlflow.set_experiment(NAME)
    digest = bundle_id()
    files = sorted((ROOT / "src").glob("*.py"))
    requirements = ROOT / "requirements-runtime.txt"
    code = hashlib.sha256()
    for file in [*files, requirements]:
        code.update(file.name.encode())
        code.update(hashlib.sha256(file.read_bytes()).digest())
    tags = {"bundle_sha256": digest, "code_sha256": code.hexdigest(), "cohort": "development"}
    versions = client.search_model_versions(f"name='{NAME}'")
    version = next((v for v in versions if all(v.tags.get(k) == s for k, s in tags.items())), None)
    if version is None:
        with TemporaryDirectory() as folder, mlflow.start_run(tags=tags, run_name=digest[:12]):
            source = Path(folder) / "src"
            source.mkdir()
            for file in files:
                copyfile(file, source / file.name)
            bundle = Path(folder) / "bundle"
            bundle.mkdir()
            for name in FILES:
                copyfile(DIRECTORY / name, bundle / name)
            (bundle / "manifest.json").write_text(json.dumps(manifest(), sort_keys=True))
            info = mlflow.pyfunc.log_model(
                name="engine", loader_module="src.registry_model", data_path=str(bundle),
                code_paths=[str(source)], pip_requirements=str(requirements), metadata=tags,
            )
            version = mlflow.register_model(info.model_uri, NAME, tags=tags)
    address = f"models:/{NAME}/{version.version}"
    restored = mlflow.pyfunc.load_model(address)
    actual = restored.predict(pd.DataFrame({"request": [json.dumps(EXAMPLE)]}))[0]
    expected = AnalysisService().analyze(AnalysisInput(**EXAMPLE)).model_dump(mode="json")
    if actual != expected:
        raise RuntimeError("Registry round-trip failed. Alias unchanged.")
    client.set_registered_model_alias(NAME, "verified", version.version)
    print(json.dumps(dict(model=address, alias="verified", **tags), indent=2))


if __name__ == "__main__":
    register()
