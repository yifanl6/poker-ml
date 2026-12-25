"""Small CPU runtime for the six frozen single-layer GRUs. Export with python -m src.compact_gru."""
from dataclasses import dataclass
import hashlib
import json
from zipfile import ZipFile

import numpy as np

from src.inference import BUNDLE, BET, TARGET, CHANNELS, CONT, Predictor, _events, _snapshot


def export(bundle=BUNDLE):
    """Verify the original PyTorch archive and copy its float32 weights without retraining."""
    source = Predictor(bundle)
    arrays = {"source_sha256": hashlib.sha256(bundle.read_bytes()).hexdigest()}
    for task, models in source.models.items():
        for seed, model in zip(source.metadata["seeds"], models, strict=True):
            for name, tensor in model.state_dict().items():
                arrays[f"{task}/{seed}/{name}"] = tensor.detach().cpu().numpy()
    np.savez_compressed(bundle.with_suffix(".npz"), **arrays)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -80, 80)))


@dataclass(frozen=True)
class FrozenGRU:
    weights: dict
    training = False

    def score(self, x, events, lengths):
        w = self.weights
        context = np.maximum(x @ w["context.0.weight"].T + w["context.0.bias"], 0)
        inputs = events @ w["gru.weight_ih_l0"].T + w["gru.bias_ih_l0"]
        hidden = np.zeros((len(x), inputs.shape[-1] // 3), dtype=np.float32)
        for t, step in enumerate(inputs):
            recurrent = hidden @ w["gru.weight_hh_l0"].T + w["gru.bias_hh_l0"]
            ir, iz, inn = np.split(step, 3, axis=1)
            hr, hz, hn = np.split(recurrent, 3, axis=1)
            # PyTorch applies the reset gate after the hidden projection.
            candidate = np.tanh(inn + sigmoid(ir + hr) * hn)
            updated = candidate + sigmoid(iz + hz) * (hidden - candidate)
            hidden = np.where((t < lengths)[:, None], updated, hidden)
        joined = np.concatenate((context, hidden), axis=1)
        combined = np.maximum(joined @ w["head.0.0.weight"].T + w["head.0.0.bias"], 0)
        return sigmoid(combined @ w["head.1.weight"].T + w["head.1.bias"]).ravel()


class CompactPredictor(Predictor):
    """Serve the original ensemble using NumPy, without importing the training runtime."""

    def __init__(self, path=BUNDLE):
        with ZipFile(path) as archive:
            meta = json.loads(archive.read("manifest.json"))
        if (meta["format"] != 1 or meta["network"]["layers"] != 1
                or meta["channels"] != list(CHANNELS) or meta["continuous"] != list(CONT)
                or meta["seeds"] != [42, 123, 456] or meta["calibration"] != "identity"
                or set(meta["tasks"]) != {BET, TARGET}):
            raise ValueError("Unsupported compact GRU bundle")
        self.metadata = meta
        self.models = {}
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as weights:
            if weights["source_sha256"].item() != hashlib.sha256(path.read_bytes()).hexdigest():
                raise ValueError("Stale GRU weights. Run python -m src.compact_gru")
            for task in meta["tasks"]:
                self.models[task] = []
                for seed in meta["seeds"]:
                    prefix = f"{task}/{seed}/"
                    state = {k.removeprefix(prefix): weights[k] for k in weights if k.startswith(prefix)}
                    self.models[task].append(FrozenGRU(state))

    def seed_probabilities(self, target, snapshots, events):
        if not len(snapshots) or len(snapshots) != len(events):
            raise ValueError("Unequal or empty input batches")
        spec = self.metadata["tasks"][target]
        x = np.stack([_snapshot(row, spec) for row in snapshots])
        lengths = np.array([len(seq) for seq in events])
        padded = np.zeros((max(lengths), len(events), len(CHANNELS)), dtype=np.float32)
        for i, seq in enumerate(events):
            padded[:len(seq), i] = _events(seq, spec)
        scores = np.column_stack([m.score(x, padded, lengths) for m in self.models[target]])
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite model output")
        return scores


if __name__ == "__main__":
    export()
