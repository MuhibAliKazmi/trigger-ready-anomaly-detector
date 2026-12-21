"""Build per-jet features and standardise them with QCD training data."""

from dataclasses import dataclass

import numpy as np

N_CONSTITUENTS = 200
N_SELECTED = 16
FEATURES_PER_CONSTITUENT = 3
N_FEATURES = N_SELECTED * FEATURES_PER_CONSTITUENT
FEATURE_CHUNK_SIZE = 100_000


@dataclass(frozen=True)
class Scaler:
    """Feature mean and standard deviation fitted on QCD jets only."""

    mean: np.ndarray
    std: np.ndarray

    def transform(self, features: np.ndarray) -> np.ndarray:
        """Return standardised features as float32."""
        return ((features - self.mean) / self.std).astype(np.float32)


def _wrap_delta_phi(delta_phi: np.ndarray) -> np.ndarray:
    """Wrap angle differences to the half-open interval [-pi, pi)."""
    return (delta_phi + np.pi) % (2.0 * np.pi) - np.pi


def extract_features(
    momenta: np.ndarray, chunk_size: int = FEATURE_CHUNK_SIZE
) -> np.ndarray:
    """Return 48 features per jet from up to 200 constituent four-momenta.

    Input shape is (n_jets, 200, 4) with E, PX, PY, PZ per constituent. The
    16 highest-pT constituents are kept. For each one the features are:
    relative pT (particle pT / jet pT), delta-eta and delta-phi from the jet
    four-vector axis. Missing slots are filled with three zeros.

    Rows are processed in chunks to limit peak memory while the full momenta
    array stays in memory.

    Output shape is (n_jets, 48), ordered as
    [relative pT, delta-eta, delta-phi] for slot 0 to slot 15.
    """
    momenta = np.asarray(momenta, dtype=np.float32)
    if momenta.ndim != 3 or momenta.shape[1:] != (N_CONSTITUENTS, 4):
        raise ValueError(
            f"momenta must have shape (n_jets, {N_CONSTITUENTS}, 4), "
            f"got {momenta.shape}"
        )
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if momenta.shape[0] == 0:
        return np.empty((0, N_FEATURES), dtype=np.float32)

    features = np.empty((momenta.shape[0], N_FEATURES), dtype=np.float32)
    for start in range(0, momenta.shape[0], chunk_size):
        stop = min(start + chunk_size, momenta.shape[0])
        features[start:stop] = _extract_features_chunk(momenta[start:stop])
    return features


def _extract_features_chunk(momenta: np.ndarray) -> np.ndarray:
    """Build 48 features per jet for one chunk of momenta."""
    energy = momenta[:, :, 0]
    px = momenta[:, :, 1]
    py = momenta[:, :, 2]
    pz = momenta[:, :, 3]

    particle_pt = np.hypot(px, py)
    top_index = np.argsort(-particle_pt, axis=1, kind="stable")[:, :N_SELECTED]
    top_pt = np.take_along_axis(particle_pt, top_index, axis=1)
    top_px = np.take_along_axis(px, top_index, axis=1)
    top_py = np.take_along_axis(py, top_index, axis=1)
    top_pz = np.take_along_axis(pz, top_index, axis=1)

    safe_top_pt = np.where(top_pt > 0.0, top_pt, 1.0)
    top_eta = np.arcsinh(top_pz / safe_top_pt)
    top_phi = np.arctan2(top_py, top_px)

    jet_energy = energy.sum(axis=1)
    jet_px = px.sum(axis=1)
    jet_py = py.sum(axis=1)
    jet_pz = pz.sum(axis=1)
    jet_pt = np.hypot(jet_px, jet_py)

    safe_jet_pt = np.where(jet_pt > 0.0, jet_pt, 1.0)
    valid_jet = (jet_pt > 0.0) & (jet_energy > np.abs(jet_pz))
    safe_numerator = np.where(valid_jet, jet_energy + jet_pz, 1.0)
    safe_denominator = np.where(valid_jet, jet_energy - jet_pz, 1.0)
    jet_eta = np.where(
        valid_jet,
        0.5 * np.log(safe_numerator / safe_denominator),
        0.0,
    )
    jet_phi = np.where(jet_pt > 0.0, np.arctan2(jet_py, jet_px), 0.0)

    relative_pt = top_pt / safe_jet_pt[:, None]
    delta_eta = top_eta - jet_eta[:, None]
    delta_phi = _wrap_delta_phi(top_phi - jet_phi[:, None])

    features = np.stack((relative_pt, delta_eta, delta_phi), axis=-1)
    valid_slot = (top_pt > 0.0) & valid_jet[:, None]
    features = np.where(valid_slot[:, :, None], features, 0.0)
    return features.reshape(momenta.shape[0], N_FEATURES).astype(np.float32)


def fit_scaler(features: np.ndarray, labels: np.ndarray) -> Scaler:
    """Fit mean and standard deviation using rows with label 0 (QCD) only."""
    features = np.asarray(features)
    labels = np.asarray(labels)
    if features.ndim != 2 or features.shape[1] != N_FEATURES:
        raise ValueError(
            f"features must have shape (n_jets, {N_FEATURES}), got {features.shape}"
        )
    if labels.shape != (features.shape[0],):
        raise ValueError("labels must have one entry per jet")

    qcd = features[labels == 0]
    if qcd.shape[0] == 0:
        raise ValueError("No QCD jets found; cannot fit scaler.")

    mean = qcd.mean(axis=0, dtype=np.float64)
    std = qcd.std(axis=0, dtype=np.float64)
    std = np.where(std > 0.0, std, 1.0)
    return Scaler(mean=mean.astype(np.float32), std=std.astype(np.float32))
