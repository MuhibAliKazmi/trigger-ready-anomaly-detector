import numpy as np
import pytest

from src.features import N_FEATURES, extract_features, fit_scaler


def _massless(px, py, pz):
    energy = np.sqrt(px * px + py * py + pz * pz)
    return (energy, px, py, pz)


def _make_jet(particles):
    momenta = np.zeros((1, 200, 4), dtype=np.float32)
    for index, particle in enumerate(particles):
        momenta[0, index] = particle
    return momenta


def test_extract_features_shape_and_zero_padding():
    particles = [
        _massless(3.0, 4.0, 5.0),
        _massless(10.0, 0.0, 0.0),
        _massless(1.0, 0.0, 0.0),
    ]
    features = extract_features(_make_jet(particles))

    assert features.shape == (1, N_FEATURES)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()
    assert np.all(features[0, 3 * len(particles) :] == 0.0)


def test_extract_features_uses_highest_pt_and_relative_values():
    particles = [
        _massless(3.0, 4.0, 5.0),
        _massless(10.0, 0.0, 0.0),
        _massless(1.0, 0.0, 0.0),
    ]
    features = extract_features(_make_jet(particles)).reshape(16, 3)

    jet_pt = np.sqrt(14.0**2 + 4.0**2)
    jet_energy = sum(particle[0] for particle in particles)
    jet_pz = 5.0
    jet_eta = 0.5 * np.log((jet_energy + jet_pz) / (jet_energy - jet_pz))
    jet_phi = np.arctan2(4.0, 14.0)

    assert features[0, 0] == pytest.approx(10.0 / jet_pt, rel=1e-6)
    assert features[0, 1] == pytest.approx(-jet_eta, abs=1e-6)
    assert features[0, 2] == pytest.approx(-jet_phi, abs=1e-6)
    assert features[1, 0] == pytest.approx(5.0 / jet_pt, rel=1e-6)
    assert features[2, 0] == pytest.approx(1.0 / jet_pt, rel=1e-6)
    assert np.all(features[3:] == 0.0)


def test_delta_phi_is_wrapped_to_pi_interval():
    particles = [
        _massless(10.0 * np.cos(-np.pi + 0.05), 10.0 * np.sin(-np.pi + 0.05), 0.0),
        _massless(np.cos(np.pi - 0.05), np.sin(np.pi - 0.05), 0.0),
    ]
    features = extract_features(_make_jet(particles)).reshape(16, 3)

    assert np.all(np.abs(features[:2, 2]) <= np.pi)
    assert abs(features[1, 2]) < 0.1


def test_all_zero_jet_gives_zeros_and_no_nans():
    features = extract_features(np.zeros((1, 200, 4), dtype=np.float32))
    assert np.all(features == 0.0)


def test_extract_features_rejects_wrong_shape():
    with pytest.raises(ValueError, match="momenta must have shape"):
        extract_features(np.zeros((2, 199, 4), dtype=np.float32))


def test_extract_features_chunking_gives_same_result():
    rng = np.random.default_rng(3)
    momenta = rng.normal(size=(7, 200, 4)).astype(np.float32)

    full = extract_features(momenta, chunk_size=100)
    chunked = extract_features(momenta, chunk_size=2)

    assert np.array_equal(full, chunked)


def test_extract_features_rejects_non_positive_chunk_size():
    with pytest.raises(ValueError, match="chunk_size"):
        extract_features(np.zeros((1, 200, 4), dtype=np.float32), chunk_size=0)


def test_scaler_uses_qcd_rows_only():
    rng = np.random.default_rng(0)
    features = rng.normal(size=(8, N_FEATURES)).astype(np.float32)
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    scaler = fit_scaler(features, labels)
    changed = features.copy()
    changed[labels == 1] *= 1000.0
    changed_scaler = fit_scaler(changed, labels)

    qcd = features[labels == 0]
    assert scaler.mean == pytest.approx(qcd.mean(axis=0), abs=1e-5)
    assert scaler.std == pytest.approx(qcd.std(axis=0), abs=1e-5)
    assert changed_scaler.mean == pytest.approx(scaler.mean, abs=1e-7)
    assert changed_scaler.std == pytest.approx(scaler.std, abs=1e-7)


def test_scaler_transform_handles_constant_feature():
    features = np.ones((4, N_FEATURES), dtype=np.float32)
    labels = np.array([0, 0, 0, 0])
    scaler = fit_scaler(features, labels)

    scaled = scaler.transform(features)

    assert scaled.shape == features.shape
    assert scaled.dtype == np.float32
    assert np.isfinite(scaled).all()
    assert np.all(scaled == 0.0)


def test_scaler_requires_qcd_rows():
    with pytest.raises(ValueError, match="No QCD jets found"):
        fit_scaler(np.zeros((2, N_FEATURES)), np.array([1, 1]))
