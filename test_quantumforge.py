import numpy as np
import pytest
from numpy.testing import assert_allclose

from quantumforge import BASIS, dimer, measure, rotation

x, y, z = np.eye(3)
up = np.diag([1, 0])


def test_measurement_erases_coherence():
    p, mixed = measure(up, x)
    assert p == 0.5
    assert_allclose(mixed, np.eye(2) / 2)
    assert measure(mixed, z)[0] == 0.5
    assert measure(up, z)[0] == 1


def test_born_angle():
    for a in np.linspace(0, np.pi, 13):
        assert_allclose(
            measure(up, [np.sin(a), 0, np.cos(a)])[0], np.cos(a / 2) ** 2, atol=1e-14
        )


def test_rotation_covariance():
    r = rotation(y, np.pi / 2)
    assert_allclose(r.conj().T @ r, np.eye(2), atol=1e-14)
    assert_allclose(measure(r @ up @ r.conj().T, x)[0], measure(up, z)[0])
    assert_allclose(rotation(x, 2 * np.pi), -np.eye(2), atol=1e-14)


def test_noncommuting_pulses():
    a, b = rotation(x, np.pi / 2), rotation(y, np.pi / 2)

    def prob(r):
        return measure(r @ up @ r.conj().T, x)[0]

    assert_allclose([prob(a @ b), prob(b @ a)], [1, 0.5])


def test_reject_invalid_states():
    with pytest.raises(ValueError):
        measure(np.diag([1.1, -0.1]), z)
    with pytest.raises(ValueError):
        measure(up, [0, 0, 0])


def test_triplet_decouples():
    triplet = np.array([int(s in (6, 9)) for s in BASIS])
    assert_allclose(dimer(0.7, 3) @ triplet, 0)


@pytest.mark.parametrize("t,U", [(0, 3), (1, 0), (0.7, 4), (1, 100)])
def test_full_spectrum(t, U):
    h = dimer(t, U)
    assert_allclose(h, h.T)
    gap = np.hypot(U, 4 * t)
    assert_allclose(
        np.linalg.eigvalsh(h), [(U - gap) / 2, 0, 0, 0, U, (U + gap) / 2], atol=1e-12
    )
