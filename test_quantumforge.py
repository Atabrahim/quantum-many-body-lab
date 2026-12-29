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


def test_all_fermion_pairs():
    from quantumforge import fermion

    for i in range(4):
        for j in range(4):
            a, b = fermion(i), fermion(j)
            assert_allclose(a @ b + b @ a, 0)
            assert_allclose(a @ b.T + b.T @ a, (i == j) * np.eye(16))


def test_boson_cutoff_boundary():
    from quantumforge import boson

    a = boson(5)
    assert_allclose(a.T @ a, np.diag(np.arange(6)))
    assert_allclose(a @ a.T - a.T @ a, np.diag([1, 1, 1, 1, 1, -5]))


def test_number_conservation_and_projection():
    from quantumforge import fock_hamiltonian

    number = np.diag([i.bit_count() for i in range(16)])
    h = fock_hamiltonian(0.83, 2.7)
    assert_allclose(number @ h, h @ number)
    assert_allclose(h[np.ix_(BASIS, BASIS)], dimer(0.83, 2.7))
