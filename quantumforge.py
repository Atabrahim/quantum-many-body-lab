"""QuantumForge: spin measurements and a two-electron double dot."""

from itertools import combinations

import numpy as np

PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


def spin_axis(direction):
    """Return n·sigma, twice the spin along n in units of hbar."""
    vector = np.asarray(direction, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all() or not np.any(vector):
        raise ValueError("Expected a finite nonzero 3-vector")
    vector = vector / np.max(abs(vector))
    return np.einsum("i,ijk->jk", vector / np.linalg.norm(vector), PAULI)


def measure(rho, direction):
    """Return P(+) and the density matrix after discarding the outcome."""
    rho = np.asarray(rho, dtype=complex)
    if (
        rho.shape != (2, 2)
        or not np.isfinite(rho).all()
        or not np.allclose(rho, rho.conj().T, rtol=0, atol=1e-12)
        or abs(np.trace(rho) - 1) > 1e-12
        or np.linalg.eigvalsh(rho)[0] < -1e-12
    ):
        raise ValueError("Expected a Hermitian positive unit-trace spin state")
    plus = (np.eye(2) + spin_axis(direction)) / 2
    minus = np.eye(2) - plus
    probability = np.trace(plus @ rho).real
    return float(np.clip(probability, 0, 1)), plus @ rho @ plus + minus @ rho @ minus


def rotation(direction, angle_rad):
    """Active spin-1/2 rotation in radians."""
    if not np.isfinite(angle_rad):
        raise ValueError("Angle must be finite")
    return np.cos(angle_rad / 2) * np.eye(2) - 1j * np.sin(angle_rad / 2) * spin_axis(
        direction
    )


# Bits from low to high: left up, left down, right up, right down.
BASIS = tuple((1 << i) | (1 << j) for i, j in combinations(range(4), 2))


def dimer(t, U):
    """Symmetric Hubbard Hamiltonian; hopping t and repulsion U in one energy unit."""
    if not np.isfinite([t, U]).all() or t < 0 or U < 0:
        raise ValueError("Expected finite nonnegative energies")
    matrix = np.zeros((6, 6))
    for col, state in enumerate(BASIS):
        if state in (0b0011, 0b1100):
            matrix[col, col] = U
        for source in range(4):
            target = source ^ 2
            if not state & (1 << source) or state & (1 << target):
                continue
            # Anticommuting through occupied intermediate orbitals changes sign.
            intermediate = min(source, target) + 1
            sign = -1 if state & (1 << intermediate) else 1
            final = state ^ (1 << source) ^ (1 << target)
            matrix[BASIS.index(final), col] = -t * sign
    return matrix


def fermion(mode):
    """Annihilation matrix on all 16 occupation states of the double dot."""
    if type(mode) is not int or not 0 <= mode < 4:
        raise ValueError("Choose orbital 0, 1, 2 or 3")
    result = np.zeros((16, 16))
    bit = 1 << mode
    for state in range(16):
        if state & bit:
            preceding = (state & (bit - 1)).bit_count()
            result[state ^ bit, state] = (-1) ** preceding
    return result


def boson(max_occupation):
    """Single-mode lowering matrix on |0> through |max_occupation>."""
    if type(max_occupation) is not int or max_occupation < 1:
        raise ValueError("Expected a positive integer cutoff")
    return np.diag(np.sqrt(np.arange(1, max_occupation + 1)), 1)


def fock_hamiltonian(t, U):
    """Double-dot Hamiltonian before restricting electron number; common energy units."""
    if not np.isfinite([t, U]).all() or t < 0 or U < 0:
        raise ValueError("Expected finite nonnegative energies")
    c = [fermion(i) for i in range(4)]
    n = [op.T @ op for op in c]
    hop = c[0].T @ c[2] + c[1].T @ c[3]
    return -t * (hop + hop.T) + U * (n[0] @ n[1] + n[2] @ n[3])


if __name__ == "__main__":
    for name, state in [
        ("coherent +x", np.ones((2, 2)) / 2),
        ("unpolarized", np.eye(2) / 2),
    ]:
        print(
            name,
            "P(+z), P(+x):",
            measure(state, [0, 0, 1])[0],
            measure(state, [1, 0, 0])[0],
        )
    print("U/t    J/t    4t/U")
    for ratio in [1, 4, 8, 16, 32]:
        energies = np.linalg.eigvalsh(dimer(1, ratio))
        print(f"{ratio:3} {energies[1] - energies[0]:8.5f} {4 / ratio:8.5f}")


def evolve(t, U, initial, time_over_hbar):
    """Propagate a normalized six-component ket; time/hbar in inverse energy."""
    ket = np.asarray(initial, dtype=complex)
    if ket.shape != (6,) or not np.isclose(np.linalg.norm(ket), 1, rtol=0, atol=1e-12):
        raise ValueError("Expected a normalized two-electron state")
    if not np.isfinite(time_over_hbar):
        raise ValueError("Time must be finite")
    energies, vectors = np.linalg.eigh(dimer(t, U))
    return vectors @ (np.exp(-1j * energies * time_over_hbar) * (vectors.T @ ket))


def hartree_fock(t, U):
    """Symmetric half-filled dimer: RHF energy, UHF energy and |local spin imbalance|."""
    if not np.isfinite([t, U]).all() or t <= 0 or U < 0:
        raise ValueError("Require positive hopping and nonnegative repulsion")
    restricted = -2 * t + U / 2
    if U / 2 <= t:
        return restricted, restricted, 0.0
    overlap = t / (U / 2)
    return restricted, -t * overlap, np.sqrt((1 - overlap) * (1 + overlap))


def biased_dimer(t, U, bias):
    """Add left/right site energies +bias/2 and -bias/2 in hopping units or common energy units."""
    if not np.isfinite(bias):
        raise ValueError("Bias must be finite")
    h = dimer(t, U)
    h[BASIS.index(3), BASIS.index(3)] += bias
    h[BASIS.index(12), BASIS.index(12)] -= bias
    return h


def invert_density(t, U, bias):
    """Return nL-nR, KS bias and correlation bias for a two-electron singlet."""
    if t <= 0:
        raise ValueError("Inversion requires positive hopping")
    energies, states = np.linalg.eigh(biased_dimer(t, U, bias))
    if energies[1] - energies[0] <= 64 * np.finfo(float).eps * max(abs(energies)):
        raise ValueError("Ground state is not numerically resolved")
    weights = states[:, 0] ** 2
    delta = 2 * (weights[BASIS.index(3)] - weights[BASIS.index(12)])
    if 2 - abs(delta) < 1e-10:
        raise ValueError("Nearly saturated density: inversion is ill-conditioned")
    ks = -2 * t * delta / np.sqrt(4 - delta**2)
    return float(delta), float(ks), float(ks - bias - U * delta / 2)
