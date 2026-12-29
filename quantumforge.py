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
