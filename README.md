# QuantumForge · Quantum Mechanics II

Two numerical experiments in Python: distinguish a coherent spin from a statistical mixture, then calculate the energy cost of changing the total spin of two interacting electrons.

## Try it

From a clone with Python 3.10+ in a virtual environment:

```sh
python -m pip install '.[dev]'
python -m quantumforge
python -m pytest -q
```

## 1 · What does one measurement miss?

Prepare either a pure +x spin or an equal incoherent mixture of +z and −z. Both give P(+z) = ½, but P(+x) is 1 and ½ respectively. Try inserting a z measurement and ignoring its result: the pure preparation loses its off-diagonal coherence in the z basis.

For a unit direction n, the projectors are P± = (I ± n·σ)/2, with σ the Pauli matrices. The Born probability is Tr(ρP±). The unconditioned state is the sum of PρP over both outcomes. Rotations use exp(−iθ n·σ/2), θ in radians. All probabilities are ideal predictions, not detector counts.

## 2 · When does the exchange approximation work?

A symmetric double dot has one orbital per site. Each spin can hop between sites with matrix element −t. Two electrons on one site cost U. Both energies use the same units. The code constructs all six two-electron determinants and includes the fermionic sign of each hop.

| U/t | Exact J/t (numerical) | Strong coupling 4t/U |
|---:|---:|---:|
| 1 | 1.56155 | 4.00000 |
| 4 | 0.82843 | 1.00000 |
| 8 | 0.47214 | 0.50000 |
| 32 | 0.12452 | 0.12500 |

The triplet cannot couple to a doubly occupied orbital. The singlet couples to the symmetric doublon with amplitude −2t (up to phase). Diagonalizing this two-state block with diagonal entries 0 and U gives the independent benchmark J = E_triplet − E_singlet = (√(U² + 16t²) − U)/2. Only for U much larger than t does this reduce to 4t²/U.

These are model energies, not measured device parameters. No detuning, higher orbitals or environmental coupling yet.

[Progress and course roadmap](docs/PROJECT_PROGRESS.md) · AI-assisted development · MIT

## 3 · Why does a finite boson matrix fail the canonical commutator?

Run this after installing the package:

```python
from quantumforge import boson
a = boson(5)
print((a @ a.T - a.T @ a).diagonal())
# [1. 1. 1. 1. 1. -5.]
```

The lowering amplitude is √n. At the highest retained occupation N, raising
would leave the basis, so the truncated creation operator returns zero.
Consequently [a,a†] = I − (N+1)|N⟩⟨N|. The trace is zero, as it must
be for any finite matrix commutator. Check top-state occupation before
trusting a truncated calculation.

By contrast, fermion(i) removes one electron with sign (−1) raised to the
number of occupied lower orbitals (L↑, L↓, R↑, R↓). Creation is the
transpose for these real matrices. The canonical anticommutators hold
exactly on all 16 states. Projecting fock_hamiltonian(t,U) onto two electrons
reproduces the independently constructed six-state dimer matrix.
