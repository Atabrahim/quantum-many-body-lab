# QuantumForge · Quantum Mechanics II

Numerical experiments in Python: distinguish a coherent spin from a statistical mixture, then calculate the energy cost of changing the total spin of two interacting electrons.

![Exact and mean-field energies and biased charge redistribution](dimer.png)

Left: the unrestricted determinant lowers the energy above U/t = 2 but misses part of the correlation energy. Right: increasing repulsion balances the site populations at fixed bias. Both panels are model calculations; t is the hopping energy.

## Try it

From a clone with Python 3.10+ in a virtual environment:

```sh
python -m pip install '.[dev]'
python -m quantumforge
python -m pytest -q
python -m pip install "matplotlib>=3.7"
python experiments.py
```

With a graphical Matplotlib backend, run `python experiments.py --interactive` to change the right panel’s bias. Reverse its sign to exchange the preferred dot. The left panel stays symmetric.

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

These are model energies, not measured device parameters. The symmetric benchmark excludes detuning; section 6 adds it. Higher orbitals and environmental coupling are omitted.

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

## 4 · Tunneling and symmetry

evolve(t, U, initial, time_over_hbar) diagonalizes the time-independent
Hamiltonian and multiplies each energy component by exp(−i E time/ℏ).
The ket uses BASIS order. Start both electrons on the left. At U=0 the
right-pair probability is sin⁴(t time/ℏ), the product of two independent
transfer probabilities. The zero-spin-projection triplet instead remains
stationary even for positive U, because the two hopping paths cancel.

## 5 · Does breaking spin symmetry recover correlation?

For the symmetric half-filled dimer, hartree_fock(t,U) returns restricted
and unrestricted energies in the input energy unit and the magnitude of
the left-site spin imbalance m (up minus down occupation). Opposite spins
favor opposite sites. Write their spatial overlap as s = √(1−m²).
The determinant energy is −2ts + Us²/2. Restricting both spins to the
same orbital fixes s=1. Minimizing over 0≤s≤1 gives s=1 for U≤2t and
s=2t/U otherwise. This is a closed-form solution, not iterative SCF.

| U/t | Exact E/t | Restricted | Unrestricted | m |
|---:|---:|---:|---:|---:|
| 0 | −2 | −2 | −2 | 0 |
| 2 | −1.23607 | −1 | −1 | 0 |
| 4 | −0.82843 | 0 | −0.5 | 0.86603 |
| 8 | −0.47214 | 2 | −0.25 | 0.96825 |

The unrestricted determinant lowers double occupancy at the cost of spin
symmetry. The exact ground state remains a singlet for t>0. The onset at
U=2t is a mean-field artifact, not a phase transition in the finite dimer.

## 6 · Can a noninteracting pair reproduce an interacting density?

Set the left and right site energies to +b/2 and −b/2. Positive bias b
favors the right site. Call invert_density(1, U, 2) with t as energy unit:

| U/t | Δn = nL − nR | Kohn–Sham bias / t | Correlation bias / t |
|---:|---:|---:|---:|
| 0 | −1.41421 | 2.00000 | 0 |
| 4 | −0.29412 | 0.29735 | −1.11441 |
| 8 | −0.05484 | 0.05486 | −1.72578 |

Repulsion suppresses double occupancy, so the charge becomes more balanced.
The auxiliary noninteracting pair needs a weaker bias to mimic this effect.

Diagonalize the interacting Hamiltonian. Each left (right) doubly occupied
state contributes +2 (−2) times its probability to Δn. For two opposite
spins sharing the lowest orbital of the auxiliary two-site matrix,
Δn = −2bₛ/√(4t²+bₛ²). Hence bₛ = −2tΔn/√(4−Δn²).
The spin-balanced Hartree plus exchange potential is U nᵢ/2 per site,
so the remaining correlation bias is bₛ − b − UΔn/2.

Tests reconstruct the density by independent one-body diagonalization and
check Δn = 2 dE₀/db by central differences. Inversion requires t>0 and
rejects numerically unresolved ground states and near-saturated densities.
This reconstructs a potential from a known exact density; it does not
predict that density independently or reproduce the interacting wavefunction.
