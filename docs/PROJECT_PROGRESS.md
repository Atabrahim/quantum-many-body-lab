# QuantumForge recovery record

Goal: compare exact and approximate treatments of correlated electrons in a two-site model, connecting seven Quantum Mechanics II topics.

Published source and tests: 32684197bb4e45894628e0d7e12050d3c6d0d685. Use the latest main commit containing this record and the matching source/tests.

- Verified locally: chapters 1–3 foundation (spin representations, ideal Stern–Gerlach probabilities, density matrices, rotations and pulse order).
- Verified locally: chapters 4–5 first benchmark (fixed two-fermion sector, exact symmetric Hubbard spectrum and exchange).
- Validation: 10 pytest cases passed, Ruff check and format passed. Installed module executed outside source tree. No experimental validation or CI claim.
- Verified locally: full fermion algebra, truncated boson boundary and number conservation; independent dimer projection. 13 tests passed; Ruff clean.
- Verified: spectral evolution, triplet symmetry, free pair tunneling, closed-form RHF and UHF versus exact energies. 21 tests passed including independent determinant and Fock checks.
- Verified: biased dimer and Kohn–Sham inversion, orbital reconstruction, energy derivatives and ill-conditioning guards. 27 tests passed; Ruff clean.
- Verified: experiments.py, visually checked PNG, identical regenerated SHA-256, slider reversal and zero bias tested headlessly.
- Next: CI and release QA.
- Remaining: final CI and release QA.

Architecture: quantumforge.py contains the NumPy API and runnable experiments; test_quantumforge.py checks analytical limits and invariants. No release yet.
