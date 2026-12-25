# PC-875: Forensic Audit, Repair, and Re-Verification of Exact DGKS Lanczos vs. SCI/CIPSI on the 2D $J_1$-$J_2$ Heisenberg Model

> **Scope & Honesty Notice (`partial result`):**
> Problem **PC-000875** (*Practical quantum computational advantage on scientifically or industrially useful problems*) asks for an end-to-end demonstration on **physical quantum hardware** outperforming the best known classical exact and heuristic algorithms on a scientifically or industrially useful problem. **This submission is purely classical and does NOT solve PC-875 or claim/disprove quantum advantage.** It provides a forensic audit, bug-fixed solver, and independently verified classical benchmark targeting the narrow sub-question highlighted in the PC-875 `settled` notes ([Kirby et al., 2026](https://arxiv.org/abs/2603.03496)): quantifying how computational-basis Selected Configuration Interaction (SCI/CIPSI) behaves relative to exact matrix-free Lanczos — and separating SCI seed bias and PT2 intruder-state failure from intrinsic $S^z$-basis delocalization.

## Summary of Forensic Audit & Repairs

Auditing the original 2D $J_1$-$J_2$ Heisenberg benchmark (`results_original.json`, produced by unreorthogonalized matrix-free Lanczos + Néel-seeded SCI/CIPSI) uncovered **five concrete defects** (fixed in [`submission/solve.cpp`](submission/solve.cpp) and re-run to produce [`submission/results_fixed.json`](submission/results_fixed.json)):

1. **Unreorthogonalized Lanczos stopping only on $E_0$ corrupted $E_1$ and the spectral gap $\Delta = E_1 - E_0$.**
   - The original solver performed three-term Lanczos without reorthogonalization and stopped when $|E_0^{(m)} - E_0^{(m-5)}| < 10^{-11}$, never monitoring $E_1$ or Ritz residuals $|\beta_{m-1} z_{m-1,k}|$.
   - This produced an error of **$+0.013405$ ($+1.8129\%$)** on the $4\times 5$, $J_2 = 0.5$ spectral gap (`0.75284218` vs. true `0.73943671`), $+3.896\times 10^{-4}$ ($+0.0595\%$) on $4\times 6$, $J_2 = 0.5$, $+2.410\times 10^{-4}$ ($+0.0373\%$) on $4\times 5$, $J_2 = 0.6$, and $+1.568\times 10^{-4}$ ($+0.0202\%$) on $4\times 5$, $J_2 = 0.4$, with ground-state residuals up to $6.71\times 10^{-7}$.
   - **Fix:** Two-pass classical Gram-Schmidt (DGKS) full reorthogonalization targeting both $E_0$ and $E_1$, stopping on Ritz residual bounds for both states, computing consistent Rayleigh quotients $e_k = \langle \psi_k|H|\psi_k\rangle$ and optimal residuals $\|H\psi_k - e_k\psi_k\|_2$, and recording exact total spin $\langle S^2\rangle$ on $4\times 4$. Across all 16 cases, achieved `max_ortho_err = 2.69e-17`, `max_residual_e0 = 3.19e-11`, and `max_residual_e1 = 7.09e-10`.

2. **Non-deterministic tie-breaking in SCI determinant selection.**
   - Original selection accumulated external $\langle s_2|H|\psi_V\rangle$ values in `std::unordered_map` and ran `std::partial_sort` on $|\Delta E_a^{(2)}|$ alone, breaking symmetry-degenerate ties by hash-bucket order (dependent on `reserve()`, compiler, and stdlib implementation).
   - **Fix:** Deterministic tie-breaking by ascending bitstring integer key.

3. **Unreported Epstein-Nesbet PT2 intruder states and Néel seed bias.**
   - When seeded solely with checkerboard Néel determinants in the striped phase ($J_2 = 1.0$), $E_{\mathrm{var}}$ lies above low-diagonal striped states, producing positive denominators $E_{\mathrm{var}} - H_{aa} \ge 0$ (`32` intruder states at $4\times 4, J_2=1.0, M=100$; `2` at $4\times 6, J_2=1.0, M=1000$). With deterministic canonical tie-breaking at $4\times 4, J_2=1.0, M=100$, Néel-seeded PT2 suffers a catastrophic intruder blowup (`err_pt2 = +83.558`, `overlap_sq = 2.33e-7`), whereas seeding with the 8 lowest-diagonal determinants eliminates all intruders (`n_intruder = 0`, `err_var = 2.163`, `err_pt2 = 1.317`, `overlap_sq = 0.1166`).
   - Conversely, `lowest_diag` seeding fails badly at $4\times 6, J_2=0.5, M=15{,}000$ (`overlap_sq = 0.0312` vs. Néel `0.3352`) and $4\times 4, J_2=0.6, M=10{,}000$ (`0.7135` vs. `0.9974`), because low-diagonal striped states are poorly aligned with the frustrated ground state.
   - **Fix:** Report both `neel` and `lowest_diag` SCI ladders, track `n_intruder` and `n_clamped` explicitly, and compute exact top-$M$ oracle fidelity bounds (`oracle_overlap_sq = sum of M largest |psi0|^2`) to separate heuristic selection error from basis delocalization.

4. **Unreorthogonalized, uncertified subspace Lanczos and conflated timing.**
   - Original `diag_subspace_lanczos` lacked reorthogonalization, stopped at `max_it = 120` with no residual check, and mixed OpenMP `spmv` with sequential inner ops while reporting cumulative wall time including the exact-oracle overlap dot product.
   - **Fix:** Two-pass DGKS subspace Lanczos with `max_it = 200`, reported `subspace_residual` ($\le 9.96\times 10^{-12}$ across all 164 SCI steps), and separate `step_time_s` / `cum_time_s` excluding exact-oracle overlap computation.

5. **Unflagged odd-wrap PBC frustration on $4\times 5$ and minor bond/arithmetic hygiene.**
   - Periodic $4\times 5$ has odd 5-cycles along $y$, so its nearest-neighbor square lattice is **non-bipartite and frustrated even at $J_2 = 0$** ($E_0/N = -0.66538$ vs. $-0.70178$ on $4\times 4$ and $-0.68969$ on $4\times 6$), breaking the bipartite Marshall sign rule and introducing a domain wall in the Néel seed.
   - **Fix:** Explicitly record both `bipartite_nn` (nearest-neighbor graph only: `true` for $4\times 4$ and $4\times 6$, `false` for $4\times 5$) and `bipartite_full` (full $J_1$-$J_2$ graph: `true` only when $J_2 = 0$ and both $L_x, L_y$ are even), reject periodic lattices with $L_x < 3$ or $L_y < 3$ to prevent duplicate wrap bonds, use unsigned Gosper arithmetic and full splitmix64 avalanche, escape JSON control characters, and output 17-digit IEEE 754 precision.

## Key Verified Results

### Analytic Sanity Checks (`results_fixed.json`)

| Case | $N$ | $\dim_{S^z=0}$ | Computed $E_0$ | Exact $E_0$ | $|E_0 - E_0^{\mathrm{exact}}|$ | Residual $\|r_0\|_2$ | $\langle S^2\rangle$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `2x2_OBC_J1_1_J2_0` (4-spin ring) | 4 | 6 | `-2.0` | `-2.0` | `0` | `2.94e-16` | `9.61e-17` |
| `2x2_OBC_J1_1_J2_1_K4` ($K_4$ graph) | 4 | 6 | `-1.5` | `-1.5` | `4.44e-16` | `4.73e-16` | `-6.34e-17` |
| `4x4_PBC_J1_0_J2_1_2xK44` (two disjoint $K_{4,4}$) | 16 | 12,870 | `-12.0` | `-12.0` | `1.07e-14` | `1.87e-14` | `-1.82e-16` |

### Exact DGKS Lanczos vs. Original Unreorthogonalized Lanczos (16 Cases)

| Lattice | $J_2$ | `bip_nn` | Fixed $E_0$ | Fixed $\Delta = E_1 - E_0$ | $\Delta_{\mathrm{orig}} - \Delta_{\mathrm{fixed}}$ | Rel. % | Orig $\|r\|_2$ | Fixed $\|r_0\|_2$ / $\|r_1\|_2$ | $S/\ln D$ | $\langle S^2\rangle_{0,1}$ |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `4x4` | 0.0 | true | `-11.2284832084` | `0.57859834` | `+3.78e-15` | `0.0000%` | `2.22e-9` | `6.41e-14 / 8.81e-14` | `0.7610` | `(0, 2)` |
| `4x4` | 0.2 | true | `-9.9179830645` | `0.61140077` | `+1.15e-13` | `0.0000%` | `5.60e-8` | `4.26e-14 / 3.27e-13` | `0.7543` | `(0, 2)` |
| `4x4` | 0.4 | true | `-8.8183643632` | `0.71616411` | `+8.46e-8` | `0.0000%` | `4.89e-8` | `2.18e-14 / 2.00e-13` | `0.7424` | `(0, 2)` |
| `4x4` | 0.5 | true | `-8.4579233514` | `0.31893429` | `+6.63e-13` | `0.0000%` | `7.99e-8` | `3.24e-14 / 1.73e-13` | `0.7414` | `(0, 0)` |
| `4x4` | 0.55 | true | `-8.3775130822` | `0.17366373` | `+2.04e-13` | `0.0000%` | `2.63e-7` | `6.38e-14 / 8.56e-13` | `0.7472` | `(0, 0)` |
| `4x4` | 0.6 | true | `-8.4143331522` | `0.10890575` | `-4.84e-14` | `0.0000%` | `2.09e-7` | `6.57e-13 / 3.26e-13` | `0.7617` | `(0, 0)` |
| `4x4` | 0.7 | true | `-9.0217298564` | `0.08584552` | `+7.77e-12` | `0.0000%` | `3.52e-7` | `2.18e-14 / 1.32e-13` | `0.7878` | `(0, 0)` |
| `4x4` | 1.0 | true | `-12.2954902161` | `0.68668327` | `+8.44e-9` | `0.0000%` | `7.48e-8` | `4.38e-14 / 3.77e-13` | `0.7486` | `(0, 0)` |
| `4x5` | 0.0 | false | `-13.3076971802` | `0.69794584` | `+2.44e-9` | `0.0000%` | `9.61e-8` | `3.15e-14 / 6.08e-11` | `0.7408` | — |
| `4x5` | 0.4 | false | `-10.8305377377` | `0.77662893` | **`+1.57e-4`** | `+0.0202%` | `5.50e-7` | `3.76e-14 / 4.46e-11` | `0.7152` | — |
| `4x5` | 0.5 | false | `-10.4402225277` | `0.73943671` | **`+1.34e-2`** | **`+1.8129%`** | `4.66e-7` | `4.76e-14 / 2.72e-11` | `0.6987` | — |
| `4x5` | 0.6 | false | `-10.4392905053` | `0.64665383` | **`+2.41e-4`** | `+0.0373%` | `2.25e-7` | `2.49e-13 / 3.12e-11` | `0.6873` | — |
| `4x5` | 1.0 | false | `-14.6748975784` | `0.65237274` | `+6.96e-11` | `0.0000%` | `7.73e-8` | `8.11e-14 / 8.41e-11` | `0.7577` | — |
| `4x6` | 0.0 | true | `-16.5525137940` | `0.42401128` | `-1.92e-13` | `0.0000%` | `2.75e-7` | `3.19e-11 / 7.09e-10` | `0.7421` | — |
| `4x6` | 0.5 | true | `-12.5405984488` | `0.65529134` | **`+3.90e-4`** | `+0.0595%` | `4.00e-7` | `1.35e-12 / 5.64e-10` | `0.6914` | — |
| `4x6` | 1.0 | true | `-17.7289611124` | `0.45393024` | `+3.65e-8` | `0.0000%` | `6.71e-7` | `2.00e-12 / 2.48e-10` | `0.7427` | — |

On `4x4`, exact $\langle S^2\rangle$ confirms the well-known singlet–triplet first-excitation crossing between $J_2 = 0.4$ (triplet, $S^2 = 2$) and $J_2 = 0.5$ (singlet, $S^2 = 0$). Exact $4\times 4$ energies match published benchmarks (`-11.228483` at $J_2=0$, `-8.457923` at $J_2=0.5$).

### Highlight SCI vs. Exact Top-$M$ Oracle Ceiling ($4\times 6$, $\dim = 2{,}704{,}156$, $M = 15{,}000$)

| $J_2$ | `SCI[neel]` $|\langle\psi|\psi_0\rangle|^2$ | `SCI[neel]` $\Delta E_{\mathrm{var}}$ | `SCI[lowest_diag]` $|\langle\psi|\psi_0\rangle|^2$ | `SCI[lowest_diag]` $\Delta E_{\mathrm{var}}$ | Exact Top-$M$ Oracle Ceiling |
|---:|---:|---:|---:|---:|---:|
| 0.0 | `0.2385` | `0.7781` | `0.2384` | `0.7782` | `0.5414` |
| 0.5 | `0.3352` | `1.1748` | `0.0312` | `1.8239` | `0.7368` |
| 1.0 | `0.1684` | `1.3388` | `0.1290` | `1.3570` | `0.5646` |

Unlike the engineered sparse Hamiltonian in [Kirby et al. (2026)](https://arxiv.org/abs/2603.03496), the 2D $J_1$-$J_2$ Heisenberg ground states have normalized Shannon entropy $S/\ln D \in [0.687, 0.788]$ in the raw $S^z = 0$ basis, imposing a hard basis-delocalization ceiling even on an omniscient top-$M$ subset (`0.541–0.737` at $M = 15{,}000$ on $4\times 6$).

## Limitations (What This Does NOT Show)

- **No quantum hardware execution.** Does not demonstrate or refute practical quantum advantage over classical supercomputers.
- **Narrow classical baseline.** Compares only computational-basis $S^z = 0$ SCI/CIPSI (single-determinant Néel and 8-state `lowest_diag` seeding, without symmetry adaptation, orbital/basis rotation, or multi-reference extrapolation) against exact matrix-free Lanczos on small clusters ($N \le 24$). It does **not** benchmark DMRG/MPS, quantum Monte Carlo (sign-free on bipartite $J_2 = 0$), neural quantum states, coupled-cluster, or symmetry-projected Lanczos.
- **Small system sizes.** $N = 16, 20, 24$ are far below the thermodynamic limit and far below quantum-advantage regimes.

## Repository Contents

- `submission/solve.cpp` — Repaired standalone C++17 (`-O3 -std=c++17 -fopenmp`) benchmark solver.
- `submission/results_fixed.json` — Verified production output (3 analytic sanity checks + 16 instances × dual SCI ladders + oracle bounds).
- `submission/results_original.json` — Unmodified output from the original unrepaired solver for auditable comparison.
- `submission/audit_comparison.json` — Per-case delta table (`original - fixed`) verified independently by `verify.py`.
- `verify.py` / `verify.sh` — Pure Python 3 stdlib (Python 3.6+ compatible, zero external packages) deterministic verifier.
- `check_output.txt` — Captured JSON verdict from `bash verify.sh`.
- `log.md` — Detailed forensic audit and verification log.
- `LICENSE` — Apache-2.0 for code; CC BY 4.0 for text and benchmark data.

## Reproduction

```bash
# 1. Deterministic independent verification (pure Python 3 stdlib, no compiler needed):
bash verify.sh

# 2. Full C++17 rebuild and production rerun (~3 min at 8 OpenMP threads):
g++ -O3 -std=c++17 -fopenmp -march=native submission/solve.cpp -o /tmp/pc875_solve
OMP_NUM_THREADS=8 /tmp/pc875_solve --mode prod --output /tmp/results_fixed_repro.json
```

(Note: floating-point OpenMP parallel-reduction summation order can differ across thread schedules at $\sim 10^{-16}$ relative precision; `verify.py` checks all algebraic, residual, variational, and audit invariants.)

## Verified Sources

1. J. Preskill, *Quantum Computing in the NISQ era and beyond*, Quantum **2**, 79 (2018), https://doi.org/10.22331/q-2018-08-06-79
2. S. Lee, J. Lee, H. Zhai, et al., *Evaluating the evidence for exponential quantum advantage in ground-state quantum chemistry*, Nature Communications **14**, 1952 (2023), https://doi.org/10.1038/s41467-023-37587-6 (preprint: https://arxiv.org/abs/2208.02199)
3. A. Bärligea, B. Poggel, and J. M. Lorenz, *Scalability challenges in variational quantum optimization under stochastic noise*, Phys. Rev. A **112**, 032407 (2025), https://doi.org/10.1103/rgyh-8xw8 (preprint: https://arxiv.org/abs/2503.14696)
4. W. Kirby, B. Pokharel, J. Robledo Moreno, et al., *Observation of Improved Accuracy over Classical Sparse Ground-State Solvers using a Quantum Computer*, https://arxiv.org/abs/2603.03496 (v2, 2026)
5. B. Huron, J. P. Malrieu, and P. Rancurel, *Iterative perturbation calculations of ground and excited state energies from multiconfigurational zeroth-order wavefunctions*, J. Chem. Phys. **58**, 5745–5759 (1973), https://doi.org/10.1063/1.1679199
6. A. A. Holmes, N. M. Tubman, and C. J. Umrigar, *Heat-Bath Configuration Interaction: An Efficient Selected Configuration Interaction Algorithm Inspired by Heat-Bath Sampling*, J. Chem. Theory Comput. **12**, 3674–3680 (2016), https://doi.org/10.1021/acs.jctc.6b00407
7. N. M. Tubman, J. Lee, T. Y. Takeshita, M. Head-Gordon, and K. B. Whaley, *A deterministic alternative to the full configuration interaction quantum Monte Carlo method*, J. Chem. Phys. **145**, 044112 (2016), https://doi.org/10.1063/1.4955109
8. J. W. Daniel, W. B. Gragg, L. Kaufman, and G. W. Stewart, *Reorthogonalization and stable algorithms for updating the Gram-Schmidt QR factorization*, Math. Comp. **30**, 772–795 (1976), https://doi.org/10.1090/S0025-5718-1976-0431641-8
9. E. Dagotto and A. Moreo, *Phase diagram of the frustrated spin-1/2 Heisenberg antiferromagnet in 2 dimensions*, Phys. Rev. Lett. **63**, 2148–2151 (1989), https://doi.org/10.1103/PhysRevLett.63.2148
10. H. J. Schulz and T. A. L. Ziman, *Finite-Size Scaling for the Two-Dimensional Frustrated Quantum Heisenberg Antiferromagnet*, Europhys. Lett. **18**, 355–360 (1992), https://doi.org/10.1209/0295-5075/18/4/013
11. H. J. Schulz, T. A. L. Ziman, and D. Poilblanc, *Magnetic Order and Disorder in the Frustrated Quantum Heisenberg Antiferromagnet in Two Dimensions*, J. Phys. I France **6**, 675–703 (1996), https://doi.org/10.1051/jp1:1996236
12. A. W. Sandvik, *Finite-size scaling of the ground-state parameters of the two-dimensional Heisenberg model*, Phys. Rev. B **56**, 11678–11690 (1997), https://doi.org/10.1103/PhysRevB.56.11678
