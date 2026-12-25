# PC-875 Forensic Audit and Repair Log

## 1. Initial Inspection & Static Checks
- Inspected problem statement `PC-000875` (*Practical quantum computational advantage on scientifically or industrially useful problems*), noting the grand-challenge hardware requirement and the `settled` note pointing to arXiv:2603.03496 (IBM Heron R3 SKQD vs. off-the-shelf SCI on an engineered sparse 49-qubit Hamiltonian).
- Confirmed no duplicate submission exists on `OpenRSI-Foundation/physics-commons`.
- Compiled original `solve.cpp` (29,763 B) with `-Wall -Wextra -Wpedantic` (zero warnings) and `-fsanitize=address,undefined` on `--mode smoke` (clean exit, zero sanitizer findings).
- Verified Heisenberg matrix elements ($S_u\cdot S_v = S_u^z S_v^z + \frac{1}{2}(S_u^+ S_v^- + S_u^- S_v^+)$) and colexicographical combinadic ranking ($\sum_{j=1}^k \binom{p_j}{j}$).

## 2. Independent Forensic Audit Findings
Built a separate full-reorthogonalization (two-pass DGKS) Lanczos + checked-SCI audit program and validated against analytic benchmarks:
- `2x2` OBC ($J_1=1, J_2=0$, 4-spin ring): exact $E_0 = -2.0$, $\langle S^2\rangle = 0$.
- `2x2` OBC ($J_1=1, J_2=1$, $K_4$): exact $E_0 = -1.5$, $\langle S^2\rangle = 0$.
- `4x4` PBC ($J_1=0, J_2=1$, two disjoint $K_{4,4}$ graphs): exact $E_0 = -12.0$, $\langle S^2\rangle = 0$.

Five defects were identified in the original code/archive:
1. **Unreorthogonalized Lanczos + $E_0$-only stopping criterion:** `run_full_lanczos` stopped on $|E_0^{(m)} - E_0^{(m-5)}| < 10^{-11}$ without reorthogonalizing or monitoring $E_1$/Ritz residuals. Largest gap error: `4x5, J2=0.5`, `+0.01340547` (`+1.8129%`, `0.75284218` vs. `0.73943671`). Also `4x6, J2=0.5`: `+3.896e-4` (`+0.0595%`); `4x5, J2=0.6`: `+2.410e-4` (`+0.0373%`); `4x5, J2=0.4`: `+1.568e-4` (`+0.0202%`). Original $E_0$ residuals reached `6.71e-7`.
2. **Hash-order non-determinism in SCI selection:** `std::partial_sort` broke ties in $|\Delta E_a^{(2)}|$ using `std::unordered_map` bucket iteration order.
3. **Unreported PT2 intruder states & seed bias:** `4x4, J2=1.0, M=100` Néel-seeded SCI had `32` external determinants with $E_{\mathrm{var}} - H_{aa} \ge 0$; under deterministic tie-breaking, this triggered a catastrophic PT2 overshoot (`err_pt2 = +83.558`, `overlap_sq = 2.33e-7`), whereas `lowest_diag` seeding eliminated all intruders (`0`, `err_pt2 = 1.317`, `overlap_sq = 0.1166`). At `4x6, J2=1.0, M=1000`, Néel seeding had `2` intruders (`overlap_sq = 5.93e-4` vs. `lowest_diag` `0.0601`). Conversely, at `4x6, J2=0.5, M=15000`, `lowest_diag` locked into the striped sector and lagged Néel by >10× (`overlap_sq = 0.0312` vs. `0.3352`).
4. **Unreorthogonalized subspace Lanczos & conflated timing:** `diag_subspace_lanczos` lacked reorthogonalization, stopped at 120 iterations without residual check, and reported cumulative time including exact-oracle overlap evaluation.
5. **Unflagged non-bipartite `4x5` PBC + minor hygiene:** `4x5` PBC contains odd 5-cycles along $y$, breaking bipartiteness and Marshall's sign rule even at $J_2 = 0$. Also caught and fixed an initial bipartiteness-helper bug during repair (distinguishing NN vs. NNN bond type instead of comparing $J == J_1$, which wrongly classified `J2 = 1.0` square lattices as non-bipartite NN graphs), then re-ran production end-to-end so `submission/solve.cpp` reproduces `submission/results_fixed.json` directly.

## 3. Repair Verification
- Compiled `submission/solve.cpp` cleanly under `-Wall -Wextra -Wpedantic` (0 warnings) and `-fsanitize=address,undefined` (`--mode smoke`, 0 errors).
- Repeatability check on `--mode smoke` ×2 (4 threads): all non-timing fields matched to max relative difference `2.961e-16` (OpenMP parallel reduction summation rounding).
- Full production rerun (`--mode prod`, 8 OpenMP threads, `168.9s` wall time):
  - All 3 analytic sanity checks passed (`max_sanity_abs_err = 1.07e-14`).
  - All 16 benchmark cases converged for both $E_0$ and $E_1$ (`max_ortho_err = 2.69e-17`, `max_residual_e0 = 3.19e-11`, `max_residual_e1 = 7.09e-10`).
  - All 164 SCI steps (`neel` and `lowest_diag` across all budgets) satisfied variational, fidelity-oracle ceiling, and subspace residual bounds (`max_subspace_residual = 9.96e-12`).
- Pure Python 3 stdlib verification (`verify.sh` tested on Python 3.6.15): byte-identical JSON verdict across two runs (`PASS`).
- Citation audit: every DOI and arXiv ID in `README.md` verified directly against Crossref / arXiv APIs.
- Tamper test suite (8 mutated scratch copies of the archive): see final verification summary; all 8 rejected cleanly by `verify.py`.
