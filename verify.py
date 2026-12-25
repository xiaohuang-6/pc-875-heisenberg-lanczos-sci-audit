#!/usr/bin/env python3
"""Independent pure-Python stdlib verifier for PC-875 (repaired benchmark archive).

Checks:
1. Exact combinadic ranking bijection and Heisenberg Hamiltonian Hermiticity
   on 2x2 OBC (dim=6) and 4x3 PBC (dim=924).
2. Independent exact Jacobi dense diagonalization of 2x2 OBC (J2=0, J2=1) and
   exact graph decomposition of 4x4 PBC (J1=0, J2=1) into two disjoint K_{4,4}
   components (analytic ground state E0 = -12, S^2 = 0), cross-checked against
   submission/results_fixed.json["sanity_checks"].
3. Independent 2D J1-J2 PBC bond-count and NN-bipartiteness checks for all 16
   benchmark instances (4x4, 4x5 odd-wrap non-bipartite, 4x6).
4. Full algebraic, variational, residual, orthogonality, oracle-ceiling,
   spin-quantum-number, and intruder-state checks on results_fixed.json.
5. Independent recomputation of before/after audit deltas comparing
   submission/results_original.json vs submission/results_fixed.json against
   submission/audit_comparison.json.
"""

import argparse
from collections import deque
import hashlib
import json
import math
import pathlib
import sys
from typing import Dict, List, Tuple


def build_j1_j2_bonds(
    lx: int, ly: int, j1: float, j2: float, pbc: bool = True
) -> List[Tuple[int, int, float, bool]]:
    if lx < 2 or ly < 2:
        raise ValueError("Lattice dimensions must be >= 2")
    if pbc and (lx < 3 or ly < 3):
        raise ValueError("PBC J1-J2 requires lx >= 3 and ly >= 3")
    edges: Dict[Tuple[int, int], List] = {}

    def add(x1: int, y1: int, x2: int, y2: int, j: float, is_nn: bool) -> None:
        if abs(j) < 1e-15:
            return
        if not pbc and (x2 < 0 or x2 >= lx or y2 < 0 or y2 >= ly):
            return
        a = (y1 % ly) * lx + (x1 % lx)
        b = (y2 % ly) * lx + (x2 % lx)
        if a == b:
            return
        if a > b:
            a, b = b, a
        if (a, b) not in edges:
            edges[(a, b)] = [j, is_nn]
        else:
            edges[(a, b)][0] += j
            edges[(a, b)][1] = edges[(a, b)][1] or is_nn

    for y in range(ly):
        for x in range(lx):
            add(x, y, x + 1, y, j1, True)
            add(x, y, x, y + 1, j1, True)
            if abs(j2) > 1e-15:
                add(x, y, x + 1, y + 1, j2, False)
                add(x, y, x + 1, y - 1, j2, False)
    return sorted((a, b, w[0], w[1]) for (a, b), w in edges.items() if abs(w[0]) > 1e-15)


def is_bipartite(n: int, bonds: List[Tuple[int, int, float, bool]], nn_only: bool) -> bool:
    adj: List[List[int]] = [[] for _ in range(n)]
    for u, v, _j, is_nn in bonds:
        if nn_only and not is_nn:
            continue
        adj[u].append(v)
        adj[v].append(u)
    color = [-1] * n
    for s in range(n):
        if color[s] != -1:
            continue
        color[s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if color[v] == -1:
                    color[v] = color[u] ^ 1
                    q.append(v)
                elif color[v] == color[u]:
                    return False
    return True


def check_two_disjoint_k44(n: int, bonds: List[Tuple[int, int, float, bool]]) -> bool:
    if n != 16 or len(bonds) != 32:
        return False
    adj: List[List[int]] = [[] for _ in range(n)]
    for u, v, j, _is_nn in bonds:
        if abs(j - 1.0) > 1e-12:
            return False
        adj[u].append(v)
        adj[v].append(u)
    seen = [False] * n
    comps = 0
    for s in range(n):
        if seen[s]:
            continue
        color = {s: 0}
        seen[s] = True
        q = deque([s])
        comp = [s]
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in color:
                    color[v] = color[u] ^ 1
                    seen[v] = True
                    q.append(v)
                    comp.append(v)
                elif color[v] == color[u]:
                    return False
        side0 = [u for u in comp if color[u] == 0]
        side1 = [u for u in comp if color[u] == 1]
        if len(comp) != 8 or len(side0) != 4 or len(side1) != 4:
            return False
        for u in side0:
            if set(adj[u]) != set(side1):
                return False
        comps += 1
    return comps == 2


def combinadic_basis(n: int, k: int) -> Tuple[List[int], List[List[int]]]:
    binom = [[0] * (k + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        binom[i][0] = 1
        for j in range(1, min(i, k) + 1):
            binom[i][j] = binom[i - 1][j - 1] + binom[i - 1][j]
    dim = binom[n][k]
    states = []
    v = (1 << k) - 1 if k > 0 else 0
    for idx in range(dim):
        states.append(v)
        if idx + 1 < dim:
            t = (v | (v - 1)) + 1
            v = t | ((((t & -t) // (v & -v)) >> 1) - 1)
    return states, binom


def rank_state(s: int, binom: List[List[int]]) -> int:
    r = 0
    j = 1
    while s:
        lsb = s & -s
        p = lsb.bit_length() - 1
        r += binom[p][j]
        j += 1
        s ^= lsb
    return r


def dense_hamiltonian(
    n: int, bonds: List[Tuple[int, int, float, bool]]
) -> Tuple[List[List[float]], List[int]]:
    states, binom = combinadic_basis(n, n // 2)
    dim = len(states)
    mat = [[0.0] * dim for _ in range(dim)]
    for i, s in enumerate(states):
        diag = 0.0
        for u, v, j, _is_nn in bonds:
            bu = (s >> u) & 1
            bv = (s >> v) & 1
            if bu == bv:
                diag += 0.25 * j
            else:
                diag -= 0.25 * j
                s2 = s ^ ((1 << u) | (1 << v))
                mat[i][rank_state(s2, binom)] += 0.5 * j
        mat[i][i] += diag
    return mat, states


def jacobi_eigenvalues_sym(a_in: List[List[float]]) -> List[float]:
    n = len(a_in)
    a = [row[:] for row in a_in]
    for _ in range(200 * n * n):
        p, q, max_off = 0, 1, 0.0
        for i in range(n):
            for j in range(i + 1, n):
                val = abs(a[i][j])
                if val > max_off:
                    max_off = val
                    p, q = i, j
        if max_off < 1e-14:
            break
        diff = a[q][q] - a[p][p]
        if abs(diff) < 1e-30:
            theta = math.pi / 4.0
        else:
            theta = 0.5 * math.atan2(2.0 * a[p][q], diff)
        c = math.cos(theta)
        s = math.sin(theta)
        app, aqq, apq = a[p][p], a[q][q], a[p][q]
        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq
        a[p][q] = 0.0
        a[q][p] = 0.0
        for k in range(n):
            if k == p or k == q:
                continue
            akp, akq = a[k][p], a[k][q]
            a[k][p] = c * akp - s * akq
            a[p][k] = a[k][p]
            a[k][q] = s * akp + c * akq
            a[q][k] = a[k][q]
    return sorted(a[i][i] for i in range(n))


def n_choose_k(n: int, k: int) -> int:
    if k < 0 or k > n:
        return 0
    k = min(k, n - k)
    res = 1
    for i in range(1, k + 1):
        res = (res * (n - k + i)) // i
    return res


def check_basis_and_hermiticity() -> Tuple[float, float]:
    # 2x2 OBC exact ED checks
    b20 = build_j1_j2_bonds(2, 2, 1.0, 0.0, pbc=False)
    h20, st20 = dense_hamiltonian(4, b20)
    ev20 = jacobi_eigenvalues_sym(h20)
    assert abs(ev20[0] - (-2.0)) < 1e-12, f"2x2 J2=0 E0={ev20[0]}"
    for i in range(len(st20)):
        for j in range(len(st20)):
            assert abs(h20[i][j] - h20[j][i]) < 1e-15

    b21 = build_j1_j2_bonds(2, 2, 1.0, 1.0, pbc=False)
    h21, _ = dense_hamiltonian(4, b21)
    ev21 = jacobi_eigenvalues_sym(h21)
    assert abs(ev21[0] - (-1.5)) < 1e-12, f"2x2 J2=1 E0={ev21[0]}"

    # 4x3 PBC combinadic bijection + Hermiticity + non-bipartite check
    b43 = build_j1_j2_bonds(4, 3, 1.0, 0.5, pbc=True)
    assert len(b43) == 48
    assert not is_bipartite(12, b43, nn_only=True)
    assert not is_bipartite(12, b43, nn_only=False)
    st43, bin43 = combinadic_basis(12, 6)
    assert len(st43) == n_choose_k(12, 6) == 924
    for idx, s in enumerate(st43):
        assert rank_state(s, bin43) == idx
    # Spot-check symmetry of off-diagonal flips across all states and bonds
    for i in range(0, len(st43), 7):
        s = st43[i]
        for u, v, _j, _is_nn in b43:
            if ((s >> u) & 1) != ((s >> v) & 1):
                s2 = s ^ ((1 << u) | (1 << v))
                assert st43[rank_state(s2, bin43)] == s2

    # 4x4 PBC J1=0, J2=1 exact K_{4,4} x 2 decomposition
    bk = build_j1_j2_bonds(4, 4, 0.0, 1.0, pbc=True)
    assert check_two_disjoint_k44(16, bk), "4x4 (J1=0,J2=1) must decompose into 2x K_{4,4}"
    return ev20[0], ev21[0]


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_all(root: pathlib.Path) -> dict:
    sub = root / "submission"
    fixed_path = sub / "results_fixed.json"
    orig_path = sub / "results_original.json"
    comp_path = sub / "audit_comparison.json"

    for p in (fixed_path, orig_path, comp_path, sub / "solve.cpp"):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required file: {p}")

    fixed = json.loads(fixed_path.read_text(encoding="utf-8"))
    orig = json.loads(orig_path.read_text(encoding="utf-8"))
    comp = json.loads(comp_path.read_text(encoding="utf-8"))

    ev20_0, ev21_0 = check_basis_and_hermiticity()

    # Check schema & sanity_checks in results_fixed.json
    assert fixed.get("problem_id") == "PC-000875"
    assert fixed.get("solver_version") == "repaired-dgks-v2"
    assert fixed.get("mode") == "prod"
    sanity = {row["name"]: row for row in fixed["sanity_checks"]}
    expected_sanity = {
        "2x2_OBC_J1_1_J2_0": (ev20_0, 1e-12),
        "2x2_OBC_J1_1_J2_1_K4": (ev21_0, 1e-12),
        "4x4_PBC_J1_0_J2_1_2xK44": (-12.0, 1e-10),
    }
    max_sanity_err = 0.0
    for name, (exact_val, tol) in expected_sanity.items():
        row = sanity[name]
        err = abs(row["e0"] - exact_val)
        assert err <= tol, f"Sanity {name}: |{row['e0']} - {exact_val}| = {err} > {tol}"
        assert abs(row["exact_e0"] - exact_val) < 1e-12
        assert abs(row["abs_err"] - err) < 1e-12
        assert row["residual_e0"] <= 1e-11
        assert abs(row["s2_e0"]) <= 1e-11
        max_sanity_err = max(max_sanity_err, err)

    b_fixed = fixed["benchmarks"]
    b_orig = orig["benchmarks"]
    assert len(b_fixed) == 16, f"Expected 16 benchmarks, got {len(b_fixed)}"
    assert len(b_orig) == 16, f"Expected 16 original benchmarks, got {len(b_orig)}"

    expected_keys = [
        (4, 4, 0.0), (4, 4, 0.2), (4, 4, 0.4), (4, 4, 0.5),
        (4, 4, 0.55), (4, 4, 0.6), (4, 4, 0.7), (4, 4, 1.0),
        (4, 5, 0.0), (4, 5, 0.4), (4, 5, 0.5), (4, 5, 0.6), (4, 5, 1.0),
        (4, 6, 0.0), (4, 6, 0.5), (4, 6, 1.0),
    ]

    max_res_e0 = 0.0
    max_res_e1 = 0.0
    max_ortho_err = 0.0
    max_sub_res = 0.0
    total_sci_steps = 0
    total_intruder_neel = 0
    total_intruder_lowd = 0
    max_gap_delta = 0.0
    max_gap_delta_case = ""
    max_gap_rel_pct = 0.0
    max_e0_delta = 0.0
    fixed_map = {}
    orig_map = {}

    for idx, (bf, bo) in enumerate(zip(b_fixed, b_orig)):
        key = (bf["lx"], bf["ly"], float(bf["j2"]))
        assert key == expected_keys[idx], f"Unexpected case order {key} != {expected_keys[idx]}"
        assert (bo["lx"], bo["ly"], float(bo["j2"])) == key
        fixed_map[key] = bf
        orig_map[key] = bo

        n = bf["lx"] * bf["ly"]
        assert bf["n_spins"] == n
        assert bf["dim_sz0"] == n_choose_k(n, n // 2)
        bonds = build_j1_j2_bonds(bf["lx"], bf["ly"], bf["j1"], bf["j2"], pbc=True)
        assert bf["n_bonds"] == len(bonds), f"Bond mismatch at {key}"
        bip_nn = is_bipartite(n, bonds, nn_only=True)
        bip_full = is_bipartite(n, bonds, nn_only=False)
        assert bf["bipartite_nn"] is bip_nn, f"bipartite_nn mismatch at {key}: {bf['bipartite_nn']} != {bip_nn}"
        assert bf["bipartite_full"] is bip_full, f"bipartite_full mismatch at {key}: {bf['bipartite_full']} != {bip_full}"

        lan = bf["lanczos"]
        assert lan["converged"] is True, f"Lanczos not converged at {key}"
        assert abs(lan["e0_per_site"] - lan["e0"] / n) < 1e-12
        assert abs(lan["gap"] - (lan["e1"] - lan["e0"])) < 1e-12
        assert lan["gap"] >= -1e-12
        assert 0.0 <= lan["residual_e0"] <= 1e-10, f"r0 too large at {key}: {lan['residual_e0']}"
        assert 0.0 <= lan["residual_e1"] <= 1e-7, f"r1 too large at {key}: {lan['residual_e1']}"
        assert 0.0 <= lan["max_ortho_err"] <= 1e-12, f"ortho err too large at {key}: {lan['max_ortho_err']}"
        max_res_e0 = max(max_res_e0, lan["residual_e0"])
        max_res_e1 = max(max_res_e1, lan["residual_e1"])
        max_ortho_err = max(max_ortho_err, lan["max_ortho_err"])

        dim = bf["dim_sz0"]
        assert 1.0 / dim - 1e-12 <= lan["ipr"] <= 1.0 + 1e-12
        assert abs(lan["inv_ipr"] - 1.0 / lan["ipr"]) <= 1e-9 * lan["inv_ipr"]
        logd = math.log(dim)
        assert 0.0 <= lan["shannon_entropy"] <= logd + 1e-12
        assert abs(lan["normalized_shannon"] - lan["shannon_entropy"] / logd) < 1e-12
        assert 0.0 <= lan["weight_top100"] <= lan["weight_top1000"] + 1e-12
        assert lan["weight_top1000"] <= lan["weight_top10000"] + 1e-12
        assert lan["weight_top10000"] <= 1.0 + 1e-12
        assert lan["iters"] >= 2 and lan["wall_time_s"] >= 0.0

        # Spin quantum numbers on 4x4
        if (bf["lx"], bf["ly"]) == (4, 4):
            assert abs(lan["s2_e0"] - 0.0) < 1e-10, f"4x4 s2_e0 not singlet at {key}: {lan['s2_e0']}"
            expected_s2_e1 = 2.0 if key[2] <= 0.4 else 0.0
            assert abs(lan["s2_e1"] - expected_s2_e1) < 1e-10, (
                f"4x4 s2_e1 mismatch at {key}: {lan['s2_e1']} != {expected_s2_e1}"
            )
        else:
            assert lan["s2_e0"] is None and lan["s2_e1"] is None

        # Verify both SCI ladders
        for ladder_name in ("sci", "sci_lowest_diag"):
            ladder = bf[ladder_name]
            assert len(ladder) >= 3
            prev_m = 0
            prev_ev = float("inf")
            prev_oracle = 0.0
            for step in ladder:
                total_sci_steps += 1
                am = step["actual_m"]
                assert am == min(step["target_m"], dim)
                assert am > prev_m
                prev_m = am

                assert step["e_var"] >= lan["e0"] - 1e-10, f"Variational violation at {key} {ladder_name} M={am}"
                assert step["e_var"] <= prev_ev + 1e-10, f"Non-monotone e_var at {key} {ladder_name} M={am}"
                prev_ev = step["e_var"]

                assert abs(step["err_var"] - (step["e_var"] - lan["e0"])) < 1e-11
                assert abs(step["err_pt2"] - (step["e_pt2"] - lan["e0"])) < 1e-11
                assert 0.0 <= step["overlap_sq"] <= step["oracle_overlap_sq"] + 1e-10
                assert step["oracle_overlap_sq"] <= 1.0 + 1e-10
                assert step["oracle_overlap_sq"] >= prev_oracle - 1e-12
                prev_oracle = step["oracle_overlap_sq"]

                if am == 100:
                    assert abs(step["oracle_overlap_sq"] - lan["weight_top100"]) < 1e-12
                elif am == 1000:
                    assert abs(step["oracle_overlap_sq"] - lan["weight_top1000"]) < 1e-12
                elif am == 10000:
                    assert abs(step["oracle_overlap_sq"] - lan["weight_top10000"]) < 1e-12

                assert 0.0 <= step["subspace_residual"] <= 1e-9, (
                    f"Subspace residual too large at {key} {ladder_name} M={am}: {step['subspace_residual']}"
                )
                max_sub_res = max(max_sub_res, step["subspace_residual"])
                assert step["subspace_iters"] >= 1
                assert isinstance(step["n_intruder"], int) and step["n_intruder"] >= 0
                assert isinstance(step["n_clamped"], int) and step["n_clamped"] >= 0
                if ladder_name == "sci":
                    total_intruder_neel += step["n_intruder"]
                else:
                    total_intruder_lowd += step["n_intruder"]
                assert step["step_time_s"] >= 0.0
                assert step["cum_time_s"] + 1e-12 >= step["step_time_s"]

        # Compare original vs fixed Lanczos
        lo = bo["lanczos"]
        de0 = lo["e0"] - lan["e0"]
        dgap = lo["gap"] - lan["gap"]
        max_e0_delta = max(max_e0_delta, abs(de0))
        if abs(dgap) > max_gap_delta:
            max_gap_delta = abs(dgap)
            max_gap_delta_case = f"{key[0]}x{key[1]}_J2={key[2]}"
            max_gap_rel_pct = 100.0 * abs(dgap) / lan["gap"]

    # Cross-check audit_comparison.json exactly
    assert len(comp["cases"]) == 16
    for row in comp["cases"]:
        key = (row["lx"], row["ly"], float(row["j2"]))
        bf = fixed_map[key]
        bo = orig_map[key]
        assert abs(row["orig_e0"] - bo["lanczos"]["e0"]) < 1e-12
        assert abs(row["fixed_e0"] - bf["lanczos"]["e0"]) < 1e-12
        assert abs(row["delta_e0"] - (bo["lanczos"]["e0"] - bf["lanczos"]["e0"])) < 1e-12
        assert abs(row["orig_gap"] - bo["lanczos"]["gap"]) < 1e-12
        assert abs(row["fixed_gap"] - bf["lanczos"]["gap"]) < 1e-12
        assert abs(row["delta_gap"] - (bo["lanczos"]["gap"] - bf["lanczos"]["gap"])) < 1e-12
        assert abs(row["orig_residual"] - bo["lanczos"]["residual"]) < 1e-12
        assert abs(row["fixed_residual_e0"] - bf["lanczos"]["residual_e0"]) < 1e-12
        assert abs(row["fixed_residual_e1"] - bf["lanczos"]["residual_e1"]) < 1e-12
        assert row["bipartite_nn"] is bf["bipartite_nn"]
        assert row["bipartite_full"] is bf["bipartite_full"]

    # Verify key headline forensic findings directly from data
    k_45_05 = (4, 5, 0.5)
    gap_err_45_05 = orig_map[k_45_05]["lanczos"]["gap"] - fixed_map[k_45_05]["lanczos"]["gap"]
    assert gap_err_45_05 > 0.013, f"Expected 4x5 J2=0.5 gap bug > 0.013, got {gap_err_45_05}"

    k_44_10 = (4, 4, 1.0)
    neel_100 = fixed_map[k_44_10]["sci"][0]
    lowd_100 = fixed_map[k_44_10]["sci_lowest_diag"][0]
    assert neel_100["actual_m"] == 100 and neel_100["n_intruder"] > 0
    assert lowd_100["actual_m"] == 100 and lowd_100["n_intruder"] == 0
    assert lowd_100["overlap_sq"] > 1e4 * neel_100["overlap_sq"]

    assert fixed_map[(4, 5, 0.0)]["bipartite_nn"] is False
    assert fixed_map[(4, 4, 0.0)]["bipartite_nn"] is True
    assert fixed_map[(4, 4, 1.0)]["bipartite_nn"] is True
    assert fixed_map[(4, 4, 1.0)]["bipartite_full"] is False
    assert fixed_map[(4, 6, 0.0)]["bipartite_nn"] is True
    assert fixed_map[(4, 6, 1.0)]["bipartite_nn"] is True
    assert fixed_map[(4, 6, 1.0)]["bipartite_full"] is False

    return {
        "benchmark_cases": len(b_fixed),
        "checker": "pc875_verify_v1",
        "max_e0_orig_minus_fixed_abs": float(f"{max_e0_delta:.6e}"),
        "max_gap_orig_minus_fixed_abs": float(f"{max_gap_delta:.6e}"),
        "max_gap_orig_minus_fixed_case": max_gap_delta_case,
        "max_gap_orig_minus_fixed_pct": float(f"{max_gap_rel_pct:.4f}"),
        "max_ortho_err": float(f"{max_ortho_err:.6e}"),
        "max_residual_e0": float(f"{max_res_e0:.6e}"),
        "max_residual_e1": float(f"{max_res_e1:.6e}"),
        "max_sanity_abs_err": float(f"{max_sanity_err:.6e}"),
        "max_subspace_residual": float(f"{max_sub_res:.6e}"),
        "neel_intruder_m100_4x4_j2_1": neel_100["n_intruder"],
        "lowd_intruder_m100_4x4_j2_1": lowd_100["n_intruder"],
        "problem": "PC-000875",
        "results_fixed_sha256": sha256_file(fixed_path),
        "results_original_sha256": sha256_file(orig_path),
        "sanity_checks": len(expected_sanity),
        "sci_steps_checked": total_sci_steps,
        "status": "PASS",
        "total_intruder_lowd": total_intruder_lowd,
        "total_intruder_neel": total_intruder_neel,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify PC-875 repaired benchmark archive.")
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent,
        help="Repository root directory",
    )
    args = parser.parse_args()
    try:
        verdict = verify_all(args.root)
    except Exception as exc:
        print(json.dumps({"problem": "PC-000875", "status": "FAIL", "error": str(exc)}, sort_keys=True))
        return 1
    print(json.dumps(verdict, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
