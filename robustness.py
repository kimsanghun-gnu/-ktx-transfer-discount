"""추가 강건성 분석(심사의견 R1-4, R1-5, R1-6, R1-7 후속 조치).

각 경우마다 (필요하면) 모형을 다시 보정하고, 두 가지를 계산한다.
  ① 곡선 고정: 기준 곡선(β=0.5, m=70, D=0.5158)을 그대로 쓸 때의 예산 차이와 조정 후생
  ② 높이 재산정: 그 경우에서 예산 중립 높이 D*를 다시 풀었을 때의 조정 후생
평가는 평가 세트 1~5(세트당 333,334명) 평균, 보정과 D* 탐색은 보정 표본(150,000명)에서 한다.

실행: python robustness.py   → results/robustness.csv, results/route_profile.csv
"""
from __future__ import annotations

import copy
import os

import numpy as np
import pandas as pd
from scipy.optimize import brentq

import model as M
from data import load
from rng import SET_CALIB, sample_passengers

D_BASE = 0.5158
EVAL = range(1, 6)
N_CALIB, N_SET = 150_000, 333_334


def path_size_cost(comb, beta_ps, mu):
    """경로 크기 보정 로짓(Ben-Akiva & Bierlaire, 1999): u_j += β_PS·ln PS_j  →  비용에 −μ·β_PS·ln PS_j."""
    c = comb.copy()
    t_k = c["ktx_arr"] - c["ktx_dep"]
    t_g = c["conv_arr"] - c["conv_dep"]
    n_k = c.groupby(["day", "station", "KTX번호"])["w"].transform("size")
    n_g = c.groupby(["day", "station", "일반열차번호"])["w"].transform("size")
    ps = (t_k / c["ivt"]) / n_k + (t_g / c["ivt"]) / n_g
    c["extra_cost"] = -mu * beta_ps * np.log(ps)
    return c


def seat_constraint(comb, share, seed=20261206):
    """좌석 제약 가정 시나리오: 대기 50분 초과 조합 중 share 비율을 매진으로 보고 선택지에서 뺀다."""
    rng = np.random.default_rng(seed)
    long = comb.index[comb["w"] > 50].to_numpy()
    drop = rng.choice(long, size=int(round(share * len(long))), replace=False)
    return comb.drop(index=drop).reset_index(drop=True)


def run_case(name, comb, station_share, day_share, t_ref, params=M.BASE, shape_kw=None, recalibrate=True):
    shape_kw = shape_kw or {}
    w = comb["w"].to_numpy()
    r0 = M.rate_current(w)
    shape = M.shape_mix(w, **{"beta": 0.5, "m": 70.0, **shape_kw})
    ev_c = M.Evaluator(comb, sample_passengers(SET_CALIB, N_CALIB, station_share, day_share, t_ref), params)
    V, theta, rbar = M.calibrate(ev_c)
    gap = lambda D: M.evaluate(ev_c, V, theta, r0, D * shape)["budget_pct"]
    D_star = brentq(gap, 0.2, 1.2, xtol=1e-5)
    out = {"case": name, "theta": theta}
    acc = {k: [] for k in ("bud", "W0", "W13", "W0s", "W13s", "low", "high")}
    for r in EVAL:
        pax = sample_passengers(r, N_SET, station_share, day_share, t_ref)
        ev = M.Evaluator(comb, pax, params)
        q = pax["quint"]
        for D, tag in ((D_BASE, ""), (D_star, "s")):
            res = M.evaluate(ev, V, theta, r0, D * shape)
            W, _ = M.welfare(res, q, eps_list=(0, 1.3))
            acc["W0" + tag].append(W[0]); acc["W13" + tag].append(W[1.3])
            if tag == "":
                acc["bud"].append(res["budget_pct"])
            else:
                lo, hi = q <= 2, q == 5
                acc["low"].append(res["dcs"][lo].sum() / res["p0"][lo].sum())
                acc["high"].append(res["dcs"][hi].sum() / res["p0"][hi].sum())
    out.update({"budget_pct_fixedD": np.mean(acc["bud"]), "W0_fixedD": np.mean(acc["W0"]), "W13_fixedD": np.mean(acc["W13"]),
                "D_star": D_star, "W0_Dstar": np.mean(acc["W0s"]), "W13_Dstar": np.mean(acc["W13s"]),
                "dcs_low_Dstar": np.mean(acc["low"]), "dcs_high_Dstar": np.mean(acc["high"])})
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}, flush=True)
    return out


def main():
    os.makedirs("results", exist_ok=True)
    comb, ss, ds, tr = load()
    rows = [run_case("기준", comb, ss, ds, tr)]

    # (1) 대안 도착역 분포 [R1-4]
    uniform = {s: 1.0 for s in ss}
    busan_half = {s: (v * 0.5 if s == "부산" else v) for s, v in ss.items()}
    damped = {s: np.sqrt(v) for s, v in ss.items()}
    rows += [run_case("도착역: 12개 역 균등", comb, uniform, ds, tr),
             run_case("도착역: 부산 비중 50% 하향", comb, busan_half, ds, tr),
             run_case("도착역: 하차 인원의 제곱근 비례", comb, damped, ds, tr)]

    # (2) 역별 현행 이용률 차등 [R1-6]
    p_a = {s: (0.15 if s == "부산" else 0.30) for s in ss}
    top3 = sorted(ss, key=lambda s: -ss[s])[:3]
    p_b = {s: (0.20 if s in top3 else 0.40) for s in ss}
    rows += [run_case("이용률: 부산 15%, 기타 30%", comb, ss, ds, tr, params={**M.BASE, "p0": p_a}),
             run_case("이용률: 상위 3개 역 20%, 기타 40%", comb, ss, ds, tr, params={**M.BASE, "p0": p_b})]

    # (3) 경로 크기 보정 로짓 [R1-6]
    for b in (0.5, 1.0):
        rows.append(run_case(f"경로 크기 보정 로짓 β_PS={b}", path_size_cost(comb, b, M.BASE["mu"]), ss, ds, tr))

    # (4) 할인함수 세부 모수 [R1-5] (수요 가정은 같으므로 보정값 동일, D*만 다시 산정)
    for name, kw in [("로지스틱 기울기 0.20", {"k": 0.20}), ("로지스틱 기울기 0.50", {"k": 0.50}),
                     ("감소 구간 65~80분", {"h": (65.0, 80.0)}), ("감소 구간 75~80분", {"h": (75.0, 80.0)}),
                     ("N의 0점 8분", {"w0": 8.0}), ("N의 0점 15분", {"w0": 15.0})]:
        rows.append(run_case("곡선: " + name, comb, ss, ds, tr, shape_kw=kw))

    # (5) 좌석 제약 가정 시나리오 [R1-7]
    for sh in (0.2, 0.4):
        c2 = seat_constraint(comb, sh)
        rows.append(run_case(f"좌석: 50분 초과 조합 {int(sh * 100)}% 매진", c2, ss, ds, tr))

    pd.DataFrame(rows).to_csv("results/robustness.csv", index=False, encoding="utf-8-sig")
    route_profile(comb, ss, ds, tr)


def route_profile(comb, ss, ds, tr):
    """분석 노선과 모형 이용자의 특성(역별) [R2-2]. 평가 세트 1, 현행 제도 기준."""
    ev_c = M.Evaluator(comb, sample_passengers(SET_CALIB, N_CALIB, ss, ds, tr))
    V, theta, _ = M.calibrate(ev_c)
    pax = sample_passengers(1, N_SET, ss, ds, tr)
    ev = M.Evaluator(comb, pax)
    w = comb["w"].to_numpy()
    Q0, E0, _ = ev.choice(M.rate_current(w))
    p = M.use_prob(Q0, np.array([V[s] for s in pax["station"]]), theta)
    # 기대 대기시간
    mu = M.BASE["mu"]
    d_all = M.discount_amount(comb["fare"].to_numpy(), M.rate_current(w))
    Ew = np.empty(len(p))
    for idx, j, gc0 in ev.groups:
        u = -(gc0 - d_all[j][None, :]) / mu
        e = np.exp(u - u.max(axis=1, keepdims=True)); P = e / e.sum(axis=1, keepdims=True)
        Ew[idx] = P @ w[j]
    rows = []
    tot_users = p.sum()
    for s in sorted(ss, key=lambda s: -ss[s]):
        c = comb[comb["station"] == s]
        m = pax["station"] == s
        rows.append({"도착역": s, "2024 하차 인원": int(ss[s]), "주간 조합 수": len(c),
                     "50분 초과 조합 비율(%)": round(100 * (c["w"] > 50).mean(), 1),
                     "일반열차 운임(원)": int(c["fare"].median()), "평균 차내시간(분)": round(c["ivt"].mean(), 1),
                     "현행 이용자 비중(%)": round(100 * p[m].sum() / tot_users, 1),
                     "이용자 평균 대기(분)": round((p[m] * Ew[m]).sum() / p[m].sum(), 1),
                     "이용자 중 5분위 비율(%)": round(100 * p[m & (pax["quint"] == 5)].sum() / p[m].sum(), 1)})
    pd.DataFrame(rows).to_csv("results/route_profile.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
