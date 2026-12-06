"""재현 실행: 조합 생성 → 보정(식 11~12) → 예산 중립 높이 D(식 18) → 몬테카를로 100세트 → 검정·후생 요약.

실행: python run_all.py [평가 세트 수, 기본 100]
결과: results/mc_sets.csv(세트별 결과), results/summary.csv(논문 값과의 대조표)
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq

import model as M
from data import load
from rng import EVAL_SETS, SET_CALIB, SET_VALID, sample_passengers

N_CALIB, N_SET = 150_000, 333_334


def runs_test_p(x):
    s = (x > np.median(x)).astype(int)
    n1, n2 = s.sum(), len(s) - s.sum()
    runs = 1 + np.sum(s[1:] != s[:-1])
    mu = 2 * n1 * n2 / (n1 + n2) + 1
    var = 2 * n1 * n2 * (2 * n1 * n2 - n1 - n2) / ((n1 + n2) ** 2 * (n1 + n2 - 1))
    return 2 * (1 - stats.norm.cdf(abs((runs - mu) / np.sqrt(var))))


def main(n_sets: int = 100):
    os.makedirs("results", exist_ok=True)
    comb, station_share, day_share, t_ref = load()
    w = comb["w"].to_numpy()
    n_cur = int(((w >= 10) & (w <= 50)).sum())

    # 1) 보정: 보정 표본(세트 900001, 15만 명)
    ev_c = M.Evaluator(comb, sample_passengers(SET_CALIB, N_CALIB, station_share, day_share, t_ref))
    V, theta, rbar = M.calibrate(ev_c)
    r0 = M.rate_current(w)
    Q0, E0, _ = ev_c.choice(r0)
    p = M.use_prob(Q0, np.array([V[s] for s in ev_c.pax["station"]]), theta)
    disc_per_user = (p * E0).sum() / p.sum()

    # 2) 예산 중립 높이 D: 보정 표본 브렌트법 → 검증 표본(세트 900002) ±0.0004 재탐색
    shape = M.shape_mix(w, beta=0.5, m=70)
    gap = lambda ev, D: M.evaluate(ev, V, theta, r0, D * shape)["budget_pct"]
    D1 = brentq(lambda D: gap(ev_c, D), 0.3, 0.8, xtol=1e-6)
    ev_v = M.Evaluator(comb, sample_passengers(SET_VALID, N_SET, station_share, day_share, t_ref))
    grid = np.round(np.round(D1, 4) + np.arange(-0.0004, 0.00041, 0.0002), 4)
    gaps = {D: gap(ev_v, D) for D in grid}
    D = min(gaps, key=lambda k: abs(gaps[k]))
    r1 = D * shape

    # 3) 몬테카를로: 평가 세트 1~100, 현행·제안 곡선에 같은 승객(공통난수)
    rows = []
    for r in list(EVAL_SETS)[:n_sets]:
        pax = sample_passengers(r, N_SET, station_share, day_share, t_ref)
        res = M.evaluate(M.Evaluator(comb, pax), V, theta, r0, r1)
        W, dB = M.welfare(res, pax["quint"])
        q = pax["quint"]
        cls = np.where(q <= 2, 0, np.where(q <= 4, 1, 2))
        dcs = [res["dcs"][cls == c].sum() / res["p0"][cls == c].sum() for c in range(3)]
        rows.append(dict(set=r, budget_pct=res["budget_pct"], W_eps0=W[0], W_eps1=W[1], W_eps13=W[1.3], W_eps2=W[2],
                         dcs_low=dcs[0], dcs_mid=dcs[1], dcs_high=dcs[2],
                         gain_share=(res["p0"] * (res["dcs"] > 0)).sum() / res["p0"].sum()))
        print(f"세트 {r:3d}: 예산 차이 {res['budget_pct']:+.4f}%  총 후생 {W[0]:+.3f}원  소득가중(ε=1.3) {W[1.3]:+.3f}원", flush=True)
    mc = pd.DataFrame(rows)
    mc.to_csv("results/mc_sets.csv", index=False)

    # 4) 동등성 검정(TOST ±1%)과 품질 점검
    b = mc["budget_pct"].to_numpy()
    n = len(b)
    m, sd = b.mean(), b.std(ddof=1)
    se = sd / np.sqrt(n)
    t90 = stats.t.ppf(0.95, n - 1)
    lag1 = np.corrcoef(b[:-1], b[1:])[0, 1] if n > 2 else np.nan
    sw = stats.shapiro(b) if n >= 3 else None
    ci95 = lambda x: stats.t.ppf(0.975, n - 1) * np.std(x, ddof=1) / np.sqrt(n)

    summary = [
        ("환승 조합 수(10~80분)", len(comb), "3,819"),
        ("현행 할인 대상 조합(10~50분)", n_cur, "2,733"),
        ("보정 척도 θ(원)", round(theta), "≈38,537"),
        ("이용자 평균 총운임(원)", round(rbar), "44,192"),
        ("현행 이용자 1인당 기대 할인액(원)", round(disc_per_user, 1), "2,142"),
        ("예산 중립 높이 D", D, "0.5158"),
        ("검증 표본 예산 차이(%)", round(gaps[D], 4), "+0.003"),
        ("평가 세트 예산 차이 평균(%)", round(m, 4), "+0.021"),
        ("예산 차이 표준편차(%p)", round(sd, 4), "0.012"),
        ("90% 신뢰구간(%)", f"[{m - t90 * se:.4f}, {m + t90 * se:.4f}]", "[+0.019, +0.023]"),
        ("TOST 통계량 t_L / t_U", f"{(m + 1) / se:.0f} / {(m - 1) / se:.0f}", "837 / −802"),
        ("Shapiro–Wilk W, p", f"{sw.statistic:.3f}, {sw.pvalue:.2f}" if sw else "—", "0.986, 0.38"),
        ("1차 자기상관", round(lag1, 3), "−0.11"),
        ("런 검정 p", round(runs_test_p(b), 2) if n > 2 else "—", "0.69"),
        ("조정 총 후생 ε=0(원/인)", f"{mc.W_eps0.mean():.2f} ± {ci95(mc.W_eps0):.3f}", "+2.96 ± 0.003"),
        ("소득가중 조정 후생 ε=1.3(원/인)", f"{mc.W_eps13.mean():.2f} ± {ci95(mc.W_eps13):.3f}", "+30.56 ± 0.03"),
        ("소비자잉여 변화 저/중/고(원/인)", f"{mc.dcs_low.mean():+.0f} / {mc.dcs_mid.mean():+.0f} / {mc.dcs_high.mean():+.0f}", "+72 / −18 / −112"),
        ("이득 보는 이용자 비율(%)", round(100 * mc.gain_share.mean(), 1), "47.0"),
    ]
    out = pd.DataFrame(summary, columns=["항목", "재현 결과", "논문·7판 보고서"])
    out.to_csv("results/summary.csv", index=False, encoding="utf-8-sig")
    print()
    print(out.to_string(index=False))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100)
