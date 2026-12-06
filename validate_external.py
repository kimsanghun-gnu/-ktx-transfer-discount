"""외부 검증(심사의견 R1-2, R2-5 후속 조치): 실제 환승 승차권 발매 자료와 모형 예측을 비교한다.

필요한 자료(정보공개청구로 확보할 동대구 환승 승차권, CSV 1개):
    승차일      YYYY-MM-DD  (KTX 승차일. 요일을 정하는 데 쓴다)
    KTX번호     정수        (서울→동대구 KTX)
    일반열차번호 정수        (동대구→도착역 일반열차)
    도착역      문자열      (12개 목적역 이름, data/timetable.xlsx와 같은 표기)
    할인액(원)  정수        (실제 적용된 환승할인액)
    할인유형    문자열      (선택. 예: 현행, 차등)

절차(논문 부록):
    ① 승차일 기준으로 앞부분(보정 기간)과 뒷부분(검증 기간)을 나눈다(--split 날짜).
    ② 보정 기간 자료로 도착역 비율을 실제 발매 비율로 바꾸고, 조합 선택의 취향 분산 μ를 최대우도로 다시 추정한다.
       희망 출발시각과 소득분위는 관측되지 않으므로 논문과 같은 방식으로 생성한 가상 승객에 대해 적분(평균)한다.
    ③ 검증 기간에 대해 예측과 실제를 비교한다.
         도착역 분포  : 총변동거리 TVD = ½ Σ|예측 비율 − 실제 비율|
         대기시간 분포: Kolmogorov–Smirnov 거리(이용자 가중 예측 누적분포와 실제 누적분포의 최대 차이)
         1인당 할인액 : 상대오차 = 예측 평균 / 실제 평균 − 1
    ④ 시범 운영 자료가 있으면 4주 단위 높이 조정 규칙(식 22)을 실제 할인 총액에 적용한다(height_rule).

현행 이용 비율 p0(잠재 수요 대비 이용자 비율)는 발매 자료로는 관측되지 않으므로 논문 가정(30%)을 그대로 둔다.

실행:
    python validate_external.py --sales data/sales.csv --split 2027-03-01
    python validate_external.py --demo        # 실제 자료 없이 절차 점검: 모형에서 만든 가상 발매 자료(μ=6,000)로 실행
"""
from __future__ import annotations

import argparse
import copy
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

import model as M
from data import load
from rng import DAYS, sample_passengers

N_SIM = 150_000          # μ 추정과 예측에 쓰는 가상 승객 수
SET_EXT = 950001         # 외부 검증용 가상 승객 세트 번호(논문의 다른 세트와 겹치지 않음)
SET_DEMO = 950002        # --demo 가상 발매 자료 생성용


# ---------------------------------------------------------------- 자료 정리
def attach_combos(sales: pd.DataFrame, comb: pd.DataFrame) -> pd.DataFrame:
    """발매 자료를 시간표 조합에 연결해 조합 번호(comb 행 번호)와 대기시간을 붙인다."""
    s = sales.copy()
    s["day"] = pd.to_datetime(s["승차일"]).dt.day_of_week          # 월=0 … 일=6 (rng.DAYS 순서와 같다)
    key = comb.reset_index().rename(columns={"index": "j"})[["j", "day", "KTX번호", "일반열차번호", "station", "w"]]
    s = s.merge(key, left_on=["day", "KTX번호", "일반열차번호", "도착역"], right_on=["day", "KTX번호", "일반열차번호", "station"],
                how="left")
    miss = s["j"].isna().mean()
    if miss > 0:
        print(f"  [주의] 시간표 조합(대기 10~80분)과 연결되지 않은 승차권 {100 * miss:.1f}%는 제외한다.")
    s = s.dropna(subset=["j"]).copy()
    s["j"] = s["j"].astype(int)
    return s


def group_probs(ev: M.Evaluator, mu: float, rate) -> dict[tuple[int, str], tuple[np.ndarray, np.ndarray]]:
    """요일·도착역 집합마다, 가상 승객에 대해 평균한 조합 선택확률(이용자 가중 전 단계)."""
    d_all = M.discount_amount(ev.comb["fare"].to_numpy(), rate)
    out = {}
    for idx, j, gc0 in ev.groups:
        u = -(gc0 - d_all[j][None, :]) / mu
        u -= u.max(axis=1, keepdims=True)
        P = np.exp(u); P /= P.sum(axis=1, keepdims=True)
        key = (int(ev.pax["day"][idx[0]]), str(ev.pax["station"][idx[0]]))
        out[key] = (j, P.mean(axis=0))
    return out


def estimate_mu(ev: M.Evaluator, obs: pd.DataFrame, rate, bounds=(1000.0, 30000.0)) -> tuple[float, float]:
    """관측 승차권의 조합 선택에 대한 최대우도 μ(로그 척도 1차원 탐색)."""
    counts = obs.groupby(["day", "station", "j"]).size()

    def nll(log_mu):
        gp = group_probs(ev, float(np.exp(log_mu)), rate)
        ll = 0.0
        for (d, s), (j, p) in gp.items():
            if (d, s) not in counts.index.droplevel(2):
                continue
            c = counts.loc[(d, s)]
            pj = pd.Series(p, index=j).reindex(c.index).fillna(1e-300).to_numpy()
            ll += (c.to_numpy() * np.log(np.maximum(pj, 1e-300))).sum()
        return -ll

    r = minimize_scalar(nll, bounds=np.log(bounds), method="bounded", options={"xatol": 1e-3})
    return float(np.exp(r.x)), float(-r.fun)


def predict(ev: M.Evaluator, V, theta, rate) -> pd.DataFrame:
    """조합별 기대 이용자 수(이용 확률 × 조합 선택확률)."""
    Q, _, _ = ev.choice(rate)
    pi = M.use_prob(Q, np.array([V[s] for s in ev.pax["station"]]), theta)
    d_all = M.discount_amount(ev.comb["fare"].to_numpy(), rate)
    users = np.zeros(len(ev.comb))
    mu = ev.par["mu"]
    for idx, j, gc0 in ev.groups:
        u = -(gc0 - d_all[j][None, :]) / mu
        u -= u.max(axis=1, keepdims=True)
        P = np.exp(u); P /= P.sum(axis=1, keepdims=True)
        users[j] += pi[idx] @ P
    out = ev.comb[["day", "station", "w", "fare"]].copy()
    out["users"] = users
    out["discount"] = d_all
    return out


# ---------------------------------------------------------------- 비교 지표
def tvd(p: pd.Series, q: pd.Series) -> float:
    idx = p.index.union(q.index)
    return 0.5 * float((p.reindex(idx, fill_value=0) - q.reindex(idx, fill_value=0)).abs().sum())


def ks_weighted(x_pred, w_pred, x_obs) -> float:
    grid = np.unique(np.concatenate([x_pred, x_obs]))
    o = np.argsort(x_pred)
    cdf_p = np.interp(grid, x_pred[o], np.cumsum(w_pred[o]) / w_pred.sum(), left=0, right=1)
    xo = np.sort(x_obs)
    cdf_o = np.searchsorted(xo, grid, side="right") / len(xo)
    return float(np.abs(cdf_p - cdf_o).max())


def height_rule(budgets, B_target, D0, step=(0.85, 1.15), bounds=(0.5, 1.5)):
    """식 (22): 4주마다 λ_k = clip(B*/B_k), D_{k+1} = clip(λ_k D_k, 0.5D0, 1.5D0). budgets: 4주 단위 실제 할인 총액."""
    D = [D0]
    for B in budgets:
        lam = np.clip(B_target / B, *step)
        D.append(float(np.clip(lam * D[-1], bounds[0] * D0, bounds[1] * D0)))
    return D


# ---------------------------------------------------------------- 가상 발매 자료(--demo)
def make_demo_sales(comb, station_share, day_share, t_ref, n_days=56, start="2027-01-04", scale=0.02) -> pd.DataFrame:
    """모형(μ=6,000, 현행 할인)에서 승차권을 추출해 실제 자료 형식으로 만든다. 절차 점검용이며 실제 자료가 아니다."""
    pax = sample_passengers(SET_DEMO, N_SIM, station_share, day_share, t_ref)
    ev = M.Evaluator(comb, pax)
    V, theta, _ = M.calibrate(ev)
    pred = predict(ev, V, theta, M.rate_current(comb["w"].to_numpy()))
    rng = np.random.default_rng(SET_DEMO)
    rows = []
    for day0 in pd.date_range(start, periods=n_days):
        sub = pred[pred["day"] == day0.day_of_week]
        lam = sub["users"].to_numpy() * scale
        n = rng.poisson(lam)
        for j in np.repeat(sub.index.to_numpy(), n):
            c = comb.loc[j]
            rows.append((day0.date().isoformat(), int(c["KTX번호"]), int(c["일반열차번호"]), c["station"],
                         int(pred.loc[j, "discount"]), "현행"))
    return pd.DataFrame(rows, columns=["승차일", "KTX번호", "일반열차번호", "도착역", "할인액(원)", "할인유형"])


# ---------------------------------------------------------------- 실행
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sales", help="발매 자료 CSV")
    ap.add_argument("--split", help="보정/검증 기간을 나누는 승차일(YYYY-MM-DD). 없으면 기간의 중간")
    ap.add_argument("--demo", action="store_true", help="모형에서 만든 가상 발매 자료로 절차를 점검")
    ap.add_argument("--timetable", default="data/timetable.xlsx")
    a = ap.parse_args()

    comb, station_share, day_share, t_ref = load(a.timetable)
    if a.demo:
        sales = make_demo_sales(comb, station_share, day_share, t_ref)
        print(f"[가상 자료] 모형(μ=6,000)에서 추출한 승차권 {len(sales):,}장 — 실제 발매 자료가 아님")
    elif a.sales:
        sales = pd.read_csv(a.sales)
    else:
        ap.error("--sales 또는 --demo 가 필요하다")

    obs = attach_combos(sales, comb)
    split = pd.Timestamp(a.split) if a.split else pd.to_datetime(obs["승차일"]).sort_values().iloc[len(obs) // 2]
    is_cal = pd.to_datetime(obs["승차일"]) < split
    cal, val = obs[is_cal], obs[~is_cal]
    print(f"보정 기간 {is_cal.sum():,}장 / 검증 기간 {(~is_cal).sum():,}장 (기준일 {split.date()})")

    # ② 재보정: 도착역 비율 ← 보정 기간의 실제 발매 비율, μ ← 최대우도
    share_cal = cal["station"].value_counts(normalize=True).to_dict()
    share_cal = {s: share_cal.get(s, 1e-6) for s in station_share}
    rate0 = M.rate_current(comb["w"].to_numpy())
    pax = sample_passengers(SET_EXT, N_SIM, share_cal, day_share, t_ref)
    ev = M.Evaluator(comb, pax)
    mu_hat, ll = estimate_mu(ev, cal, rate0)
    print(f"μ 추정값 {mu_hat:,.0f}원 (논문 가정 6,000원), 로그우도 {ll:,.1f}")
    par = copy.deepcopy(M.BASE); par["mu"] = mu_hat
    ev = M.Evaluator(comb, pax, par)
    V, theta, _ = M.calibrate(ev)
    pred = predict(ev, V, theta, rate0)

    # ③ 검증 기간 비교
    p_station = pred.groupby("station")["users"].sum(); p_station /= p_station.sum()
    o_station = val["station"].value_counts(normalize=True)
    res = {
        "μ 추정값(원)": round(mu_hat),
        "도착역 분포 TVD": round(tvd(p_station, o_station), 4),
        "대기시간 분포 KS 거리": round(ks_weighted(pred["w"].to_numpy(), pred["users"].to_numpy(), val["w"].to_numpy()), 4),
        "예측 평균 대기(분)": round(float((pred["w"] * pred["users"]).sum() / pred["users"].sum()), 2),
        "실제 평균 대기(분)": round(float(val["w"].mean()), 2),
        "예측 1인당 할인액(원)": round(float((pred["discount"] * pred["users"]).sum() / pred["users"].sum()), 2),
        "실제 1인당 할인액(원)": round(float(val["할인액(원)"].mean()), 2),
    }
    res["1인당 할인액 상대오차(%)"] = round(100 * (res["예측 1인당 할인액(원)"] / res["실제 1인당 할인액(원)"] - 1), 2)
    for k, v in res.items():
        print(f"  {k:<22} {v}")

    # ④ 높이 조정 규칙(시범 운영 자료가 있을 때): 검증 기간을 4주 단위로 묶은 실제 할인 총액에 적용
    v = val.assign(t=pd.to_datetime(val["승차일"]))
    blocks = v.groupby(((v["t"] - v["t"].min()).dt.days // 28))["할인액(원)"].sum().to_numpy()
    if len(blocks):
        B_target = blocks.mean()
        print("  4주 단위 높이 조정(식 22, 목표 = 기간 평균):", [round(d, 4) for d in height_rule(blocks, B_target, 0.5158)])

    os.makedirs("results", exist_ok=True)
    out = "results/external_validation_demo.csv" if a.demo else "results/external_validation.csv"
    pd.Series(res).to_csv(out, header=["값"], encoding="utf-8-sig")
    print("→", out)


if __name__ == "__main__":
    main()
