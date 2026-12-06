"""승객 모형: 일반화비용(식 7), 할인액 단수 처리(식 8), 조합 선택 로짓(식 9~10), 이용 여부 이항 로짓(식 11),
보정(식 12), 할인곡선(식 13~16), 예산(식 17), 후생(로그섬 소비자잉여)."""
from __future__ import annotations

import math
import numpy as np
from scipy.stats import norm

from data import KTX_FARE

# ---- 기준 모수 ----
VOT_RATIO = np.array([4003, 4003, 5157, 5157, 7138], float)  # 장성만(2019) 저·중·고 → 1·2 / 3·4 / 5분위
VOT_MEAN = 25839 * 0.775                                      # 원/시간
BASE = dict(m_w=1.7, m_sd=0.6, mu=6000.0, c_lin=15.0, mpu60=0.6, p0=0.30, eta=0.8, vot_scale=1.0, vot_gamma=1.0)


def vot(params=BASE) -> np.ndarray:
    """분위별 시간가치(원/시간). gamma는 격차 배수(민감도용)."""
    r = VOT_RATIO ** params["vot_gamma"]
    return VOT_MEAN * params["vot_scale"] * r / r.mean()


def c_curv(params=BASE) -> float:
    """60분째 한계 불편이 mpu60배가 되는 로그 곡률 c (식 6): c/(c + 60 - lin) = mpu60."""
    lin, k = params["c_lin"], params["mpu60"]
    return k * (60 - lin) / (1 - k) if k < 1 else 1e12


def Wp(w, params=BASE):
    lin, c = params["c_lin"], c_curv(params)
    return np.where(w <= lin, w, lin + c * np.log1p((w - lin) / c))


def discount_amount(fare, rate):
    """약관 제8조①: 할인 후 운임의 100원 미만 50원 이하 버림, 초과 올림 (식 8)."""
    x = np.round(fare * (1 - rate) / 100 - 0.5, 9)
    return fare - 100 * np.ceil(x)


# ---- 할인곡선 ----
def rate_current(w):
    return np.where((w >= 10) & (w <= 50), 0.3, 0.0)


def _A(x):
    return 1 / (1 + np.exp(-x))


def shape_U(w, k=0.35):
    """50~70분 로지스틱 감소(기울기 k, 기준 0.35)."""
    g = (_A(k * (60 - w)) - _A(-10 * k)) / (_A(10 * k) - _A(-10 * k))
    return np.where(w <= 50, 1.0, np.where(w <= 70, g, 0.0))


def shape_N(w, m=70.0, w0=12.0):
    sig = (m - w0) / math.sqrt(2 * math.log(20))
    g = np.exp(-(w - m) ** 2 / (2 * sig ** 2))
    return np.maximum(0, (g - 0.05) / 0.95)


def tail_h(w, a=70.0, b=80.0):
    """a분까지 1, b분에서 0이 되는 3차 에르미트 감소(기준 70~80분)."""
    t = np.clip((w - a) / (b - a), 0, 1)
    return 1 - 3 * t ** 2 + 2 * t ** 3


def shape_mix(w, beta=0.5, m=70.0, k=0.35, w0=12.0, h=(70.0, 80.0)):
    return (beta * shape_U(w, k) + (1 - beta) * shape_N(w, m, w0)) * tail_h(w, *h)


# ---- 평가 ----
class Evaluator:
    """승객 집단 하나에 대해 정책(조합별 할인율 벡터)을 평가한다. 난수는 쓰지 않는다."""

    def __init__(self, comb, pax, params=BASE):
        self.comb, self.pax, self.par = comb, pax, params
        v = vot(params)[pax["quint"] - 1] / 60.0  # 원/분
        self.groups = []
        st = pax["station"]
        for (d, s), g in comb.groupby(["day", "station"]):
            idx = np.nonzero((pax["day"] == d) & (st == s))[0]
            if idx.size == 0:
                continue
            j = g.index.to_numpy()
            tj = g["ktx_dep"].to_numpy()
            time_cost = (g["ivt_c"].to_numpy() + params["m_w"] * Wp(g["w"].to_numpy(), params))[None, :] \
                + params["m_sd"] * np.abs(tj[None, :] - pax["t_star"][idx, None])
            gc0 = v[idx, None] * time_cost + g["fare"].to_numpy()[None, :]
            if "extra_cost" in g:
                gc0 = gc0 + g["extra_cost"].to_numpy()[None, :]
            self.groups.append((idx, j, gc0))
        self.n = len(pax["quint"])

    def choice(self, rate):
        """rate: 조합별 할인율. 반환: 로그섬 Q, 기대 할인액, 기대 일반열차 운임(승객별)."""
        mu = self.par["mu"]
        d_all = discount_amount(self.comb["fare"].to_numpy(), rate)
        Q, Ed, Ef = np.empty(self.n), np.empty(self.n), np.empty(self.n)
        for idx, j, gc0 in self.groups:
            u = -(gc0 - d_all[j][None, :]) / mu
            mx = u.max(axis=1, keepdims=True)
            e = np.exp(u - mx)
            s = e.sum(axis=1, keepdims=True)
            P = e / s
            Q[idx] = mu * (np.log(s[:, 0]) + mx[:, 0])
            Ed[idx] = P @ d_all[j]
            Ef[idx] = P @ (self.comb["fare"].to_numpy()[j] - d_all[j])
        return Q, Ed, Ef


def use_prob(Q, V_station, theta):
    return 1 / (1 + np.exp(-(Q - V_station) / theta))


def calibrate(ev: Evaluator, n_iter=3, theta0=40000.0):
    """역별 현행 이용 비율 p0, 이용 확률의 운임 탄력성 eta가 되도록 V_s와 theta를 보정(식 11~12)."""
    par = ev.par
    Q, Ed, Ef = ev.choice(rate_current(ev.comb["w"].to_numpy()))
    st = ev.pax["station"]
    stations = np.unique(st)
    theta = theta0
    V = {}
    for _ in range(n_iter):
        for s in stations:
            q = Q[st == s]
            lo, hi = q.min() - 50 * theta, q.max() + 50 * theta
            for _ in range(100):
                mid = (lo + hi) / 2
                p0 = par["p0"][s] if isinstance(par["p0"], dict) else par["p0"]
                if use_prob(q, mid, theta).mean() > p0:
                    lo = mid
                else:
                    hi = mid
            V[s] = (lo + hi) / 2
        Vs = np.array([V[s] for s in st])
        pi = use_prob(Q, Vs, theta)
        r = KTX_FARE + Ef
        theta = (pi * (1 - pi) * r).sum() / (par["eta"] * pi.sum())
    Vs = np.array([V[s] for s in st])
    pi = use_prob(Q, Vs, theta)
    rbar = (pi * (KTX_FARE + Ef)).sum() / pi.sum()
    return V, theta, rbar


def evaluate(ev: Evaluator, V, theta, rate0, rate1):
    """현행(rate0)과 새 곡선(rate1)을 같은 승객으로 비교(공통난수)."""
    Vs = np.array([V[s] for s in ev.pax["station"]])
    Q0, E0, _ = ev.choice(rate0)
    Q1, E1, _ = ev.choice(rate1)
    p0, p1 = use_prob(Q0, Vs, theta), use_prob(Q1, Vs, theta)
    B0, B1 = (p0 * E0).sum(), (p1 * E1).sum()
    dcs = theta * (np.logaddexp(0, (Q1 - Vs) / theta) - np.logaddexp(0, (Q0 - Vs) / theta))
    return dict(p0=p0, p1=p1, B0=B0, B1=B1, dcs=dcs, users0=p0.sum(), budget_pct=100 * (B1 / B0 - 1))


def quintile_income(sigma=0.40):
    """분위 대표소득: 로그정규(σ) 임금 분포의 분위 평균(상대값)."""
    z = norm.ppf(np.linspace(0, 1, 6))
    return np.array([(norm.cdf(z[k + 1] - sigma) - norm.cdf(z[k] - sigma)) / 0.2 for k in range(5)])


def welfare(res, quint, eps_list=(0, 1, 1.3, 2)):
    ybar = quintile_income()
    dB = (res["B1"] - res["B0"]) / res["users0"]
    out = {}
    for e in eps_list:
        w = (1 / ybar[quint - 1]) ** e
        out[e] = (w * res["dcs"]).sum() / (w * res["p0"]).sum() - dB
    return out, dB
