"""가상 승객 생성용 난수 설계 (6판 보고서 9.3~9.6절, 7판 부록 A의 명세를 코드로 옮긴 것).

- 생성기: NumPy PCG64, 시드 분기: SeedSequence(뿌리 시드, spawn_key=(세트 번호 r, 요소 번호 k))
- 난수를 쓰는 요소는 세 개뿐: 도착역, 희망 출발시각(균등·정규 두 열), 소득분위
- 요일은 난수 없이 KTX 운행 편수 비율대로 최대 나머지법으로 배정
- 이용 여부와 열차 조합 선택은 난수 없이 확률로 계산(조건부 몬테카를로)하므로 여기에는 없음

보고서에 수치로 적혀 있지 않던 세부 사항은 [재현 확인]으로 표시하였다. 이 설정으로 7판의 보정값(θ=38,537원),
높이(D=0.5158), 100세트 결과(예산 차이 평균 +0.021%, t_L=837, t_U=−802)가 그대로 재현된다.
"""
from __future__ import annotations

import numpy as np

ROOT_SEED = 20261023                      # 기본 뿌리 시드
ALT_ROOT_SEEDS = (271828182845904523536,  # 시드 강건성 점검용 68비트 뿌리 시드 2개
                  314159265358979323846)

# 요소 번호 k [재현 확인: 도착역 1, 희망시각 2, 소득분위 3]
K_DEST, K_TIME, K_INCOME = 1, 2, 3

# 세트 번호 r (7판 표 A1)
SET_CALIB = 900001        # 보정 표본 150,000명
SET_VALID = 900002        # 검증 표본 333,334명
SET_SENS_CALIB = 700001   # 민감도 보정 표본
SET_SENS_EVAL = 700002    # 민감도 평가 표본
EVAL_SETS = range(1, 101) # 평가 세트 1~100 (333,334명씩)

DAYS = ("월", "화", "수", "목", "금", "토", "일")  # [재현 확인] 요일 배정 순서
SIGMA_T = 30.0                                     # 희망 출발시각 흩어짐(분)


def stream(r: int, k: int, root: int = ROOT_SEED) -> np.random.Generator:
    """세트 r, 요소 k의 독립 난수열."""
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(root, spawn_key=(r, k))))


def psa_rng(i: int) -> np.random.Generator:
    """확률적 민감도 분석의 i번째 세계(i = 0~199) 모수 추출용 난수열."""
    return np.random.default_rng([ROOT_SEED, 77, i])


def assign_days(M: int, day_share: dict[str, float]) -> np.ndarray:
    """최대 나머지법: 정수 부분을 먼저 배정하고 남는 인원을 나머지가 큰 요일부터 1명씩. 번호순 배정(난수 없음)."""
    share = np.array([day_share[d] for d in DAYS], float)
    share = share / share.sum()
    raw = M * share
    n = np.floor(raw).astype(int)
    rest = M - n.sum()
    order = np.argsort(-(raw - n), kind="stable")
    n[order[:rest]] += 1
    return np.repeat(np.arange(len(DAYS)), n)  # 승객 0..M-1에 요일 번호


def sample_passengers(r: int, M: int, station_share: dict[str, float], day_share: dict[str, float],
                      t_ref: dict[tuple[int, str], np.ndarray], root: int = ROOT_SEED) -> dict[str, np.ndarray]:
    """세트 r의 잠재 승객 M명을 생성한다.

    station_share : 도착역 → 2024년 하차 인원 비율 (역변환 순서는 비율이 큰 역부터 [재현 확인])
    day_share     : 요일 → 동대구 도착 KTX 편수
    t_ref         : (요일 번호, 도착역) → 현행 할인 대상 조합 각각의 KTX 서울 출발시각(분) 목록(조합 수만큼, 중복 포함)
    """
    g_dest, g_time, g_inc = stream(r, K_DEST, root), stream(r, K_TIME, root), stream(r, K_INCOME, root)

    # ① 도착역: 균등난수를 누적 비율 구간에 떨어뜨리는 역변환
    stations = sorted(station_share, key=lambda s: -station_share[s])
    p = np.array([station_share[s] for s in stations], float)
    cum = np.cumsum(p / p.sum())
    u_d = g_dest.random(M)
    dest = np.minimum(np.searchsorted(cum, u_d, side="right"), len(stations) - 1)

    # ② 요일: 난수 없음
    day = assign_days(M, day_share)

    # ③ 희망 출발시각 재료: 같은 열에서 균등 M개, 그다음 표준정규 M개
    u_t = g_time.random(M)
    z = g_time.standard_normal(M)

    # ④ 소득분위: 균등 5범주
    u_q = g_inc.random(M)
    quint = np.floor(5 * u_q).astype(int) + 1

    # ③ 희망 출발시각 = 그 요일·역의 기준시각 중 균등 선택 + 30·Z
    t_star = np.empty(M)
    for d in range(len(DAYS)):
        for si, s in enumerate(stations):
            idx = np.nonzero((day == d) & (dest == si))[0]
            if idx.size == 0:
                continue
            ref = t_ref[(d, s)]
            pick = np.minimum((len(ref) * u_t[idx]).astype(int), len(ref) - 1)
            t_star[idx] = ref[pick] + SIGMA_T * z[idx]

    return {"station": np.array(stations)[dest], "day": day, "quint": quint, "t_star": t_star,
            "u_d": u_d, "u_t": u_t, "z": z, "u_q": u_q}
