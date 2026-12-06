"""입력 자료: 연구용 시간표·운임 엑셀(현행 할인 대상 10~50분 조합 2,733개)에서
요일별 KTX·일반열차 목록을 뽑아 10~80분 환승 조합 3,819개를 다시 만든다."""
from __future__ import annotations

import numpy as np
import pandas as pd

from rng import DAYS

KTX_FARE = 39000


def _minutes(s) -> float:
    p = [float(x) for x in str(s).split(":")]
    return p[0] * 60 + p[1] + (p[2] / 60 if len(p) > 2 else 0.0)


def load(path: str = "data/timetable.xlsx", wmin: float = 10, wmax: float = 80):
    raw = pd.read_excel(path).dropna(subset=["요일"])
    raw["ktx_dep"] = raw["서울출발"].map(_minutes)
    raw["ktx_arr"] = raw["동대구도착"].map(_minutes)
    raw["conv_dep"] = raw["동대구출발"].map(_minutes)
    raw["conv_arr"] = raw["일반열차도착시각"].map(_minutes)
    raw.loc[raw["conv_arr"] < raw["conv_dep"], "conv_arr"] += 1440   # 자정을 넘겨 도착
    raw.loc[raw["ktx_arr"] < raw["ktx_dep"], "ktx_arr"] += 1440

    ktx = raw[["요일", "KTX번호", "ktx_dep", "ktx_arr"]].drop_duplicates()
    conv = raw[["요일", "일반열차번호", "conv_dep", "도착역", "conv_arr", "일반열차기본운임(원)"]].drop_duplicates()
    comb = ktx.merge(conv, on="요일")
    comb["w"] = comb["conv_dep"] - comb["ktx_arr"]
    comb = comb[(comb["w"] >= wmin) & (comb["w"] <= wmax)].copy()
    comb["ivt"] = (comb["ktx_arr"] - comb["ktx_dep"]) + (comb["conv_arr"] - comb["conv_dep"])
    # [재현 확인] 차내시간은 요일·도착역 선택지 집합의 평균에서 뺀 값으로 일반화비용에 들어간다.
    # 조합 선택 확률은 바뀌지 않고 상위 로그섬의 수준만 달라지며, 이렇게 해야 보고서의 보정값이 재현된다.
    comb["ivt_c"] = comb["ivt"] - comb.groupby(["요일", "도착역"])["ivt"].transform("mean")
    comb["fare"] = comb["일반열차기본운임(원)"].astype(float)
    comb["day"] = comb["요일"].map({d: i for i, d in enumerate(DAYS)})
    comb = comb.rename(columns={"도착역": "station"}).reset_index(drop=True)

    station_share = raw.groupby("도착역")["목적지_일반열차하행_하차수요(2024)"].first().to_dict()
    day_share = ktx.groupby("요일").size().to_dict()
    # 희망 출발시각의 기준시각: 그 요일·역의 현행 할인 대상(10~50분) 조합 각각의 KTX 서울 출발시각
    # [재현 확인] 조합마다 하나씩(같은 KTX가 여러 조합에 있으면 그만큼 중복) 둔다.
    cur = comb[(comb["w"] >= 10) & (comb["w"] <= 50)]
    t_ref = {(d, s): np.sort(g["ktx_dep"].to_numpy()) for (d, s), g in cur.groupby(["day", "station"])}
    return comb, station_share, day_share, t_ref


if __name__ == "__main__":
    comb, ss, ds, tr = load()
    w = comb["w"]
    print("조합", len(comb), "| 10~50분", ((w >= 10) & (w <= 50)).sum(), "| 50~70분", ((w > 50) & (w <= 70)).sum(),
          "| 70~80분 미만", ((w > 70) & (w < 80)).sum(), "| 80분", (w == 80).sum())
    print("KTX 편수", ds, "| 하차 인원 합계", sum(ss.values()))
