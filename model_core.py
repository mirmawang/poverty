# -*- coding: utf-8 -*-
"""
서비스용 모델 엔진 (화면 app.py가 이 파일의 함수를 불러 씀)

하는 일
  1. 분석표 A를 읽는다.
  2. 최종 모델(인구 가중 회귀 + LightGBM)을 전체 자료로 학습해
     2025년 자료로 2026년(1년 후)·2028년(3년 후) 상대수급률을 예측한다.
  3. 지역 여건 모델로 '예상 수급률'과 SHAP(원인별 기여)을 계산해
     지역 유형과 사각지대 검토 대상을 만든다.
  4. 지표를 바꿔 넣으면 예측이 어떻게 달라지는지(시뮬레이션) 계산한다.
  5. 시간 순서 검증 성적(모델 성능)을 계산한다.

학습·검증 방법은 train_models.py와 같으며, 그 파일의 함수를 그대로 가져와 쓴다.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb

import train_models as T   # 본 모델 학습 프로그램(같은 폴더)

FEATS_W = T.NUM_WLS + T.CAT          # 가중 회귀 입력
FEATS_L = T.NUM_LGB + T.CAT          # LightGBM 입력
LABEL = {"상대수급률": "올해 상대수급률", T.OLD: "노인비율", T.MIG: "순유입률", T.INCL: "평균총급여(1년 전, 전국 대비)",
         T.BUD: "사회복지예산비율", T.EMP: "고용률", "유형_시": "지역유형: 시", "유형_군": "지역유형: 군"}
TYPE_POLICY = {
    "고령화형": "노인 돌봄(통합돌봄), 기초연금·의료급여 연계, 독거노인 방문 확인",
    "일자리·소득 부족형": "지역 일자리 사업, 자활·근로장려금 안내, 저소득 근로자 지원 연계",
    "인구 유출형": "지방소멸대응기금 사업, 정주 여건 개선, 청년 유입 정책 연계",
    "위험 낮음(예상 ≤ 1.0)": "정기 모니터링",
}


def load(path_a):
    """분석표 A를 읽어 모델용 열(지역유형 더미)을 붙인다."""
    return T.load(path_a)


def forecast(A):
    """전체 자료로 학습한 최종 모델로 2025년 → 2026년(1년 후), 2028년(3년 후)을 예측한다.

    학습 행: 근로소득 1년 전 값이 있는 2017년 이후, 정답(h년 후 값)이 있는 행 전부.
    예측 행: 2025년(마지막 연도) 229개 지역.
    반환: 지역별 예측표, 학습된 모델 묶음(시뮬레이션에 재사용)
    """
    out = A[A["년도"] == 2025][["지역ID", "시도", "시군구", "지역유형", "인구수", "상대수급률",
                                 T.OLD, T.MIG, T.INCL, T.BUD, T.EMP, "유형_시", "유형_군"]].copy()
    models = {}
    for h in (1, 3):
        R = T.make_rows(A, h)
        tr = R[R["년도"] >= 2017].dropna(subset=T.NUM_WLS + ["y"])
        pw, coef = T.fit_wls(tr, FEATS_W)
        pl, mdl = T.fit_lgb(tr, FEATS_L)
        te = R[R["년도"] == 2025].dropna(subset=T.NUM_WLS)
        te = te.set_index("지역ID").loc[out["지역ID"]]
        out[f"{h}년후_가중회귀"] = out["상대수급률"].values + pw(te)
        out[f"{h}년후_LightGBM"] = out["상대수급률"].values + pl(te)
        out[f"{h}년후_예측"] = out[[f"{h}년후_가중회귀", f"{h}년후_LightGBM"]].mean(axis=1)
        out[f"{h}년후_변화"] = out[f"{h}년후_예측"] - out["상대수급률"]
        models[h] = dict(wls=pw, coef=coef, lgb=pl, booster=mdl)
    for h in (1, 3):
        out[f"{h}년후_증가순위"] = out[f"{h}년후_변화"].rank(ascending=False, method="min").astype(int)
    return out.reset_index(drop=True), models


def structure(A):
    """지역 여건 모델(교차적합) → 예상 수급률, 잔차, SHAP, 유형, 사각지대 표시."""
    Sx, shap = T.structural(A)
    types = T.typing(Sx, shap, 2025)
    Sx["의심_둘다"] = (Sx["실제/예상_가중회귀"] < 0.75) & (Sx["실제/예상_LightGBM"] < 0.75)
    rec = Sx[Sx["년도"].between(2023, 2025)].groupby("지역ID")["의심_둘다"].sum().rename("최근3년_의심횟수")
    s25 = Sx[Sx["년도"] == 2025].set_index("지역ID").join(rec)
    s25["사각지대_검토"] = s25["의심_둘다"] & (s25["최근3년_의심횟수"] >= 2)
    shap25 = shap.loc[Sx.index[Sx["년도"] == 2025]].copy()
    shap25.index = Sx.loc[shap25.index, "지역ID"].values
    return Sx, s25.reset_index(), types, shap25


def struct_models(A):
    """시뮬레이션용 '지역 여건 모델'(전체 자료로 학습).

    입력: 노인비율·순유입률·평균총급여(1년 전)·지역유형 (+ LightGBM은 고용률)
    출력: 그 여건이면 상대수급률이 어느 정도여야 하는지(예상 수준)
    예측 모델(1년 후 '변화')과 달리 '수준'을 다루므로, 지표를 바꾸면 결과가 직관적으로 움직인다.
    """
    S = A[A["년도"].between(2017, 2025)].dropna(subset=T.STRUCT_WLS + ["상대수급률"]).copy()
    S["y"] = S["상대수급률"]
    fw = T.STRUCT_WLS + ["유형_시", "유형_군"]
    fl = T.STRUCT_LGB + ["유형_시", "유형_군"]
    pw, _ = T.fit_wls(S, fw)
    m = lgb.LGBMRegressor(**T.LGB_PARAMS).fit(S[fl], S["y"], sample_weight=S["인구수"])
    return dict(wls=pw, lgb=lambda df: m.predict(df[fl]))


def simulate_level(row, sm, changes):
    """한 지역의 여건 지표를 바꿨을 때 '예상 상대수급률'(두 모델 평균)이 어떻게 바뀌는지."""
    cols = [T.OLD, T.MIG, T.INCL, T.EMP, "유형_시", "유형_군"]
    base = pd.DataFrame([row[cols].to_dict()])
    new = base.copy()
    for k, v in changes.items():
        new[k] = v

    def pred(df):
        return float((sm["wls"](df)[0] + sm["lgb"](df)[0]) / 2)
    return pred(base), pred(new)


def simulate(row, models, changes):
    """한 지역의 지표를 바꿔 넣었을 때 1년 후 예측이 어떻게 바뀌는지 계산.

    row     : forecast()가 만든 예측표의 한 행(2025년 값)
    changes : {열 이름: 바꿀 값}
    반환    : (원래 예측, 바꾼 뒤 예측) — 두 모델 평균
    """
    base = pd.DataFrame([row[["상대수급률", T.OLD, T.MIG, T.INCL, T.BUD, T.EMP, "유형_시", "유형_군"]].to_dict()])
    new = base.copy()
    for k, v in changes.items():
        new[k] = v
    m = models[1]

    def pred(df):
        return float(df["상대수급률"].iloc[0] + (m["wls"](df)[0] + m["lgb"](df)[0]) / 2)
    return pred(base), pred(new)


def performance(A):
    """시간 순서 검증 성적(1년 후 6회, 3년 후 5회) — train_models.py와 같은 방식."""
    S1 = T.score(T.rolling_cv(A, 1, range(2020, 2026)), 1)
    S3 = T.score(T.rolling_cv(A, 3, range(2021, 2026)), 3)
    return pd.concat([T.summarize(S1), T.summarize(S3)], ignore_index=True), S1, S3


def national(A):
    """전국 생계급여 수급률(%) 연도별."""
    return A.groupby("년도").apply(lambda d: d["생계수급자"].sum() / d["인구수"].sum() * 100).rename("전국 수급률(%)").reset_index()
