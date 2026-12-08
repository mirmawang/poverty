# -*- coding: utf-8 -*-
"""
====================================================================================
 지역 빈곤 위험 예측 및 복지 사각지대 탐지 — 본 모델 학습·검증 프로그램
====================================================================================

[이 프로그램이 하는 일]
  연구계획의 3단계를 그대로 따라갑니다.

  1단계  지역 빈곤 변화 예측
         - 올해(t) 지표로 1년 후(t+1)·3년 후(t+3) 상대수급률을 예측합니다.
         - 모델 3개를 같은 조건에서 비교합니다.
             ① 기준선  : "내년 값 = 올해 값"이라고 찍는 가장 단순한 예측
             ② 인구 가중 회귀(WLS): 지표에 가중치를 곱해 더하는 계산식. 인구가 많은 지역에 더 무게
             ③ LightGBM : 결정나무 수백 개를 차례로 쌓아 앞 나무의 실수를 고쳐 가는 방법(같은 인구 가중치)
         - 검증은 '시간 순서 검증': 과거 자료로만 학습하고 아직 보지 않은 다음 해를 맞혀 채점합니다.

  2단계  위험 원인 분석·지역 유형화
         - LightGBM의 SHAP 값(예측을 지표별 기여로 나눈 값)으로 지역마다 가장 큰 원인을 찾고
           고령화형·일자리·소득 부족형·인구 유출형으로 나눕니다.

  3단계  복지 사각지대 의심 지역 선별
         - 같은 해 지역 여건으로 '예상 수급률'을 계산하고 실제와 비교합니다.
         - 실제가 예상보다 크게 낮은 지역을 '현장 확인 검토 권고 지역'으로 뽑고,
           이 순위가 해마다 비슷하게 나오는지(안정성)를 확인합니다.

[연구계획의 합격선]
  정확도 : 기준선보다 평균 오차(MAE)를 15% 이상 줄일 것   → 6회(3년 후는 5회) 평균으로 판정
  쓸모   : 실제 증가 상위 50곳 중 30곳 이상을 미리 짚을 것  (무작위로 찍으면 약 11곳)
  안정성 : 사각지대 순위의 연도 간 순위상관 0.6 이상

[입력]  분석표 A(근로소득 2015·2025 결측 유지, 주 분석) / 분석표 B(보정, 민감도 확인)
[출력]  모델결과.xlsx(모든 결과 표), figs/*.png(그래프)

[실행]
  pip install pandas numpy openpyxl matplotlib scikit-learn lightgbm
  python train_models.py --a 분석표_A_근로소득결측유지.xlsx --b 분석표_B_근로소득보정.xlsx --out 결과폴더
====================================================================================
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------------
# 0. 기본 설정
# ----------------------------------------------------------------------------------
SEED = 42                     # 결과를 다시 돌려도 같게 나오도록 난수 고정
TOPK = 50                     # '쓸모' 기준: 상위 50곳
OLD, MIG, INCL, BUD, EMP = "노인비율(%)", "순유입률(%)", "평균총급여_상대_전년", "사회복지예산비율(%)", "고용률(%)"
TYPES = ["특·광역시 구·군", "도 지역 시", "도 지역 군"]
TL = {"특·광역시 구·군": "광역시 구·군", "도 지역 시": "시", "도 지역 군": "군", "세종": "세종"}

# 예측(1단계)에 쓰는 지표 — EDA에서 정한 '핵심 + 보조(예측용)' 지표
#   * 1인가구 비율은 노인비율과 겹쳐 제외(EDA 결과)
#   * 고용률은 광역시 구·군의 2015~2020 값이 없어 결측을 스스로 다룰 수 있는 LightGBM에만 넣음
NUM_WLS = ["상대수급률", OLD, MIG, INCL, BUD]
NUM_LGB = NUM_WLS + [EMP]

# 원인 분석·사각지대(2·3단계)에 쓰는 '지역 여건' 지표
#   * 올해 수급률 자체(상대수급률)는 넣지 않음 — 여건만으로 '있어야 할 수급률'을 계산해야 하기 때문
#   * 사회복지예산비율은 '수급자가 많아 예산이 커지는' 반대 방향 관계가 섞여 있어 제외(EDA 결과)
STRUCT_WLS = [OLD, MIG, INCL]
STRUCT_LGB = [OLD, MIG, INCL, EMP]

# LightGBM 설정 — 자료가 지역 229개 × 몇 년으로 작으므로 '얕은 나무 + 느린 학습'으로 과적합을 막음.
#   검증 연도 성적을 보고 값을 바꾸면 미래를 엿보는 셈이라, 미리 정한 값을 그대로 씀.
LGB_PARAMS = dict(
    n_estimators=400,        # 나무 개수
    learning_rate=0.03,      # 나무 하나가 고치는 정도(작을수록 천천히, 안정적으로 학습)
    num_leaves=8,            # 나무 하나의 잎 수(작을수록 단순한 규칙)
    max_depth=3,             # 나무 깊이(질문을 최대 3번까지 이어 감)
    min_child_samples=20,    # 잎 하나에 최소 20개 지역-연도가 있어야 함(작은 우연에 끌려가지 않게)
    subsample=0.8, subsample_freq=1,   # 나무마다 자료의 80%만 써서 다양성 확보
    colsample_bytree=0.8,    # 나무마다 지표의 80%만 사용
    reg_lambda=1.0,          # 큰 값에 벌점을 줘 과하게 맞추는 것을 억제
    random_state=SEED, verbose=-1,
)


def setup_font():
    """그래프 한글 글꼴 설정(Noto Sans CJK / 나눔고딕 / 맑은 고딕 중 있는 것)."""
    for f in font_manager.findSystemFonts():
        if any(k in f for k in ("NotoSansCJK-Regular", "NanumGothic", "malgun")):
            font_manager.fontManager.addfont(f)
    names = {f.name for f in font_manager.fontManager.ttflist}
    fam = next((n for n in ("Noto Sans CJK KR", "NanumGothic", "Malgun Gothic", "AppleGothic") if n in names), "DejaVu Sans")
    plt.rcParams.update({"font.family": fam, "axes.unicode_minus": False, "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "axes.axisbelow": True})


# ----------------------------------------------------------------------------------
# 1. 자료 준비
# ----------------------------------------------------------------------------------
def load(path):
    """분석표를 읽고 모델에 넣을 열을 만든다.

    - 범주형 정보(지역유형)는 0/1 열(더미 변수)로 바꾼다.
      예) 군이면 '유형_군'=1, 나머지=0. 기준 범주(광역시 구·군)는 모든 더미가 0.
    - 세종(1곳)은 도시형이라 '시'와 같은 더미로 묶는다.
    """
    D = pd.read_excel(path, sheet_name="분석표_전체", dtype={"지역ID": str})
    D = D.sort_values(["지역ID", "년도"]).reset_index(drop=True)
    D["유형_시"] = D["지역유형"].isin(["도 지역 시", "세종"]).astype(int)
    D["유형_군"] = (D["지역유형"] == "도 지역 군").astype(int)
    return D


def make_rows(D, h):
    """h년 후 예측용 행을 만든다.

    목표(y)  : Δ = (h년 후 상대수급률) − (올해 상대수급률)  ← '얼마나 바뀔지'를 예측
               예측한 Δ를 올해 값에 더하면 h년 후 상대수급률이 된다.
               이렇게 하면 기준선(Δ=0)과 같은 출발점에서 '변화'만 배우므로 비교가 공정하다.
    정책 변수: 목표 연도(t+h)가 2021년 이후(부양의무자 기준 폐지), 2024년 이후(선정기준 32%)인지.
               제도 변경은 미리 공표되므로 예측 시점에 알 수 있는 정보다.
               군 지역에 효과가 몰렸으므로(EDA) '정책×군' 열도 만든다.
    """
    R = D.copy()
    R["목표연도"] = R["년도"] + h
    R["실제_h년후"] = R.groupby("지역ID")["상대수급률"].shift(-h)
    R["y"] = R["실제_h년후"] - R["상대수급률"]
    R["정책_2021이후"] = (R["목표연도"] >= 2021).astype(int)
    R["정책_2024이후"] = (R["목표연도"] >= 2024).astype(int)
    R["정책2021x군"] = R["정책_2021이후"] * R["유형_군"]
    return R


# 모델에 넣는 범주 변수: 지역유형 더미만 사용.
#   정책 변수(목표 연도가 2021년 이후인가 등)는 처음에 넣었지만 검증에서 오히려 성능을 떨어뜨렸다.
#   이유: 2021년 제도 변화는 그 해에 한 번 '계단'처럼 올린 일회성 충격인데, '2021년 이후' 스위치는
#   이 충격이 이후에도 해마다 계속된다고 학습해 2022년 이후 예측을 틀리게 만든다(설계비교 시트 참고).
#   그래서 정책 효과는 변수로 넣지 않고, 성적을 '2021년 제외'로도 따로 보고한다.
CAT = ["유형_시", "유형_군"]
CAT_POLICY = ["유형_시", "유형_군", "정책_2021이후", "정책_2024이후", "정책2021x군"]


# ----------------------------------------------------------------------------------
# 2. 모델 학습 함수
# ----------------------------------------------------------------------------------
def fit_wls(tr, feats):
    """인구 가중 회귀.

    - 숫자 지표는 학습 자료의 평균·표준편차로 표준화(z-점수)해 단위를 맞춘다.
      → 계수 크기를 서로 비교할 수 있고, 시험 자료에도 '학습 자료 기준'을 그대로 적용해 미래 정보를 쓰지 않는다.
    - sample_weight=인구수: 인구가 많은 지역의 오차를 더 무겁게 본다(피드백 ②, EDA에서 성능 개선 확인).
    """
    num = [f for f in feats if f not in CAT]
    mu, sd = tr[num].mean(), tr[num].std().replace(0, 1)

    def X(df):
        return np.column_stack([((df[num] - mu) / sd).values, df[[c for c in feats if c in CAT]].values])

    m = LinearRegression().fit(X(tr), tr["y"].values, sample_weight=tr["인구수"].values)
    coef = pd.Series(m.coef_, index=num + [c for c in feats if c in CAT])
    return (lambda df: m.predict(X(df))), coef


def fit_lgb(tr, feats):
    """LightGBM 회귀(인구 가중).

    - 결측(NaN)이 있어도 그대로 학습한다(고용률 결측 처리).
    - 표준화가 필요 없다(나무는 '값이 몇보다 큰가'만 묻기 때문).
    """
    m = lgb.LGBMRegressor(**LGB_PARAMS)
    m.fit(tr[feats], tr["y"].values, sample_weight=tr["인구수"].values)
    return (lambda df: m.predict(df[feats])), m


# ----------------------------------------------------------------------------------
# 3. 시간 순서 검증
# ----------------------------------------------------------------------------------
def rolling_cv(D, h, tests, min_year=2017):
    """목표 연도(ty)마다:
         학습 = 설명변수 연도 ≤ ty − h − 1 인 행(그 행들의 정답은 ty−1년 이전에 이미 관측됨)
         시험 = 설명변수 연도 = ty − h 인 행(정답은 ty년, 아직 보지 않은 해)
       자료를 섞어 나누면 미래로 과거를 맞히게 되어 성적이 부풀려지므로 반드시 시간 순서로 나눈다.

       min_year=2017: 근로소득 1년 전 값(t−1)이 2017년부터 있으므로(2015년 근로소득 없음)
       두 모델 모두 같은 행으로 비교하기 위해 2017년 이후 행만 쓴다(분석표 A 기준).
    """
    feats_w = NUM_WLS + CAT
    feats_l = NUM_LGB + CAT
    R = make_rows(D, h)
    R = R[(R["년도"] >= min_year)]
    out = []
    for ty in tests:
        tr = R[(R["년도"] <= ty - h - 1)].dropna(subset=NUM_WLS + ["y"])
        te = R[(R["년도"] == ty - h)].dropna(subset=NUM_WLS + ["y"]).copy()
        if len(tr) < 150 or len(te) == 0:
            continue
        pw, _ = fit_wls(tr, feats_w)
        pl, _ = fit_lgb(tr, feats_l)
        te["예측Δ_기준선"] = 0.0
        te["예측Δ_가중회귀"] = pw(te)
        te["예측Δ_LightGBM"] = pl(te)
        te["학습행수"] = len(tr)
        out.append(te)
    return pd.concat(out)


def score(P, h):
    """폴드(목표 연도)별 점수.

    MAE      : |예측 − 실제|의 평균(상대수급률 단위). 작을수록 좋음
    가중 MAE : 인구로 가중한 MAE
    감소율   : 1 − 모델 MAE / 기준선 MAE (합격선 15%)
    상위50 적중: 예측 변화 상위 50곳과 실제 변화 상위 50곳이 몇 곳 겹치는가(합격선 30곳)
    변화 순위상관: 예측 변화와 실제 변화의 순위가 얼마나 비슷한가
    """
    rows = []
    for ty, g in P.groupby("목표연도"):
        actual = g["y"].values
        base = {}
        for m in ("기준선", "가중회귀", "LightGBM"):
            pred = g[f"예측Δ_{m}"].values
            err = np.abs(pred - actual)
            r = dict(예측기간=f"{h}년 후", 목표연도=ty, 모델=m, 학습행수=int(g["학습행수"].iloc[0]), 시험지역수=len(g),
                     MAE=err.mean(), 가중MAE=np.average(err, weights=g["인구수"]))
            if m == "기준선":
                base = r
                r["상위50적중"] = np.nan
                r["변화순위상관"] = np.nan
            else:
                top_p = set(g.nlargest(TOPK, f"예측Δ_{m}")["지역ID"])
                top_a = set(g.nlargest(TOPK, "y")["지역ID"])
                r["상위50적중"] = len(top_p & top_a)
                r["변화순위상관"] = spearmanr(pred, actual).correlation
            r["감소율(%)"] = (1 - r["MAE"] / base["MAE"]) * 100
            r["가중감소율(%)"] = (1 - r["가중MAE"] / base["가중MAE"]) * 100
            rows.append(r)
    return pd.DataFrame(rows)


def design_check(A):
    """설계 비교: 범주·정책 변수를 어떻게 넣을지에 따라 성능이 어떻게 달라지는지(투명성을 위해 기록).
    주의: 검증 연도 성적을 보고 고른 것이므로 최종 성적이 약간 낙관적일 수 있다."""
    global CAT
    keep = CAT
    rows = []
    for name, cat in (("지역유형 + 정책 변수", CAT_POLICY), ("지역유형만(최종)", ["유형_시", "유형_군"]), ("둘 다 제외", [])):
        CAT = cat
        for h, tests in ((1, range(2020, 2026)), (3, range(2021, 2026))):
            S = summarize(score(rolling_cv(A, h, tests), h))
            for _, r in S.iterrows():
                rows.append({"설계": name, "예측기간": r["예측기간"], "모델": r["모델"], "평균 감소율(%)": r["평균 감소율(%)"],
                             "2021 제외(%)": r["2021 제외 감소율(%)"], "상위50 적중(곳)": r["상위50 평균 적중(곳)"]})
    CAT = keep
    return pd.DataFrame(rows)


def summarize(S):
    """모델별 평균(전체 / 2021년 제외)과 합격 여부."""
    out = []
    for (hz, m), g in S.groupby(["예측기간", "모델"], sort=False):
        if m == "기준선":
            continue
        g2 = g[g["목표연도"] != 2021]
        r = {"예측기간": hz, "모델": m, "검증횟수": len(g),
             "평균 감소율(%)": g["감소율(%)"].mean(), "2021 제외 감소율(%)": g2["감소율(%)"].mean(),
             "인구가중 감소율(%)": g["가중감소율(%)"].mean(),
             "상위50 평균 적중(곳)": g["상위50적중"].mean(), "변화 순위상관": g["변화순위상관"].mean()}
        r["정확도 합격(≥15%)"] = "합격" if r["평균 감소율(%)"] >= 15 else "미달"
        r["쓸모 합격(≥30곳)"] = "합격" if r["상위50 평균 적중(곳)"] >= 30 else "미달"
        out.append(r)
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------------
# 4. 2·3단계: 지역 여건 모델 → 예상 수급률, 잔차(사각지대), SHAP 유형화
# ----------------------------------------------------------------------------------
def structural(D, years=range(2017, 2026)):
    """'지역 여건으로 보면 수급률이 이 정도여야 한다'는 예상값을 만든다.

    - 목표: 같은 해 상대수급률(수준). 설명변수: 노인비율·순유입률·소득(1년 전)·지역유형 (+고용률은 LightGBM만)
    - 자기 지역의 실제 값을 보고 예상값을 만들면 잔차가 0에 가까워지므로,
      '지역 묶음 교차적합(GroupKFold, 5묶음)'을 쓴다:
        지역을 5묶음으로 나눠, 한 묶음의 예상값은 나머지 4묶음 지역만으로 학습한 모델로 계산한다.
        → 모든 지역이 '자기 자신을 보지 않은 모델'의 예상값을 받는다.
    - 잔차 = 실제 − 예상. 잔차가 크게 음수 = 여건에 비해 수급자가 적음 = 사각지대 의심.
    - LightGBM의 pred_contrib=True는 SHAP 값(지표별 기여)을 바로 계산해 준다.
    """
    S = D[D["년도"].isin(list(years))].dropna(subset=STRUCT_WLS + ["상대수급률"]).copy()
    S["y"] = S["상대수급률"]
    fw = STRUCT_WLS + ["유형_시", "유형_군"]
    fl = STRUCT_LGB + ["유형_시", "유형_군"]
    S["예상_가중회귀"], S["예상_LightGBM"] = np.nan, np.nan
    shap = pd.DataFrame(0.0, index=S.index, columns=fl + ["기본값"])
    gkf = GroupKFold(n_splits=5)
    for tri, tei in gkf.split(S, groups=S["지역ID"]):
        tr, te = S.iloc[tri], S.iloc[tei]
        pw, _ = fit_wls(tr, fw)
        S.loc[te.index, "예상_가중회귀"] = pw(te)
        m = lgb.LGBMRegressor(**LGB_PARAMS).fit(tr[fl], tr["y"], sample_weight=tr["인구수"])
        S.loc[te.index, "예상_LightGBM"] = m.predict(te[fl])
        contrib = m.predict(te[fl], pred_contrib=True)        # 마지막 열 = 기본값(평균 예측)
        shap.loc[te.index, :] = contrib
    for mname in ("가중회귀", "LightGBM"):
        S[f"잔차_{mname}"] = S["상대수급률"] - S[f"예상_{mname}"]
        S[f"실제/예상_{mname}"] = S["상대수급률"] / S[f"예상_{mname}"]
    return S, shap


def stability(S, mname):
    """사각지대 순위 안정성: 해마다 잔차 순위가 얼마나 비슷한가(연속 두 해의 순위상관)."""
    piv = S.pivot(index="지역ID", columns="년도", values=f"잔차_{mname}")
    rows = []
    yrs = sorted(piv.columns)
    for a, b in zip(yrs[:-1], yrs[1:]):
        both = piv[[a, b]].dropna()
        rho = spearmanr(both[a], both[b]).correlation
        low_a = set(both[a].nsmallest(20).index); low_b = set(both[b].nsmallest(20).index)
        rows.append(dict(모델=mname, 비교=f"{a}→{b}", 순위상관=rho, 하위20_유지=len(low_a & low_b)))
    return pd.DataFrame(rows)


def typing(S, shap, year):
    """SHAP으로 지역 유형 나누기(예상 수급률이 전국 평균(1.0)보다 높은 지역만).

    각 지역에서 예상 수급률을 '가장 많이 끌어올린' 영역을 그 지역의 유형으로 정한다.
      고령화형          : 노인비율
      일자리·소득 부족형 : 평균총급여(1년 전) + 고용률
      인구 유출형        : 순유입률
      (지역유형 더미의 기여는 '구조적 차이'라 유형 판정에서는 제외)
    """
    idx = S.index[S["년도"] == year]
    sh = shap.loc[idx]
    dom = pd.DataFrame({"고령화형": sh[OLD], "일자리·소득 부족형": sh[INCL] + sh[EMP], "인구 유출형": sh[MIG]})
    T = S.loc[idx, ["지역ID", "시도", "시군구", "지역유형", "상대수급률", "예상_LightGBM"]].copy()
    T = pd.concat([T, sh[[OLD, INCL, EMP, MIG]].add_prefix("SHAP_")], axis=1)
    T["예비 유형"] = np.where(T["예상_LightGBM"] > 1.0, dom.idxmax(axis=1), "위험 낮음(예상 ≤ 1.0)")
    return T


# ----------------------------------------------------------------------------------
# 5. 그래프
# ----------------------------------------------------------------------------------
C = {"기준선": "#9a9a9a", "가중회귀": "#257de0", "LightGBM": "#f47230"}


def plots(S1, S3, SUM, stab, Sx, shap, types, imp, out):
    fd = os.path.join(out, "figs"); os.makedirs(fd, exist_ok=True)

    # (1) 연도별 오차 감소율
    for S, nm, hz in ((S1, "m01_reduction_1y.png", "1년 후"), (S3, "m02_reduction_3y.png", "3년 후")):
        fig, ax = plt.subplots(figsize=(7, 4))
        g = S[S["모델"] != "기준선"].pivot(index="목표연도", columns="모델", values="감소율(%)")[["가중회귀", "LightGBM"]]
        x = np.arange(len(g))
        for i, m in enumerate(g.columns):
            ax.bar(x + (i - 0.5) * 0.38, g[m].values, width=0.36, color=C[m], label=m)
            for xi, v in zip(x, g[m].values):
                ax.text(xi + (i - 0.5) * 0.38, v + (0.5 if v >= 0 else -2), f"{v:.1f}", ha="center", fontsize=8.5)
        ax.axhline(0, color="#666", lw=1); ax.axhline(15, color="#c00", lw=1, ls="--")
        ax.text(x[-1] + 0.45, 15.5, "합격선 15%", color="#c00", fontsize=9, ha="right")
        ax.set_xticks(x, g.index); ax.set_xlabel("목표 연도"); ax.set_ylabel("기준선 대비 오차 감소율(%)")
        ax.set_title(f"{hz} 예측: 연도별 정확도"); ax.legend(frameon=False)
        fig.tight_layout(); fig.savefig(os.path.join(fd, nm), dpi=200); plt.close(fig)

    # (2) 상위 50 적중
    fig, ax = plt.subplots(figsize=(7, 4))
    for hz, S, ls in (("1년 후", S1, "-"), ("3년 후", S3, "--")):
        for m in ("가중회귀", "LightGBM"):
            g = S[S["모델"] == m]
            ax.plot(g["목표연도"], g["상위50적중"], ls=ls, marker="o", color=C[m], label=f"{m} · {hz}")
    ax.axhline(30, color="#c00", lw=1, ls="--"); ax.text(2025.4, 30.6, "합격선 30곳", color="#c00", fontsize=9, ha="right")
    ax.axhline(TOPK * TOPK / 229, color="#999", lw=1, ls=":"); ax.text(2025.4, 11.5, "무작위 약 11곳", color="#777", fontsize=9, ha="right")
    ax.set_ylim(0, 50); ax.set_xlabel("목표 연도"); ax.set_ylabel("실제 증가 상위 50곳 중 맞힌 수")
    ax.set_title("쓸모: 빈곤 증가 상위 50곳 적중"); ax.legend(frameon=False, fontsize=8.5, ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(fd, "m03_top50.png"), dpi=200); plt.close(fig)

    # (3) 사각지대 안정성
    fig, ax = plt.subplots(figsize=(7, 4))
    for m in ("가중회귀", "LightGBM"):
        g = stab[stab["모델"] == m]
        ax.plot(g["비교"], g["순위상관"], marker="o", color=C[m], label=m, lw=2)
    ax.axhline(0.6, color="#c00", lw=1, ls="--"); ax.text(len(g) - 0.6, 0.62, "합격선 0.6", color="#c00", fontsize=9, ha="right")
    ax.set_ylim(0, 1.02); ax.set_ylabel("연속 두 해 잔차 순위상관"); ax.tick_params(axis="x", rotation=30)
    ax.set_title("안정성: 사각지대 순위가 해마다 비슷한가"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(fd, "m04_stability.png"), dpi=200); plt.close(fig)

    # (4) 실제 vs 예상(2025)
    fig, ax = plt.subplots(figsize=(6, 5))
    s = Sx[Sx["년도"] == 2025]
    col = s["지역유형"].map({"특·광역시 구·군": "#257de0", "도 지역 시": "#f47230", "도 지역 군": "#00b894", "세종": "#6a4ce2"})
    ax.scatter(s["예상_LightGBM"], s["상대수급률"], c=col, s=16, alpha=0.8, edgecolors="none")
    lim = [0.2, 3.1]; ax.plot(lim, lim, color="#666", lw=1)
    ax.plot(lim, [v * 0.75 for v in lim], color="#c00", lw=1, ls="--")
    ax.text(2.9, 2.05, "실제 = 예상의 75%", color="#c00", fontsize=9, ha="right")
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xlabel("지역 여건으로 본 예상 상대수급률"); ax.set_ylabel("실제 상대수급률")
    ax.set_title("2025년 실제 vs 예상 (대각선 아래 = 예상보다 수급자 적음)")
    for t, c_ in (("광역시 구·군", "#257de0"), ("시", "#f47230"), ("군", "#00b894")):
        ax.scatter([], [], c=c_, label=t)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(fd, "m05_actual_vs_expected.png"), dpi=200); plt.close(fig)

    # (5) SHAP 요약 그림(2025)
    idx = Sx.index[Sx["년도"] == 2025]
    feats = [OLD, INCL, MIG, EMP]
    lab = {OLD: "노인비율", INCL: "평균총급여(1년 전)", MIG: "순유입률", EMP: "고용률"}
    fig, ax = plt.subplots(figsize=(7, 4))
    rng = np.random.default_rng(0)
    order = sorted(feats, key=lambda f: shap.loc[idx, f].abs().mean())
    for i, f in enumerate(order):
        v = Sx.loc[idx, f]
        z = ((v - v.mean()) / v.std()).clip(-2, 2).fillna(0)
        ax.scatter(shap.loc[idx, f], i + rng.uniform(-0.28, 0.28, len(idx)), c=(z + 2) / 4, cmap="coolwarm", s=10, alpha=0.85)
    ax.set_yticks(range(len(order)), [lab[f] for f in order]); ax.axvline(0, color="#888", lw=0.8)
    ax.set_xlabel("예상 상대수급률에 대한 기여(SHAP)"); ax.set_title("LightGBM SHAP 요약(2025) — 빨강: 지표 높음, 파랑: 낮음")
    fig.tight_layout(); fig.savefig(os.path.join(fd, "m06_shap_summary.png"), dpi=200); plt.close(fig)

    # (6) 유형 분포
    fig, ax = plt.subplots(figsize=(7, 4))
    ct = types.groupby(["예비 유형", "지역유형"]).size().unstack(fill_value=0)
    ct = ct.reindex(columns=[c for c in ["특·광역시 구·군", "도 지역 시", "도 지역 군", "세종"] if c in ct.columns])
    bottom = np.zeros(len(ct))
    for c_, colr in zip(ct.columns, ("#257de0", "#f47230", "#00b894", "#6a4ce2")):
        ax.barh(ct.index, ct[c_].values, left=bottom, color=colr, label=TL.get(c_, c_), height=0.6)
        bottom += ct[c_].values
    for i, v in enumerate(bottom):
        ax.text(v + 1, i, f"{int(v)}곳", va="center", fontsize=9)
    ax.set_xlabel("지역 수"); ax.set_title("SHAP 기반 예비 유형(2025)"); ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(fd, "m07_types.png"), dpi=200); plt.close(fig)

    # (7) 예측 모델 변수 중요도(LightGBM gain, 1년 후 마지막 학습)
    fig, ax = plt.subplots(figsize=(7, 4))
    imp = imp.sort_values()
    ax.barh(imp.index, imp.values, color="#f47230", height=0.6)
    ax.set_xlabel("중요도(정보 이득 비율, %)"); ax.set_title("1년 후 예측 LightGBM의 지표 중요도")
    fig.tight_layout(); fig.savefig(os.path.join(fd, "m08_importance.png"), dpi=200); plt.close(fig)


# ----------------------------------------------------------------------------------
# 6. 실행
# ----------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    setup_font()
    A, B = load(a.a), load(a.b)

    # ---- 1단계: 시간 순서 검증(주 분석 = 분석표 A)
    P1 = rolling_cv(A, 1, range(2020, 2026))          # 1년 후: 목표 2020~2025, 6회
    P3 = rolling_cv(A, 3, range(2021, 2026))          # 3년 후: 목표 2021~2025, 5회(첫 해는 학습 자료 부족 시 자동 제외)
    S1, S3 = score(P1, 1), score(P3, 3)
    SUM = pd.concat([summarize(S1), summarize(S3)], ignore_index=True)
    DESIGN = design_check(A)

    # ---- 민감도: 분석표 B(근로소득 2015·2025 보정)로 같은 검증. B는 2016년 행부터 소득(t−1)이 있음
    PB1 = rolling_cv(B, 1, range(2020, 2026), min_year=2016)
    PA1_16 = rolling_cv(A, 1, range(2020, 2026), min_year=2017)
    SENS = pd.concat([summarize(score(PA1_16, 1)).assign(분석표="A 결측 유지(2017~ 행)"),
                      summarize(score(PB1, 1)).assign(분석표="B 보정(2016~ 행)")], ignore_index=True)

    # ---- 2026년 예측(마지막 연도 2025년 행 → 2026년): 모든 자료로 학습
    R1 = make_rows(A, 1)
    tr = R1[(R1["년도"] >= 2017)].dropna(subset=NUM_WLS + ["y"])
    te = R1[R1["년도"] == 2025].dropna(subset=NUM_WLS).copy()
    pw, coef_w = fit_wls(tr, NUM_WLS + CAT)
    pl, mdl = fit_lgb(tr, NUM_LGB + CAT)
    te["예측Δ_가중회귀"], te["예측Δ_LightGBM"] = pw(te), pl(te)
    te["2026예측_가중회귀"] = te["상대수급률"] + te["예측Δ_가중회귀"]
    te["2026예측_LightGBM"] = te["상대수급률"] + te["예측Δ_LightGBM"]
    te["2026예측_평균"] = te[["2026예측_가중회귀", "2026예측_LightGBM"]].mean(axis=1)
    F26 = te[["지역ID", "시도", "시군구", "지역유형", "상대수급률", "2026예측_가중회귀", "2026예측_LightGBM", "2026예측_평균"]] \
        .assign(예상증가=lambda d: d["2026예측_평균"] - d["상대수급률"]).sort_values("예상증가", ascending=False)
    gain = pd.Series(mdl.booster_.feature_importance("gain"), index=NUM_LGB + CAT)
    imp = (gain / gain.sum() * 100).round(1)

    # ---- 2·3단계: 지역 여건 모델(교차적합), 잔차 안정성, SHAP 유형화
    Sx, shap = structural(A)
    STAB = pd.concat([stability(Sx, "가중회귀"), stability(Sx, "LightGBM")], ignore_index=True)
    STAB_SUM = STAB.groupby("모델").agg(평균순위상관=("순위상관", "mean"), 최소=("순위상관", "min"),
                                        하위20_평균유지=("하위20_유지", "mean")).reset_index()
    STAB_SUM["안정성 합격(≥0.6)"] = np.where(STAB_SUM["평균순위상관"] >= 0.6, "합격", "미달")
    types = typing(Sx, shap, 2025)
    # 사각지대 검토 권고(2025): 두 모델 모두 실제가 예상의 75% 미만이고, 최근 3년 중 2년 이상 해당
    Sx["의심_가중"] = Sx["실제/예상_가중회귀"] < 0.75
    Sx["의심_LGB"] = Sx["실제/예상_LightGBM"] < 0.75
    Sx["의심_둘다"] = Sx["의심_가중"] & Sx["의심_LGB"]
    rec = Sx[Sx["년도"].between(2023, 2025)].groupby("지역ID")["의심_둘다"].sum().rename("최근3년_의심횟수")
    BL = Sx[Sx["년도"] == 2025].set_index("지역ID").join(rec)
    BL = BL[(BL["의심_둘다"]) & (BL["최근3년_의심횟수"] >= 2)].sort_values("실제/예상_LightGBM")
    BL = BL.reset_index()[["지역ID", "시도", "시군구", "지역유형", "상대수급률", "예상_가중회귀", "예상_LightGBM",
                           "실제/예상_가중회귀", "실제/예상_LightGBM", "최근3년_의심횟수"]]

    # ---- 저장
    plots(S1, S3, SUM, STAB, Sx, shap, types, imp, a.out)
    settings = pd.DataFrame({"항목": ["주 분석표", "예측 지표(가중회귀)", "예측 지표(LightGBM)", "범주·정책 변수", "목표",
                                     "가중치", "검증", "여건 모델 지표", "사각지대 기준", "LightGBM 설정"],
                             "내용": ["A(근로소득 결측 유지), 2017년 이후 행", ", ".join(NUM_WLS), ", ".join(NUM_LGB), ", ".join(CAT),
                                    "Δ = h년 후 상대수급률 − 올해 상대수급률 (예측 후 올해 값에 더함)",
                                    "인구수(sample_weight)", "1년 후: 목표 2020~2025(6회), 3년 후: 목표 2021~2025",
                                    ", ".join(STRUCT_LGB) + " + 지역유형 (지역 묶음 5겹 교차적합)",
                                    "실제/예상 < 0.75, 두 모델 모두, 최근 3년 중 2년 이상",
                                    str(LGB_PARAMS)]})
    with pd.ExcelWriter(os.path.join(a.out, "모델결과.xlsx")) as w:
        SUM.round(3).to_excel(w, sheet_name="1_요약(합격판정)", index=False)
        STAB_SUM.round(3).to_excel(w, sheet_name="1_요약(합격판정)", index=False, startrow=len(SUM) + 3)
        S1.round(4).to_excel(w, sheet_name="2_연도별성능_1년", index=False)
        S3.round(4).to_excel(w, sheet_name="3_연도별성능_3년", index=False)
        SENS.round(3).to_excel(w, sheet_name="4_민감도_A_vs_B", index=False)
        coef_w.round(4).to_frame("표준화 계수").to_excel(w, sheet_name="5_가중회귀_계수")
        imp.sort_values(ascending=False).to_frame("중요도(%)").to_excel(w, sheet_name="6_LightGBM_중요도")
        STAB.round(3).to_excel(w, sheet_name="7_사각지대_안정성", index=False)
        BL.round(3).to_excel(w, sheet_name="8_검토권고지역_2025", index=False)
        types.round(3).to_excel(w, sheet_name="9_SHAP유형_2025", index=False)
        F26.round(3).to_excel(w, sheet_name="10_2026예측", index=False)
        P1.round(4).to_excel(w, sheet_name="11_검증예측값_1년", index=False)
        settings.to_excel(w, sheet_name="12_설정", index=False)
        DESIGN.round(2).to_excel(w, sheet_name="13_설계비교", index=False)

    pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)
    print(SUM.round(2)); print(STAB_SUM.round(3)); print(SENS.round(2))
    print(S1[S1["모델"] != "기준선"][["목표연도", "모델", "학습행수", "감소율(%)", "가중감소율(%)", "상위50적중"]].round(1))
    print(S3[S3["모델"] != "기준선"][["목표연도", "모델", "학습행수", "감소율(%)", "상위50적중"]].round(1))
    print(types["예비 유형"].value_counts()); print(BL.head(15)); print(imp.sort_values(ascending=False)); print(coef_w.round(3))
    print(F26.head(10).round(3)); print(DESIGN.round(2))


if __name__ == "__main__":
    main()
