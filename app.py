# -*- coding: utf-8 -*-
"""
지역 빈곤 위험 예측 서비스 (Streamlit 화면)

실행:  streamlit run app.py
       → 웹 브라우저에서 http://localhost:8501 이 열립니다.

화면 구성(왼쪽 메뉴)
  1. 전국 현황        : 전국 수급률 추이, 핵심 숫자, 지역유형별 현황
  2. 지역 조회        : 시도·시군구를 고르면 과거 추이, 2026·2028 예측, 원인(SHAP), 유형, 사각지대 여부
  3. 위험 예상 지역    : 상대수급률이 가장 많이 오를 것으로 예측된 지역 목록(필터·내려받기)
  4. 원인 유형        : 고령화형·일자리·소득 부족형·인구 유출형별 지역과 연계 정책
  5. 사각지대 검토     : 지역 여건에 비해 수급자가 적은 지역(검토 우선순위)
  6. 지표 바꿔 보기    : 노인비율·인구 유출·소득이 바뀌면 예측이 어떻게 달라지는지
  7. 모델 성능        : 시간 순서 검증 결과와 합격 판정

자료: data/분석표_A_근로소득결측유지.xlsx (다른 파일을 쓰려면 왼쪽 메뉴 아래 '자료 파일'에서 업로드)
"""
import os

import altair as alt
import pandas as pd
import streamlit as st

import model_core as M

st.set_page_config(page_title="지역 빈곤 위험 예측 서비스", page_icon="📊", layout="wide")

DATA = os.path.join(os.path.dirname(__file__), "data", "분석표_A_근로소득결측유지.xlsx")
TYPE_COLOR = alt.Scale(domain=["특·광역시 구·군", "도 지역 시", "도 지역 군", "세종"],
                       range=["#257de0", "#f47230", "#00b894", "#6a4ce2"])
NOTICE = "⚠️ 이 결과는 **판정이 아닌 검토 우선순위 자료**입니다. 지역 낙인을 막기 위해 담당 부서 안에서만 활용하세요."


# ------------------------------------------------------------------ 데이터·모델 준비(처음 한 번만 계산하고 저장)
@st.cache_resource(show_spinner="모델을 학습하는 중입니다… (처음 한 번, 10초 안팎)")
def prepare(path):
    A = M.load(path)
    fc, models = M.forecast(A)
    Sx, s25, types, shap25 = M.structure(A)
    perf, S1, S3 = M.performance(A)
    nat = M.national(A)
    fc = fc.merge(types[["지역ID", "예비 유형", "예상_LightGBM"]], on="지역ID", how="left") \
           .merge(s25[["지역ID", "예상_가중회귀", "실제/예상_LightGBM", "실제/예상_가중회귀", "최근3년_의심횟수", "사각지대_검토"]],
                  on="지역ID", how="left")
    fc["예상(여건)"] = fc[["예상_가중회귀", "예상_LightGBM"]].mean(axis=1)
    return dict(A=A, fc=fc, models=models, Sx=Sx, shap=shap25, perf=perf, S1=S1, S3=S3, nat=nat, sm=M.struct_models(A))


with st.sidebar:
    st.title("📊 지역 빈곤 위험 예측")
    page = st.radio("메뉴", ["1. 전국 현황", "2. 지역 조회", "3. 위험 예상 지역", "4. 원인 유형", "5. 사각지대 검토",
                            "6. 지표 바꿔 보기", "7. 모델 성능"], label_visibility="collapsed")
    st.divider()
    up = st.file_uploader("자료 파일(분석표 A, 선택)", type="xlsx")
    st.caption("상대수급률 = 지역 생계급여 수급률 ÷ 전국 수급률 (1.0 = 전국 평균)")

path = DATA
if up is not None:
    path = os.path.join(os.path.dirname(__file__), "data", "_uploaded.xlsx")
    with open(path, "wb") as f:
        f.write(up.getbuffer())
D = prepare(path)
A, fc = D["A"], D["fc"]


def fmt_type(t):
    return {"특·광역시 구·군": "광역시 구·군", "도 지역 시": "시", "도 지역 군": "군"}.get(t, t)


# ------------------------------------------------------------------ 1. 전국 현황
if page.startswith("1"):
    st.header("전국 현황")
    nat = D["nat"]
    c = st.columns(4)
    c[0].metric("전국 생계급여 수급률(2025)", f"{nat.iloc[-1, 1]:.2f}%", f"{nat.iloc[-1, 1] - nat.iloc[-2, 1]:+.2f}%p (전년 대비)")
    c[1].metric("분석 지역", f"{fc.shape[0]}곳", "시군구(2025)")
    c[2].metric("2026년 증가 예상 지역", f"{(fc['1년후_변화'] > 0.01).sum()}곳", "상대수급률 +0.01 이상")
    c[3].metric("사각지대 검토 권고", f"{int(fc['사각지대_검토'].sum())}곳", "최근 3년 중 2년 이상")

    l, r = st.columns([3, 2])
    with l:
        st.subheader("전국 생계급여 수급률 추이")
        ch = alt.Chart(nat).mark_line(point=True, color="#257de0", strokeWidth=3).encode(
            x=alt.X("년도:O", title="연도"), y=alt.Y("전국 수급률(%):Q", scale=alt.Scale(zero=False), title="수급률(%)"),
            tooltip=["년도", alt.Tooltip("전국 수급률(%):Q", format=".2f")])
        rule = alt.Chart(pd.DataFrame({"년도": [2021, 2024], "제도": ["부양의무자 기준 폐지", "선정기준 30→32%"]})).mark_rule(
            color="#999", strokeDash=[4, 4]).encode(x="년도:O", tooltip=["제도"])
        st.altair_chart(ch + rule, width="stretch")
        st.caption("2021년 부양의무자 기준 폐지, 2024년 선정기준 상향으로 전국 수준이 올랐습니다. 지역 비교는 전국 대비 값(상대수급률)으로 합니다.")
    with r:
        st.subheader("지역유형별 2025년 상대수급률")
        box = alt.Chart(fc).mark_boxplot(size=40).encode(
            x=alt.X("지역유형:N", title=None, sort=["특·광역시 구·군", "도 지역 시", "도 지역 군", "세종"]),
            y=alt.Y("상대수급률:Q", title="상대수급률"), color=alt.Color("지역유형:N", scale=TYPE_COLOR, legend=None))
        st.altair_chart(box, width="stretch")
        st.caption("상자 안 선 = 가운데 지역 값, 상자 = 가운데 절반 지역의 범위")

    st.subheader("2026년 상대수급률 변화 예측 분포")
    hist = alt.Chart(fc).mark_bar().encode(
        x=alt.X("1년후_변화:Q", bin=alt.Bin(maxbins=30), title="예상 변화(2026 − 2025)"),
        y=alt.Y("count()", title="지역 수"), color=alt.Color("지역유형:N", scale=TYPE_COLOR, title="지역유형"))
    st.altair_chart(hist, width="stretch")

# ------------------------------------------------------------------ 2. 지역 조회
elif page.startswith("2"):
    st.header("지역 조회")
    c1, c2 = st.columns(2)
    sido = c1.selectbox("시도", sorted(fc["시도"].unique()), index=sorted(fc["시도"].unique()).index("경상북도"))
    sgg = c2.selectbox("시군구", sorted(fc[fc["시도"] == sido]["시군구"].unique()))
    row = fc[(fc["시도"] == sido) & (fc["시군구"] == sgg)].iloc[0]
    rid = row["지역ID"]

    m = st.columns(5)
    m[0].metric("2025 상대수급률", f"{row['상대수급률']:.3f}", "전국 평균 = 1.0", delta_color="off")
    m[1].metric("2026 예측(1년 후)", f"{row['1년후_예측']:.3f}", f"{row['1년후_변화']:+.3f}", delta_color="inverse")
    m[2].metric("2028 예측(3년 후)", f"{row['3년후_예측']:.3f}", f"{row['3년후_변화']:+.3f}", delta_color="inverse")
    m[3].metric("원인 유형", {"일자리·소득 부족형": "소득 부족형", "위험 낮음(예상 ≤ 1.0)": "위험 낮음"}.get(row["예비 유형"], row["예비 유형"]))
    m[4].metric("실제 / 여건상 예상", f"{row['실제/예상_LightGBM']:.2f}", "검토 권고" if row["사각지대_검토"] else "정상 범위",
                delta_color="off")
    st.caption(f"증가 순위: 1년 후 {row['1년후_증가순위']}위 · 3년 후 {row['3년후_증가순위']}위 (229곳 중, 1위 = 가장 많이 오를 것으로 예상)")

    l, r = st.columns([3, 2])
    with l:
        st.subheader("상대수급률 추이와 예측")
        hist = A[A["지역ID"] == rid][["년도", "상대수급률"]].assign(구분="실제")
        pred = pd.DataFrame({"년도": [2025, 2026, 2025, 2028], "상대수급률": [row["상대수급률"], row["1년후_예측"], row["상대수급률"], row["3년후_예측"]],
                             "구분": ["1년 후 예측", "1년 후 예측", "3년 후 예측", "3년 후 예측"]})
        df = pd.concat([hist, pred])
        ch = alt.Chart(df).mark_line(point=True).encode(
            x=alt.X("년도:O", title="연도"), y=alt.Y("상대수급률:Q", scale=alt.Scale(zero=False)),
            color=alt.Color("구분:N", scale=alt.Scale(domain=["실제", "1년 후 예측", "3년 후 예측"], range=["#257de0", "#f47230", "#c0392b"])),
            strokeDash=alt.condition(alt.datum.구분 == "실제", alt.value([1, 0]), alt.value([5, 4])),
            tooltip=["년도", "구분", alt.Tooltip("상대수급률:Q", format=".3f")])
        one = alt.Chart(pd.DataFrame({"y": [1.0]})).mark_rule(color="#999", strokeDash=[2, 2]).encode(y="y:Q")
        st.altair_chart(ch + one, width="stretch")
        st.caption("파란 선 = 실제 값, 주황 점선 = 2026년 예측, 빨간 점선 = 2028년 예측, 회색 = 전국 평균(1.0)")
    with r:
        st.subheader("수급률을 높이거나 낮추는 원인(SHAP)")
        sh = D["shap"].loc[rid]
        sd = pd.DataFrame({"지표": [M.LABEL[k] for k in (M.T.OLD, M.T.INCL, M.T.EMP, M.T.MIG)],
                           "기여": [sh[M.T.OLD], sh[M.T.INCL], sh[M.T.EMP], sh[M.T.MIG]]})
        sd["방향"] = sd["기여"].apply(lambda v: "높임(+)" if v > 0 else "낮춤(−)")
        bar = alt.Chart(sd).mark_bar().encode(
            x=alt.X("기여:Q", title="예상 상대수급률에 대한 기여"), y=alt.Y("지표:N", sort="-x", title=None),
            color=alt.Color("방향:N", scale=alt.Scale(domain=["높임(+)", "낮춤(−)"], range=["#c0392b", "#257de0"])),
            tooltip=["지표", alt.Tooltip("기여:Q", format="+.3f")])
        st.altair_chart(bar, width="stretch")
        st.caption("빨강 = 이 지역의 수급률을 끌어올리는 지표, 파랑 = 끌어내리는 지표")
        st.info(f"**연계 검토 정책** — {M.TYPE_POLICY.get(row['예비 유형'], '-')}")

    st.subheader("지표 비교(2025)")
    med = fc[[M.T.OLD, M.T.MIG, M.T.INCL, M.T.BUD, M.T.EMP]].median()
    comp = pd.DataFrame({"지표": [M.LABEL[k] for k in med.index], "이 지역": [row[k] for k in med.index], "전국 중앙값": med.values})
    st.dataframe(comp.style.format({"이 지역": "{:.2f}", "전국 중앙값": "{:.2f}"}), hide_index=True, width="stretch")

# ------------------------------------------------------------------ 3. 위험 예상 지역
elif page.startswith("3"):
    st.header("위험 예상 지역")
    st.warning(NOTICE)
    c = st.columns(4)
    hz = c[0].radio("예측 기간", ["1년 후(2026)", "3년 후(2028)"], horizontal=True)
    h = 1 if hz.startswith("1") else 3
    sidos = c[1].multiselect("시도", sorted(fc["시도"].unique()))
    tps = c[2].multiselect("지역유형", ["특·광역시 구·군", "도 지역 시", "도 지역 군", "세종"])
    n = c[3].slider("표시할 지역 수", 10, 50, 20, 5)
    f = fc.copy()
    if sidos:
        f = f[f["시도"].isin(sidos)]
    if tps:
        f = f[f["지역유형"].isin(tps)]
    f = f.sort_values(f"{h}년후_변화", ascending=False).head(n)
    f["이름"] = f["시도"] + " " + f["시군구"]
    bar = alt.Chart(f).mark_bar().encode(
        x=alt.X(f"{h}년후_변화:Q", title="예상 변화(상대수급률)"),
        y=alt.Y("이름:N", sort="-x", title=None), color=alt.Color("지역유형:N", scale=TYPE_COLOR),
        tooltip=["이름", alt.Tooltip("상대수급률:Q", format=".3f"), alt.Tooltip(f"{h}년후_예측:Q", format=".3f"), "예비 유형"]
    ).properties(height=22 * len(f))
    st.altair_chart(bar, width="stretch")
    show = f[["시도", "시군구", "지역유형", "예비 유형", "상대수급률", f"{h}년후_예측", f"{h}년후_변화", f"{h}년후_증가순위"]].rename(
        columns={"상대수급률": "2025 실제", f"{h}년후_예측": "예측", f"{h}년후_변화": "변화", f"{h}년후_증가순위": "전국 순위"})
    st.dataframe(show.style.format({"2025 실제": "{:.3f}", "예측": "{:.3f}", "변화": "{:+.3f}"}), hide_index=True, width="stretch")
    st.download_button("CSV로 내려받기", show.to_csv(index=False).encode("utf-8-sig"), f"위험예상지역_{h}년후.csv", "text/csv")
    st.caption("1년 후 예측은 검증에서 합격선(오차 15%↓)에 조금 못 미쳤고(11.1%), 3년 후 예측은 합격(19.0%)했습니다. 두 기간을 함께 보세요.")

# ------------------------------------------------------------------ 4. 원인 유형
elif page.startswith("4"):
    st.header("원인 유형 (2025)")
    st.caption("지역 여건으로 본 예상 수급률을 가장 많이 끌어올린 지표로 분류했습니다(예상이 전국 평균보다 높은 지역만).")
    cnt = fc.groupby(["예비 유형", "지역유형"]).size().reset_index(name="지역 수")
    bar = alt.Chart(cnt).mark_bar().encode(
        y=alt.Y("예비 유형:N", title=None, sort="-x"), x=alt.X("sum(지역 수):Q", title="지역 수"),
        color=alt.Color("지역유형:N", scale=TYPE_COLOR), tooltip=["예비 유형", "지역유형", "지역 수"])
    st.altair_chart(bar, width="stretch")
    for tname in ["고령화형", "일자리·소득 부족형", "인구 유출형"]:
        g = fc[fc["예비 유형"] == tname].sort_values("예상(여건)", ascending=False)
        with st.expander(f"{tname} — {len(g)}곳 · 연계 정책: {M.TYPE_POLICY[tname]}"):
            st.dataframe(g[["시도", "시군구", "지역유형", "상대수급률", "예상(여건)", "1년후_예측"]].style.format(
                {"상대수급률": "{:.3f}", "예상(여건)": "{:.3f}", "1년후_예측": "{:.3f}"}), hide_index=True, width="stretch")

# ------------------------------------------------------------------ 5. 사각지대 검토
elif page.startswith("5"):
    st.header("사각지대 검토")
    st.warning(NOTICE)
    st.markdown("**기준** 실제 수급률이 지역 여건으로 본 예상의 75% 미만(가중 회귀·LightGBM 모두) **그리고** 최근 3년 중 2년 이상 해당")
    sc = alt.Chart(fc).mark_circle(size=60, opacity=0.8).encode(
        x=alt.X("예상(여건):Q", title="지역 여건으로 본 예상 상대수급률"), y=alt.Y("상대수급률:Q", title="실제 상대수급률"),
        color=alt.Color("지역유형:N", scale=TYPE_COLOR),
        stroke=alt.condition(alt.datum.사각지대_검토, alt.value("#c0392b"), alt.value(None)),
        strokeWidth=alt.condition(alt.datum.사각지대_검토, alt.value(2), alt.value(0)),
        tooltip=["시도", "시군구", alt.Tooltip("상대수급률:Q", format=".2f"), alt.Tooltip("예상(여건):Q", format=".2f")])
    line = alt.Chart(pd.DataFrame({"x": [0.2, 3], "y": [0.2, 3]})).mark_line(color="#666").encode(x="x", y="y")
    line75 = alt.Chart(pd.DataFrame({"x": [0.2, 3], "y": [0.15, 2.25]})).mark_line(color="#c0392b", strokeDash=[5, 4]).encode(x="x", y="y")
    st.altair_chart(sc + line + line75, width="stretch")
    st.caption("검은 선 = 실제와 예상이 같음, 빨간 점선 = 실제가 예상의 75%. 빨간 테두리 점 = 검토 권고 지역")
    b = fc[fc["사각지대_검토"] == True].sort_values("실제/예상_LightGBM")
    st.subheader(f"검토 권고 지역 {len(b)}곳")
    st.dataframe(b[["시도", "시군구", "지역유형", "상대수급률", "예상(여건)", "실제/예상_LightGBM", "최근3년_의심횟수"]].rename(
        columns={"실제/예상_LightGBM": "실제/예상"}).style.format({"상대수급률": "{:.2f}", "예상(여건)": "{:.2f}", "실제/예상": "{:.2f}"}),
        hide_index=True, width="stretch")
    st.info("소득·자산이 높은 도시(의왕·용인·계룡 등)도 포함됩니다. 현재 지표에 재산·주택가격이 없어 '부유해서 수급자가 적은' 지역이 섞일 수 있으므로, "
            "현장 확인 전에 재산 수준을 함께 검토하세요.")

# ------------------------------------------------------------------ 6. 지표 바꿔 보기
elif page.startswith("6"):
    st.header("지표 바꿔 보기 (시뮬레이션)")
    st.caption("지역을 고르고 여건 지표를 바꾸면, 그 여건에서 '있어야 할' 상대수급률(지역 여건 모델, 두 모델 평균)이 어떻게 달라지는지 보여 줍니다.")
    c1, c2 = st.columns(2)
    sido = c1.selectbox("시도", sorted(fc["시도"].unique()), key="s_sido")
    sgg = c2.selectbox("시군구", sorted(fc[fc["시도"] == sido]["시군구"].unique()), key="s_sgg")
    row = fc[(fc["시도"] == sido) & (fc["시군구"] == sgg)].iloc[0]
    emp0 = float(round(row[M.T.EMP], 1)) if pd.notna(row[M.T.EMP]) else float(round(fc[M.T.EMP].median(), 1))
    s = st.columns(4)
    old = s[0].slider("노인비율(%)", 5.0, 60.0, float(round(row[M.T.OLD], 1)), 0.5)
    mig = s[1].slider("순유입률(%) (음수 = 유출)", -6.0, 10.0, float(round(row[M.T.MIG], 1)), 0.1)
    inc = s[2].slider("평균총급여(전국 대비, 1.0 = 전국)", 0.5, 2.0, float(round(row[M.T.INCL], 2)), 0.01)
    emp = s[3].slider("고용률(%)", 40.0, 85.0, emp0, 0.5)
    b0, b1 = M.simulate_level(row, D["sm"], {M.T.OLD: old, M.T.MIG: mig, M.T.INCL: inc, M.T.EMP: emp})
    m = st.columns(3)
    m[0].metric("2025 실제 상대수급률", f"{row['상대수급률']:.3f}")
    m[1].metric("현재 여건의 예상", f"{b0:.3f}")
    m[2].metric("바꾼 여건의 예상", f"{b1:.3f}", f"{b1 - b0:+.3f}", delta_color="inverse")
    st.caption("예) 노인비율을 올리거나 평균 급여를 낮추면 예상 수급률이 올라갑니다. 인과 효과가 아니라 모델이 과거 자료에서 배운 관계를 보여 주는 참고값이며, "
               "여러 해에 걸친 여건 변화의 '도착점'에 가깝습니다.")

# ------------------------------------------------------------------ 7. 모델 성능
elif page.startswith("7"):
    st.header("모델 성능 (시간 순서 검증)")
    st.caption("과거 자료로만 학습하고 다음 해를 맞히는 시험을 1년 후 6번(2020~2025), 3년 후 5번(2021~2025) 했습니다.")
    perf = D["perf"].copy()
    st.dataframe(perf.style.format({"평균 감소율(%)": "{:.1f}", "2021 제외 감소율(%)": "{:.1f}", "인구가중 감소율(%)": "{:.1f}",
                                     "상위50 평균 적중(곳)": "{:.1f}", "변화 순위상관": "{:.2f}"}), hide_index=True, width="stretch")
    S = pd.concat([D["S1"], D["S3"]])
    S = S[S["모델"] != "기준선"]
    ch = alt.Chart(S).mark_bar().encode(
        x=alt.X("모델:N", title=None), y=alt.Y("감소율(%):Q", title="기준선 대비 오차 감소율(%)"),
        color=alt.Color("모델:N", scale=alt.Scale(domain=["가중회귀", "LightGBM"], range=["#257de0", "#f47230"])),
        column=alt.Column("목표연도:O", title=None), row=alt.Row("예측기간:N", title=None),
        tooltip=["예측기간", "목표연도", "모델", alt.Tooltip("감소율(%):Q", format=".1f")]).properties(width=70, height=160)
    rule = alt.Chart(pd.DataFrame({"y": [15]})).mark_rule(color="#c00", strokeDash=[4, 4]).encode(y="y:Q")
    st.altair_chart(ch, width="content")
    st.markdown("- **정확도** 합격선 15%: 3년 후 LightGBM만 합격(19.0%), 1년 후는 2021년 제도 변화 영향으로 미달\n"
                "- **쓸모** 실제 증가 상위 50곳 중 20~26곳 적중(무작위 약 11곳), 합격선 30곳 미달\n"
                "- **안정성** 사각지대 순위의 연도 간 상관 0.93~0.97로 합격")
