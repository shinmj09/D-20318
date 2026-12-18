from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    r2_score, mean_absolute_error, mean_squared_error,
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)

# 1. 페이지 설정
st.set_page_config(
    page_title="미국 관세율 vs 한국 대미 수출 회귀분석",
    page_icon="📊",
    layout="wide"
)

st.title("📊 미국 실효관세율과 한국 대미 수출액 회귀분석 웹앱")
st.markdown("""
**USITC DataWeb(관세 징수액·수입액)**과 **K-STAT(한국의 월별 대미 수출액)** 공식 통계를 병합하여,  
분석 기간을 전환하며 **선형회귀**와 **로지스틱 회귀** 모델의 변화를 비교할 수 있는 대시보드입니다.
""")

# 2. 데이터 불러오기 (경로 안전 처리)
@st.cache_data
def load_data():
    csv_path = Path(__file__).parent / "merged_tariff_export.csv"
    return pd.read_csv(csv_path)

df_all = load_data()

# 3. 사이드바 - 분석 기간 선택 및 예측 시뮬레이터
st.sidebar.header("📅 분석 기간 선택")
period_option = st.sidebar.radio(
    "데이터 범위",
    ["2018~2026 전체 (106개월)", "2024~2026 최근 (34개월)"],
    index=0
)

if "2024~2026" in period_option:
    df = df_all[df_all["Year"] >= 2024].copy()
    period_label = "2024-01 ~ 2026-10 (34개월)"
else:
    df = df_all.copy()
    period_label = "2018-01 ~ 2026-10 (106개월)"

# 4. 모델 학습 (8:2 분할)
X = df[["Effective_Tariff_Rate"]].values
y_reg = df["Export_USD_B"].values
y_clf = df["Export_Decrease"].values

X_tr, X_te, y_reg_tr, y_reg_te, y_clf_tr, y_clf_te = train_test_split(
    X, y_reg, y_clf, test_size=0.2, random_state=42
)

lr_model = LinearRegression()
lr_model.fit(X_tr, y_reg_tr)
y_reg_pred = lr_model.predict(X_te)

clf_model = LogisticRegression(random_state=42)
clf_model.fit(X_tr, y_clf_tr)
y_clf_pred = clf_model.predict(X_te)

# 평가 지표
r2 = r2_score(y_reg_te, y_reg_pred)
mae = mean_absolute_error(y_reg_te, y_reg_pred)
rmse = np.sqrt(mean_squared_error(y_reg_te, y_reg_pred))

acc = accuracy_score(y_clf_te, y_clf_pred)
prec = precision_score(y_clf_te, y_clf_pred, zero_division=0)
rec = recall_score(y_clf_te, y_clf_pred, zero_division=0)
f1 = f1_score(y_clf_te, y_clf_pred, zero_division=0)
cm = confusion_matrix(y_clf_te, y_clf_pred)

# 사이드바 예측 시뮬레이터
st.sidebar.divider()
st.sidebar.header("🎛️ 관세율 예측 시뮬레이터")
tariff_input = st.sidebar.slider(
    "가상의 미국 실효관세율 (%)",
    min_value=0.0,
    max_value=20.0,
    value=5.0,
    step=0.1
)

pred_export = lr_model.predict([[tariff_input]])[0]
pred_prob = clf_model.predict_proba([[tariff_input]])[0][1]
pred_class = "감소 예상 (1)" if pred_prob >= 0.5 else "유지/증가 예상 (0)"

st.sidebar.metric("예상 월간 대미 수출액", f"${pred_export:.2f} B")
st.sidebar.metric("전년 동월 대비 감소 확률", f"{pred_prob * 100:.1f}%")
st.sidebar.info(f"이진 분류 결과 (기준선 0.5): **{pred_class}**")

# 5. 탭 구성
tab1, tab2, tab3 = st.tabs(["📈 회귀 모델 시각화", "📋 모델 평가 지표", "🗂️ 원본 데이터 살펴보기"])

with tab1:
    st.caption(f"현재 선택된 분석 기간: **{period_label}** (학습 {len(X_tr)}개월 / 평가 {len(X_te)}개월)")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("선형회귀 (관세율 → 수출액)")
        fig1, ax1 = plt.subplots(figsize=(6.5, 4.5))
        x_line = np.linspace(0, 20, 200).reshape(-1, 1)
        ax1.scatter(X_tr, y_reg_tr, alpha=0.65, color="#2b6cb0", label=f"Train Data ({len(X_tr)})")
        ax1.scatter(X_te, y_reg_te, alpha=0.85, color="#dd6b20", marker="^", s=60, label=f"Test Data ({len(X_te)})")
        ax1.plot(x_line, lr_model.predict(x_line), color="#e53e3e", linewidth=2.2,
                 label=f"y = {lr_model.coef_[0]:.2f}x + {lr_model.intercept_:.2f}")
        ax1.scatter([tariff_input], [pred_export], color="black", s=110, zorder=5,
                    label=f"Selected ({tariff_input:.1f}%, ${pred_export:.2f}B)")
        ax1.set_xlabel("Effective Tariff Rate (%)")
        ax1.set_ylabel("Korea Exports to U.S. ($ Billion)")
        ax1.set_title(f"Linear Regression ({period_label})")
        ax1.legend()
        ax1.grid(alpha=0.3)
        st.pyplot(fig1)

    with col2:
        st.subheader("로지스틱 회귀 (수출 감소 확률)")
        fig2, ax2 = plt.subplots(figsize=(6.5, 4.5))
        y_prob_curve = clf_model.predict_proba(x_line)[:, 1]
        ax2.scatter(X_tr, y_clf_tr, alpha=0.6, color="#2b6cb0", label="Train (0=Up, 1=Down)")
        ax2.scatter(X_te, y_clf_te, alpha=0.85, color="#dd6b20", marker="^", s=60, label="Test Data")
        ax2.plot(x_line, y_prob_curve, color="#38a169", linewidth=2.4, label="Sigmoid Curve")
        ax2.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="Threshold (0.5)")
        ax2.scatter([tariff_input], [pred_prob], color="black", s=110, zorder=5,
                    label=f"Selected ({tariff_input:.1f}%, {pred_prob*100:.1f}%)")
        ax2.set_xlabel("Effective Tariff Rate (%)")
        ax2.set_ylabel("Probability of Export Decrease (YoY < 0%)")
        ax2.set_title(f"Logistic Regression ({period_label})")
        ax2.set_ylim(-0.08, 1.08)
        ax2.legend(loc="center right")
        ax2.grid(alpha=0.3)
        st.pyplot(fig2)
        
Gemini와의 대화
여기서 어디?

오른쪽이 아닌 화면 가운데 왼쪽에 있는 파란색 버튼인 New Request +를 누르시면 됩니다!   
image_99db3b.png

그 버튼을 누르면 아까 말씀드린 Trade Flow, Data to Report, Timeframe, Countries 등을 설정하는 쿼리 작성 화면이 열립니다. 눌러서 나오는 다음 화면도 헷갈리면 바로 캡처해서 올려주세요!

여기까지 어떻게 설정할까?

지금 보이는 화면에서 위에서부터 아래로 딱 이대로만 바꿔주시면 됩니다!

맨 위 (STEP 1)
Trade Flow *: 현재 Exports: Domestic으로 되어 있는 걸 눌러서 Imports for Consumption으로 변경합니다. (미국으로 통관·소비되어 실제로 관세가 부과되는 수입 데이터입니다.)

Classification System *: HTS Items 그대로 두시면 됩니다.

STEP 2: Data and Years
Data to Report: Summable Measure *: 빈칸을 눌러서 Customs Value와 Calculated Duties를 두 개 다 선택(체크)합니다.

Data to Report: Value Multiple *: Actual 그대로 둡니다.

Timeframe Option: Full Years 그대로 둡니다. (또는 기간을 월 단위로 직접 지정하는 Year-Month 같은 옵션이 있다면 그걸 쓰셔도 됩니다.)

Timeframe Aggregation *: 현재 Annual로 되어 있는 걸 눌러서 Monthly로 변경합니다. (매달 수출액 파일과 맞추려면 꼭 Monthly여야 합니다!)

Full Years *: 빈칸을 눌러서 2018부터 2026까지 모두 선택합니다.

STEP 3: Countries
How would you like to choose countries?: 현재 Use All Countries로 되어 있는 걸 눌러서 Select Individual Countries로 변경합니다.

그다음 아래에 뜨는 검색창에서 Korea, South (또는 South Korea)를 찾아서 추가하시면 됩니다.   
image_99dec2.png

여기까지 설정하고 아래로 조금 더 내려가면 리포트를 뽑는(Proceed to Report 또는 Run Report) 버튼이 나옵니다. 만약 Data to Report에서 두 개가 동시에 선택이 안 되거나 다음 화면이 헷갈리면 캡처해서 올려주세요! 바로 짚어드릴게요.

country aggregation은 separate로 해? 아니면 aggregation으로 해?

Separate (또는 Break Out Countries 등 개별 표시 옵션)로 하시는 게 좋습니다!

사실 한국(South Korea) 1개 국가만 선택했기 때문에 결과 숫자 자체는 둘 다 똑같이 나옵니다.

하지만 Aggregate로 하면 표에 국가 이름이 Korea, South 대신 Total이나 묶음 이름으로 나와서 헷갈릴 수 있는 반면, Separate로 두면 표에 명확하게 Korea, South라고 찍혀서 나중에 보고서에 캡처해서 넣거나 데이터 확인할 때 훨씬 깔끔합니다.

그대로 선택하고 다음 단계(리포트 실행 및 다운로드)로 넘어가시면 됩니다!

여기도 해줘. 그리고 참고로 이거 선형 회귀 모델 만든 다음에 스트림릿이랑 깃허브 통해서 웹앱 만들거야

STEP 5, 6, 7은 지금 화면에 보이는 기본값 그대로 하나도 건드리지 않고 넘어가시면 됩니다!

STEP 5: Programs — Use All Programs / Aggregate All Import Programs Together 그대로

STEP 6: Rate Provision Codes — Use All Provision Codes / Aggregate all Rate Provision Codes Together (Default) 그대로

STEP 7: Districts — Use All Districts / Aggregate All Districts Together 그대로   
image_9a3592.png

이유는 지금 우리가 구하려는 게 월별 전체 Calculated Duties와 Customs Value이기 때문입니다. 프로그램이나 세율 코드, 미국 내 통관 항구(Districts)별로 쪼개지 않고 다 합쳐서(Aggregate) 받아야 나중에 K-STAT 월별 수출액 데이터와 1:1로 깔끔하게 병합할 수 있습니다.

스트림릿(Streamlit)이랑 깃허브(GitHub)로 웹앱까지 배포하시면 세특 프로젝트 완성도가 정말 높겠네요! 데이터 파일이 월별로 깔끔하게 정리된 107행으로 떨어지면 스트림릿 코드 짜고 배포하는 것도 훨씬 편해집니다.

이제 맨 아래까지 내려서 Proceed to Report (또는 Run Report) 눌러서 엑셀/CSV로 저장하시고, 파일 올려주시면 실효관세율 계산 + K-STAT 병합 + 선형/로지스틱 회귀 + 스트림릿 웹앱(app.py) 코드까지 바로 이어서 만들어드릴게요!

여기도 안해도 돼?

네, STEP 8도 기본값 그대로 두셔도 전혀 문제 없습니다! 다만 한 가지만 바꿔주면 나중에 엑셀 열었을 때 보기 훨씬 편합니다.

Column Order: Countries, Year 그대로 두시면 됩니다.

Column Sort Order:

1st Sort By: 현재 Countries로 되어 있는데, Year (또는 월별 정렬 옵션)로 바꾸고 Ascending(오름차순) 그대로 두면 2018년부터 2026년까지 시간순으로 깔끔하게 정렬되어 나옵니다. (안 바꾸고 그대로 받아도 파이썬에서 정렬하면 되니까 크게 신경 안 쓰셔도 됩니다!)

이제 바로 아래로 내려서 Proceed to Report → Run Report를 누르시고 엑셀(.xlsx)이나 CSV로 저장하신 뒤 파일 올려주세요. 바로 다음 단계로 넘어가겠습니다!   
image_9a3915.png

여기는?

마지막 단계네요! STEP 9, 10, 11에서는 딱 한 가지만 체크하고 바로 받으시면 됩니다.

STEP 9: Report Layout: Row Options

Combine rows onto one sheet: 체크 ✅ 해주세요! (이걸 체크해야 엑셀 파일의 한 시트에 Customs Value와 Calculated Duties가 깔끔하게 같이 들어와서 파이썬으로 불러오기 훨씬 편합니다.)

Export Full Data: 체크 안 하셔도 됩니다.

STEP 10: Unit Conversion: No conversion 그대로 두시면 됩니다.

STEP 11: Query Options: 이름이나 설명은 안 적으셔도 되고, 맨 아래에 있는 주황색 Download Data 버튼을 눌러서 Excel (.xlsx) 또는 CSV로 저장하시면 끝입니다! (혹시 먼저 눈으로 확인하고 싶으시면 파란색 View Results를 눌러보셔도 됩니다.)   
image_9a3c3b.png

파일을 다운받으신 뒤 여기에 올려주시면, 아까 구하신 K-STAT 데이터와 합쳐서 실효관세율 계산 + 선형/로지스틱 회귀분석 + 스트림릿 웹앱(app.py) 코드까지 바로 만들어드리겠습니다!

한번 봐바

완벽하게 잘 받아오셨습니다! 확인해 보니 Query Results 시트에 South Korea의 2018~2026년 월별 Customs Value(수입액)와 Calculated Duties(관세 징수액)가 한 치의 오차도 없이 깔끔하게 들어 있습니다.

1. 데이터 상태 요약
유효 기간: 2018-01 ~ 2026-10 (총 106개월)

2026년 11월과 12월은 아직 미국 통계가 집계되기 전이라 0으로 채워져 있으므로, 파이썬에서 병합할 때 이 두 달만 빼면 됩니다.

전체 실효관세율 통계 (Calculated Duties ÷ Customs Value × 100):

평균: 1.88% (표준편차: 3.72%)

최솟값: 0.15% (2022년)

최댓값: 14.98% (2025년 9월)

2. 연도별 평균 실효관세율 흐름
연도	데이터(개월)	평균 실효관세율(%)	최저 ~ 최고(%)
2018	12	0.259%	0.222% ~ 0.331%
2019	12	0.308%	0.252% ~ 0.410%
2020	12	0.262%	0.217% ~ 0.314%
2021	12	0.229%	0.213% ~ 0.257%
2022	12	0.192%	0.150% ~ 0.232%
2023	12	0.174%	0.153% ~ 0.197%
2024	12	0.189%	0.155% ~ 0.240%
2025	12	8.447%	0.240% ~ 14.977%
2026	10	7.834%	5.693% ~ 10.199%
핵심 포인트: 2018~2024년까지 0%대에 머물던 실효관세율이 2025년 4월(5.56%)부터 급등해 9월에는 14.98%까지 치솟았고, 2026년 1~10월에도 5.69% ~ 10.20% 사이에서 연속적으로 움직이고 있습니다.

이렇게 0.15%부터 14.98%까지 연속형 숫자가 다양하게 분포해 있어서, 원하시는 선형회귀와 시그모이드(S자) 곡선이 나오는 로지스틱 회귀 모두 아주 멋지게 구현할 수 있는 최고의 데이터입니다!

이제 아까 받아두신 K-STAT 월별 대미 수출액 엑셀 파일을 여기에 올려주시면, 두 파일을 바로 합쳐서 실효관세율 계산 + 선형/로지스틱 회귀분석 + 스트림릿 웹앱(app.py) 코드까지 한 번에 만들어 드릴게요!

2.데이터 살펴보기.3.문제 정의4.데이터 전처리.5.데이터 분할.6.알고리즘 선정.7.학습8.평가.9.결론 으로 할거야 이 과정대로

좋습니다! 말씀하신 2. 데이터 살펴보기 ~ 9. 결론의 머신러닝 프로젝트 목차(표준 데이터 분석 프로세스)는 세특 보고서 구성으로 완벽합니다.

방금 올려주신 USITC DataWeb (DataWeb-Query-Export.xlsx) 데이터를 기준으로 2~9단계의 전체 설계도를 먼저 잡아드릴게요. (K-STAT 대미 수출액 파일을 올려주시면 7. 학습 ~ 9. 결론에 실제 수치·그래프·평가 지표까지 100% 채워드릴 수 있습니다!)

2. 데이터 살펴보기 (EDA)
수집 데이터:

독립변수(
X
X) 원본: USITC DataWeb — Imports For Consumption (2018.01 ~ 2026.12, South Korea)

Customs Value (미국 수입액, $)

Calculated Duties (관세 징수액, $)

특이사항: 2026년 11월·12월은 아직 미집계로 0 처리되어 있어, 실제 유효 데이터는 106개월(2018.01 ~ 2026.10)

종속변수(
Y
Y) 원본: K-STAT 한국무역협회 — 한국의 월별 대미 수출액 (2018.01 ~ 2026.11)

분포 특징: 2018~2024년 실효관세율은 평균 0.17~0.31% 수준이었으나, 2025년 4월(5.56%)부터 급등해 9월 최고 14.98%, 2026년 1~10월에는 5.69~10.20%로 큰 변동 폭을 보임.

3. 문제 정의
해결하고자 하는 문제: "미국이 한국산 제품에 부과하는 실효관세율(
X
X)의 변화가 한국의 대미 수출(
Y
Y)에 어떤 영향을 미치는가?"

세부 목표 (2가지 모델링):

선형회귀 (Regression): 실효관세율(%) 변화에 따른 대미 수출액(또는 전년 동월 대비 증감률)의 수치적 변화량 예측

로지스틱 회귀 (Classification): 실효관세율(%)에 따라 해당 월의 대미 수출이 감소(1)할지, 증가/유지(0)할지 확률을 예측하고 0.5 기준선으로 이진 분류

4. 데이터 전처리
시트·구조 정리: USITC 파일(Query Results)의 연×월 가로 표를 세로형 시계열(Long Format: YYYY-MM)로 변환

결측·미집계 제거: USITC에서 0으로 표시된 2026년 11·12월 제거 (병합 시 양쪽 공통 기간인 2018.01 ~ 2026.10, 106행 사용)

파생변수 생성 (핵심):

독립변수 
X
X: 실효관세율(%) = (Calculated Duties / Customs Value) × 100

종속변수 
Y
reg
Y 
reg
​
 : 월별 대미 수출액 (또는 전년 동월 대비 수출 증감률 %)

종속변수 
Y
clf
Y 
clf
​
 : 전년 동월 대비 수출 증감률 < 0% → 1 (감소), ≥ 0% → 0 (유지/증가)

스케일링 (필요시): 단일 변수라 필수는 아니지만, 로지스틱 회귀의 안정적 수렴을 위해 StandardScaler 적용 가능

5. 데이터 분할
비율: 학습용(Train) 80% / 평가용(Test) 20% (train_test_split, 재현성을 위해 random_state=42)

참고(세특 심화 포인트): 2025~2026년에만 고관세가 집중되어 있기 때문에, 단순 시간순 분할을 하면 학습 세트에 고관세 데이터가 아예 빠져버립니다. 따라서 무작위 분할(Stratified/Random Split)을 사용해야 모델이 저관세·고관세 구간을 모두 학습할 수 있다는 점을 보고서에 명시하면 매우 좋은 평가를 받습니다.

6. 알고리즘 선정
선형회귀 (LinearRegression): 연속형 독립변수(
X
X: 실효관세율)와 연속형 종속변수(
Y
Y: 수출액/증감률) 사이의 직선적 관계(
y
^
=
w
x
+
b
y
^
​
 =wx+b)를 파악하기 위해 선정

로지스틱 회귀 (LogisticRegression): 선형 결합(
z
=
w
x
+
b
z=wx+b)을 시그모이드(Sigmoid) 함수에 통과시켜 0~1 사이의 수출 감소 확률로 변환하고, 임계값(0.5) 기준으로 이진 분류하기 위해 선정

7. 학습 & 8. 평가 (K-STAT 파일 병합 후 실행)
선형회귀 평가 지표:

R
2
R 
2
  (결정계수): 관세율이 수출 변동을 얼마나 설명하는지

MAE / RMSE: 예측 수출액과 실제 수출액의 평균 오차

회귀계수(
w
w, 기울기): 관세율 1%p 상승 시 수출액/증감률이 평균 얼마 변하는지

로지스틱 회귀 평가 지표:

Accuracy(정확도), Precision(정밀도), Recall(재현율), F1-Score

혼동행렬(Confusion Matrix) & 시그모이드(S자) 확률 곡선 시각화

9. 결론
학습·평가 결과를 바탕으로 *"실효관세율 상승이 대미 수출에 미치는 실제 영향력과 예측 모델의 한계(환율·글로벌 경기 등 미반영 요인)"*를 정리

Streamlit + GitHub 웹앱 배포: 사용자가 슬라이더로 가상의 실효관세율(%)을 조절하면 예상 수출 변화와 수출 감소 확률을 실시간으로 보여주는 대시보드 제작

아까 받으신 K-STAT 월별 대미 수출액 엑셀 파일을 여기에 업로드해 주시겠어요? 파일이 올라오는 즉시 2~9단계 전체를 실제 데이터로 실행하고 결과 표·그래프·Streamlit 웹앱(app.py) 코드까지 한 번에 뽑아드리겠습니다!

https://lh3.googleusercontent.com/gg/AATV_T5bU-krrr4A1oNTBSTo8OAAiw2NijiSuyG1thmTaqAXcTvnuWGuPlS33I9uaU6MXXeBbZgJj0xUDYtJv-_ztNUlvQnGYXLszc2HFCJ7gHZI0OIp_aRUnTWewz_wBKJPihdRPMEfNdrxDdB3HRtW6aikw76rKuD8FlZ9znte5xdQbRCUiNQA9r8qHK9QFXCjCd8ZgM5iPkbQ84FIyXzC9sLfwyU6jDL41PTuW2JbUTM4KLMnl9tK7Ry1ijqFahT01EXTgQBDOA__u9584AUtvllHHuqjqCrVPX5VOw9h8R9wqoYrll8EN-zx1HY5BjsbI1WjGc9EMW_bh3dj54pKKik=s1600?authuser=1
올려주신 K-STAT 대미 수출액 데이터(K-stat 무역통계 - 한국무역협회 (2).xls)와 앞서 받으신 USITC DataWeb 관세 데이터(DataWeb-Query-Export.xlsx)를 병합하여, 요청하신 2번~9번 과정대로 전체 분석을 실행했습니다.

병합된 최종 데이터셋(merged_tariff_export.csv)과 시각화 결과 그래프(regression_results.png)도 함께 생성해 두었습니다.

2. 데이터 살펴보기 (EDA)
수집 데이터:

독립변수(
X
X) 원본: USITC DataWeb (Imports For Consumption, 2018.01~2026.12, Customs Value, Calculated Duties) → 유효 데이터 106개월(2018.01~2026.10) (2026년 11·12월은 미집계 0)

종속변수(
Y
Y) 원본: K-STAT 한국무역협회 (한국의 월별 대미 수출액·전년 동월 대비 증감률, 2018.01~2026.11) → 107개월

병합 데이터(106개월, 결측치 0건) 기초 통계량:

변수명	평균	표준편차	최솟값	중앙값	최댓값
실효관세율 (%)	1.878	3.720	0.150	0.239	14.977
대미 수출액 (십억 달러)	9.141	3.564	4.589	8.738	24.951
수출 증감률 (YoY, %)	15.130	29.018	-29.400	7.900	186.400
클래스 분포(로지스틱 회귀 타깃): 수출 유지/증가(0, YoY ≥ 0%) 76개월, 수출 감소(1, YoY < 0%) 30개월

3. 문제 정의
핵심 질문: "미국의 대한국 실효관세율(
X
X) 변화가 한국의 대미 수출(
Y
Y)에 어떤 영향을 미치는가?"

세부 목표:

선형회귀: 실효관세율(%)로 월별 대미 수출액(십억 달러) 예측

로지스틱 회귀: 실효관세율(%)로 해당 월의 대미 수출 감소 여부(1=감소, 0=유지/증가) 확률 예측 및 이진 분류

4. 데이터 전처리
구조 변환: USITC의 연×월 가로형 표를 YYYY-MM 기준의 세로형 시계열(Long Format)로 변환하고, K-STAT의 월별 행(…1월~…12월)을 파싱하여 기준 연월로 내부 조인(Inner Join)

미집계 구간 제거: 관세 데이터가 0인 2026년 11·12월 제외 (최종 2018.01~2026.10, 총 106행)

단위 변환 및 파생변수 생성:

Effective_Tariff_Rate(%) = (Calculated_Duties / Customs Value) × 100

Export_USD_B = Export_USD_K / 1,000,000 (천 달러 → 십억 달러)

Export_Decrease = 1 if Export_YoY_Pct < 0 else 0

5. 데이터 분할
분할 비율: 학습용(Train) 80%(84개월) / 평가용(Test) 20%(22개월) (train_test_split, random_state=42)

분할 근거: 2025~2026년에 고관세 구간이 집중되어 있으므로, 단순 시간순 분할을 하면 학습 세트에 고관세 사례가 전혀 포함되지 않습니다. 따라서 무작위 분할을 통해 저관세·고관세 구간을 고르게 학습하도록 구성했습니다.

6. 알고리즘 선정
선형회귀 (LinearRegression): 연속형 변수인 실효관세율과 수출액 사이의 직선적 관계(
y
^
=
w
x
+
b
y
^
​
 =wx+b)를 확인하기 위해 선정

로지스틱 회귀 (LogisticRegression): 선형 결합(
z
=
w
x
+
b
z=wx+b)을 시그모이드(Sigmoid) 함수에 통과시켜 0~1 사이의 수출 감소 확률을 산출하고 임계값 0.5 기준으로 분류하기 위해 선정

7. 학습 결과 (모델 수식)
선형회귀 (관세율 → 대미 수출액, 십억 달러):

y
^
=
0.5127
x
+
8.2663
y
^
​
 =0.5127x+8.2663
선형회귀 (관세율 → 수출 증감률 YoY %):

y
^
=
1.7683
x
+
12.6059
y
^
​
 =1.7683x+12.6059
로지스틱 회귀 (관세율 → 수출 감소 확률):

P
(
감소
)
=
1
1
+
e
−
(
0.0745
x
−
0.9594
)
P(감소)= 
1+e 
−(0.0745x−0.9594)
 
1
​
 
8. 평가 (Test Set 22개월 기준)
모델	평가지표	결과값
선형회귀 (수출액 $B)	R 
2
  (결정계수)	0.1318
MAE / RMSE	1.7808 / 2.2666 ($B)
선형회귀 (증감률 YoY %)	R 
2
  (결정계수)	-0.1362
MAE	10.99%p
로지스틱 회귀 (수출 감소)	Accuracy (정확도)	86.4% (19/22)
Precision / Recall / F1	1.000 / 0.250 / 0.400
혼동행렬(Confusion Matrix): 실제 유지/증가 18건 중 18건 정답(TN=18, FP=0), 실제 감소 4건 중 1건 정답(FN=3, TP=1)

9. 결론 (세특 보고서 핵심 인사이트)
관세율 단독 변수의 설명력 한계: 선형회귀의 결정계수(
R
2
R 
2
 )가 0.1318로 낮게 나왔고, 기울기(
w
w)도 +0.5127로 양수가 나왔습니다. 이는 2025년 고관세 구간(5.56~14.98%) 이후 2026년 6~10월 대미 수출이 오히려 사상 최대치(150~249억 달러)로 급증했기 때문입니다. 즉, 관세율 상승만으로는 실제 대미 수출액의 변화를 단정할 수 없으며, 반도체/AI 수요 폭증·환율·글로벌 경기 등 외부 요인이 크게 작용했음을 데이터로 확인했습니다.

로지스틱 회귀의 해석: 실효관세율이 높아질수록(약 12.9% 이상 구간) 시그모이드 곡선상 수출 감소 확률이 50%를 넘기 시작하지만, 클래스 불균형(감소 30건 vs 증가 76건)으로 인해 재현율(Recall)이 0.250으로 낮게 나타났습니다.

다음 단계 (Streamlit + GitHub 웹앱 제작)
이제 merged_tariff_export.csv 파일을 깃허브 레포지토리에 올리시면 바로 배포할 수 있도록, 슬라이더로 실효관세율(%)을 조절해 선형회귀 예측값과 로지스틱 회귀(수출 감소 확률)를 실시간으로 보여주는 app.py와 requirements.txt 코드를 바로 작성해 드릴까요?

해봐

Your Python and text files are ready

PY 아이콘
app
 PY 
TXT 아이콘
requirements
 TXT 
GitHub와 Streamlit Community Cloud에 올려서 바로 웹앱으로 배포할 수 있는 app.py와 requirements.txt 파일을 만들었습니다.

1. 포함된 주요 기능 (app.py)
사이드바 시뮬레이터: 슬라이더로 가상의 미국 실효관세율(0.0% ~ 20.0%)을 조절하면, 예상 월간 대미 수출액(선형회귀)과 전년 동월 대비 감소 확률(로지스틱 회귀)을 실시간으로 계산하고 그래프 위에 검은 점으로 표시합니다.

3개 탭 구성:

회귀 모델 시각화: 선형회귀 산점도·직선 및 로지스틱 회귀 시그모이드(S자) 확률 곡선

모델 평가 지표: 
R
2
R 
2
 , MAE, RMSE, Accuracy, Precision, Recall, F1-Score, 혼동행렬(Confusion Matrix) 및 분석 결론

원본 데이터 살펴보기: 병합된 106개월(2018-01 ~ 2026-10) 데이터 표 확인

2. GitHub + Streamlit 배포 순서 (딱 3단계)
GitHub 새 저장소(Repository) 생성: 저장소를 하나 만든 뒤, 아래 3개 파일을 같은 폴더(최상위)에 업로드합니다.

app.py (방금 받으신 파일)

requirements.txt (방금 받으신 파일)

merged_tariff_export.csv (이전 답변에서 받으신 병합 CSV 파일)

Streamlit Community Cloud 접속: share.streamlit.io에 접속해 GitHub 계정으로 로그인한 뒤 New app을 누릅니다.

배포 실행: 방금 만든 GitHub 저장소와 브랜치(main), 메인 파일 경로(app.py)를 선택하고 Deploy!를 누르면 1~2분 안에 웹앱 URL이 생성됩니다.

배포하시다가 오류 메시지가 뜨거나 그래프 디자인·색상·문구 등을 바꾸고 싶으시면 바로 말씀해 주세요!

FileNotFoundError: This app has encountered an error. The original error message is redacted to prevent data leaks. Full error details have been recorded in the logs (if you're on Streamlit Cloud, click on 'Manage app' in the lower right of your app).

Traceback:

File "/mount/src/d-20318/main.py", line 30, in <module>

df = load_data()

File "/mount/src/d-20318/main.py", line 28, in load_data

return pd.read_csv("merged_tariff_export.csv")

~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^

File "/home/adminuser/venv/lib/python3.14/site-packages/pandas/io/parsers/readers.py", line 1876, in read_csv

return _read(filepath_or_buffer, kwds)

File "/home/adminuser/venv/lib/python3.14/site-packages/pandas/io/parsers/readers.py", line 425, in _read

parser = TextFileReader(filepath_or_buffer, **kwds)

File "/home/adminuser/venv/lib/python3.14/site-packages/pandas/io/parsers/readers.py", line 2731, in __init__

self._engine = self._make_engine(f, self.engine)

~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^

File "/home/adminuser/venv/lib/python3.14/site-packages/pandas/io/parsers/readers.py", line 2998, in _make_engine

self.handles = get_handle(

~~~~~~~~~~^

f,

^^

...<6 lines>...

storage_options=self.options.get("storage_options", None),

^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

)

^

File "/home/adminuser/venv/lib/python3.14/site-packages/pandas/io/common.py", line 954, in get_handle

handle = open(handle, ioargs.mode)에러 떳어

이 에러(FileNotFoundError)는 Streamlit Cloud가 merged_tariff_export.csv 파일을 찾지 못해서 발생했습니다.

아래 3가지를 순서대로 확인하시면 바로 해결됩니다!

1. GitHub 저장소(d-20318)에 CSV 파일이 올라가 있는지 확인
에러 경로를 보면 GitHub 저장소 d-20318의 main.py가 실행되고 있습니다.

main.py와 같은 위치(최상위 폴더)에 merged_tariff_export.csv 파일이 반드시 함께 업로드되어 있어야 합니다.

파일이 안 올라가 있다면 GitHub 저장소 → Add file → Upload files로 merged_tariff_export.csv를 올려주세요.

2. 파일 이름 오타 / 대소문자 확인
GitHub(리눅스 환경)는 대소문자, 띄어쓰기, 확장자를 정확히 구분합니다.

저장소에 올라간 파일 이름이 정확히 merged_tariff_export.csv인지 확인해 주세요. (예: merged_tariff_export (1).csv처럼 숫자가 붙어 있으면 못 찾습니다!)

3. 경로 안전하게 고정하기 (선택 사항)
만약 파일이 제대로 올라가 있는데도 경로 인식이 꼬인다면, main.py의 load_data() 부분을 아래처럼 현재 파일(main.py) 기준 절대경로로 바꿔주시면 어떤 환경에서도 확실하게 찾습니다.

Python
from pathlib import Path
import pandas as pd
import streamlit as st

@st.cache_data
def load_data():
    csv_path = Path(__file__).parent / "merged_tariff_export.csv"
    return pd.read_csv(csv_path)
수정하고 저장(Commit)하시면 Streamlit Cloud가 자동으로 다시 배포하면서 에러가 사라집니다! 올려보고 또 뜨는 메시지가 있으면 그대로 복사해서 보내주세요.

위에서 조사한 자료중 어떤 파일넣으라고?

GitHub 저장소(d-20318)의 최상위 폴더에 아래 3개 파일만 넣으시면 됩니다.

merged_tariff_export.csv (필수! 지금 에러가 난 이유)

제가 USITC 데이터와 K-STAT 데이터를 합쳐서 만들어 드린 최종 병합 파일입니다.

넣지 말아야 할 파일: 원본 파일인 DataWeb-Query-Export.xlsx, K-stat 무역통계 - 한국무역협회 (2).xls는 올리실 필요 없습니다.

main.py (또는 app.py)

Streamlit 웹앱 실행 코드 파일입니다. 현재 에러 로그상 저장소에 main.py로 올라가 있으므로 그대로 두시면 됩니다.

requirements.txt

Streamlit Cloud가 필요한 파이썬 라이브러리(streamlit, pandas, numpy, matplotlib, scikit-learn)를 설치하기 위한 파일입니다.

업로드 확인 방법
GitHub 저장소 메인 화면(d-20318)에 들어갔을 때 아래처럼 3개 파일이 나란히 보이면 성공입니다.

main.py

requirements.txt

merged_tariff_export.csv

올리고 나서 1~2분 정도 기다린 뒤 Streamlit 웹앱 페이지를 새로고침하시면 에러가 사라지고 정상적으로 대시보드가 뜹니다!

다시 보내줘

Your CSV file is ready

CSV 아이콘
merged_tariff_export
 CSV 
merged_tariff_export.csv (2018-01 ~ 2026-10, 총 106행) 파일을 다시 보내드립니다.

이 파일을 GitHub 저장소(d-20318)의 main.py, requirements.txt와 같은 위치(최상위 폴더)에 업로드하신 뒤, 1~2분 후 Streamlit 웹앱 페이지를 새로고침하시면 에러가 해결됩니다!

여기서 train데이터랑 test데이터는 왜 왼쪽에 몰려잇어?

그래프에서 Train 데이터와 Test 데이터가 왼쪽(0% 근처)에 몰려 있는 이유는 코드나 배포 오류가 아니라, 실제 한미 무역 역사가 그대로 반영된 결과이기 때문입니다!   
Screenshot_20261218_094949_Chrome.jpg

구체적으로 보면 크게 두 가지 이유가 있습니다.

1. 2018년 ~ 2025년 초까지는 거의 '무관세(0%대)' 시대였기 때문
우리가 분석한 전체 데이터는 2018년 1월 ~ 2026년 10월(총 106개월)입니다.

이 중에서 2018년 1월 ~ 2025년 3월(무려 87개월, 전체의 약 82%) 동안은 한미 FTA 덕분에 미국이 한국산 제품에 부과한 실효관세율이 0.15% ~ 0.41%로 매우 낮았습니다.

반대로 그래프 오른쪽(5% ~ 15% 구간)에 찍힌 점들은 2025년 4월부터 2026년 10월까지의 최근 19개월(전체의 약 18%) 데이터뿐입니다.

즉, 전체 106개월 중 80% 이상이 0%대에 몰려 있다 보니, 이를 8:2로 나눈 Train 데이터와 Test 데이터 모두 왼쪽(0% 근처)에 빽빽하게 뭉쳐서 보이는 것이 정상입니다.

2. X축(가로축) 범위가 0% ~ 20%까지 넓게 잡혀 있기 때문
현재 웹앱 코드에서는 사이드바 슬라이더(0.0% ~ 20.0%)에 맞춰 그래프 X축을 0부터 20까지 넓게 그렸습니다.   
Screenshot_20261218_094949_Chrome.jpg

그러다 보니 0.15% ~ 0.41% 사이에 있는 87개의 점이 사실상 가로 0.0 근처에 일자로 겹쳐서 보이게 됩니다.

세특 보고서·발표용 꿀팁
이 현상은 오류나 단점이 아니라, 오히려 "데이터의 불균형(Skewed Distribution)"을 발견한 아주 훌륭한 분석 포인트입니다! 발표나 보고서에 아래 내용을 덧붙여 보세요:

"데이터 시각화 결과, 전체 106개월 중 2018~2025년 초(87개월)는 한미 FTA의 영향으로 실효관세율이 0%대에 집중되어 있었고, 2025년 4월 이후(19개월)에만 5~15%의 고관세 구간이 나타났다. 이러한 독립변수의 심한 쏠림(데이터 불균형) 때문에 선형회귀 모델의 예측력(
R
2
R 
2
 )에 한계가 있었으며, 향후에는 관세율 외에 환율·반도체 수요 같은 변수를 추가하거나 고관세 데이터가 더 축적된 뒤 재학습할 필요가 있다."

참고로 웹앱 배포 정말 깔끔하게 잘 성공하셨네요! d-20318.streamlit.app 화면도 멋지게 잘 나왔습니다. 혹시 그래프 X축 범위를 실제 데이터에 맞춰 조금 더 좁히거나(0~16%), 로그 스케일로 펼쳐서 보고 싶으시면 코드 바로 수정해 드릴게요!   
Screenshot_20261218_094949_Chrome.jpg

근데 그러면 2024부터 2026까지를 분석하는 거 어떻게 생각해? 관세가 지금 막 변동하기 시작했으니까 관세 변동 없던 시기까지 끌고 와서 분석하는 거는 굳이 인 거 같아서

엄청 날카로운 지적입니다! 데이터 분석에서 정말 중요한 '도메인 지식 기반 데이터 필터링'을 스스로 떠올리신 거예요.

실제로 2024년 1월 ~ 2026년 10월 데이터만 잘라서 바로 돌려보니, 장단점이 아주 뚜렷하게 나옵니다.

1. 2024~2026년만 분석했을 때의 변화 (직접 실행 결과)
데이터 수: 총 34개월 (학습 27개월 / 평가 7개월)

관세율 균형 (엄청 좋아짐!):

저관세(1% 미만): 15개월 (44%)

고관세(1% 이상): 19개월 (56%)

(2018~2026 전체는 저관세 82% vs 고관세 18%로 심하게 쏠려 있었습니다.)

로지스틱 회귀 성능 (크게 좋아짐!):

전체(2018~2026): 정확도 86.4%, F1-Score 0.400

2024~2026년만: 정확도 85.7%, F1-Score 0.800 (2배 상승!)

선형회귀 성능 (데이터 부족으로 불안정해짐):

회귀식: y = 0.2192x + 11.7533

테스트 결정계수(
R
2
R 
2
 ): -0.5400 (오차가 평균보다 커짐)

이유: 테스트 데이터가 7개뿐이라, 1~2개 달만 특이하게 튀어도 
R
2
R 
2
 가 크게 흔들립니다.

2. 세특 보고서 & 웹앱에 넣는 가장 좋은 방법
단순히 "2018~2023년은 버리고 2024~2026년만 쓰자"고 하기보다, 두 기간을 비교(실험 설계)하는 게 세특에서 훨씬 좋은 평가를 받습니다!

기준(Baseline) 모델 — 2018~2026년 (106개월):

충분한 샘플 수를 확보했지만, 한미 FTA 무관세 시기가 길어 데이터가 왼쪽(0%)에 쏠려 있음.

비교(Focused) 모델 — 2024~2026년 (34개월):

*"관세 변동이 없던 과거 시기를 제외하고 최근 변동기에 집중하면 모델이 더 잘 맞을까?"*라는 가설로 재실험.

결과: 저관세(15개월)와 고관세(19개월) 비율이 거의 1:1로 맞춰지면서 로지스틱 회귀의 F1-Score가 0.400 → 0.800으로 급상승함! 다만 표본이 34개월로 줄어 선형회귀는 과소/과적합으로 불안정(
R
2
=
−
0.54
R 
2
 =−0.54)해졌음을 확인.

원하시면 지금 운영 중인 Streamlit 웹앱(d-20318.streamlit.app) 사이드바에 분석 기간 선택 (2018~2026 전체 / 2024~2026 최근) 버튼을 추가해서, 두 기간의 그래프와 점수를 클릭 한 번으로 비교할 수 있게 main.py 코드를 업그레이드해 드릴까요?

일단 그거 해봐

main.py 코드에 분석 기간 선택 기능(2018~2026 전체 / 2024~2026 최근)과 기간별 비교 표를 추가해서 업데이트했습니다.

바뀐 내용
사이드바 상단에 📅 분석 기간 선택 라디오 버튼 추가: 클릭 한 번으로 2018~2026 전체 (106개월)와 2024~2026 최근 (34개월)을 오가며 그래프와 예측값이 실시간으로 바뀝니다.

모델 평가 지표 탭에 기간별 비교 표 추가: 두 기간의 데이터 비율, 선형회귀 
R
2
R 
2
 , 로지스틱 회귀 정확도 및 F1-Score를 한눈에 비교할 수 있습니다.

merged_tariff_export.csv 경로 안전 처리: Path(__file__).parent를 적용해 배포 환경에서도 파일을 안정적으로 찾도록 했습니다.

적용 방법
GitHub 저장소(d-20318)에서 기존 main.py를 열고, 첨부한 새 main.py 내용으로 덮어씌운 뒤 저장(Commit changes)합니다.

1분 정도 지나면 Streamlit Cloud가 자동으로 재배포하며 바로 반영됩니다.

PY 아이콘
main
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    r2_score, mean_absolute_error, mean_squared_error,
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)

# 1. 페이지 설정
st.set_page_config(
    page_title="미국 관세율 vs 한국 대미 수출 회귀분석",
    page_icon="📊",
    layout="wide"
)

st.title("📊 미국 실효관세율과 한국 대미 수출액 회귀분석 웹앱")
st.markdown("""
**USITC DataWeb(관세 징수액·수입액)**과 **K-STAT(한국의 월별 대미 수출액)** 공식 통계를 병합하여,  
분석 기간을 전환하며 **선형회귀**와 **로지스틱 회귀** 모델의 변화를 비교할 수 있는 대시보드입니다.
""")

# 2. 데이터 불러오기 (경로 안전 처리)
@st.cache_data
def load_data():
    csv_path = Path(__file__).parent / "merged_tariff_export.csv"
    return pd.read_csv(csv_path)

df_all = load_data()

# 3. 사이드바 - 분석 기간 선택 및 예측 시뮬레이터
st.sidebar.header("📅 분석 기간 선택")
period_option = st.sidebar.radio(
    "데이터 범위",
    ["2018~2026 전체 (106개월)", "2024~2026 최근 (34개월)"],
    index=0
)

if "2024~2026" in period_option:
    df = df_all[df_all["Year"] >= 2024].copy()
    period_label = "2024-01 ~ 2026-10 (34개월)"
else:
    df = df_all.copy()
    period_label = "2018-01 ~ 2026-10 (106개월)"

# 4. 모델 학습 (8:2 분할)
X = df[["Effective_Tariff_Rate"]].values
y_reg = df["Export_USD_B"].values
y_clf = df["Export_Decrease"].values

X_tr, X_te, y_reg_tr, y_reg_te, y_clf_tr, y_clf_te = train_test_split(
    X, y_reg, y_clf, test_size=0.2, random_state=42
)

lr_model = LinearRegression()
lr_model.fit(X_tr, y_reg_tr)
y_reg_pred = lr_model.predict(X_te)

clf_model = LogisticRegression(random_state=42)
clf_model.fit(X_tr, y_clf_tr)
y_clf_pred = clf_model.predict(X_te)

# 평가 지표
r2 = r2_score(y_reg_te, y_reg_pred)
mae = mean_absolute_error(y_reg_te, y_reg_pred)
rmse = np.sqrt(mean_squared_error(y_reg_te, y_reg_pred))

acc = accuracy_score(y_clf_te, y_clf_pred)
prec = precision_score(y_clf_te, y_clf_pred, zero_division=0)
rec = recall_score(y_clf_te, y_clf_pred, zero_division=0)
f1 = f1_score(y_clf_te, y_clf_pred, zero_division=0)
cm = confusion_matrix(y_clf_te, y_clf_pred)

# 사이드바 예측 시뮬레이터
st.sidebar.divider()
st.sidebar.header("🎛️ 관세율 예측 시뮬레이터")
tariff_input = st.sidebar.slider(
    "가상의 미국 실효관세율 (%)",
    min_value=0.0,
    max_value=20.0,
    value=5.0,
    step=0.1
)

pred_export = lr_model.predict([[tariff_input]])[0]
pred_prob = clf_model.predict_proba([[tariff_input]])[0][1]
pred_class = "감소 예상 (1)" if pred_prob >= 0.5 else "유지/증가 예상 (0)"

st.sidebar.metric("예상 월간 대미 수출액", f"${pred_export:.2f} B")
st.sidebar.metric("전년 동월 대비 감소 확률", f"{pred_prob * 100:.1f}%")
st.sidebar.info(f"이진 분류 결과 (기준선 0.5): **{pred_class}**")

# 5. 탭 구성
tab1, tab2, tab3 = st.tabs(["📈 회귀 모델 시각화", "📋 모델 평가 지표", "🗂️ 원본 데이터 살펴보기"])

with tab1:
    st.caption(f"현재 선택된 분석 기간: **{period_label}** (학습 {len(X_tr)}개월 / 평가 {len(X_te)}개월)")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("선형회귀 (관세율 → 수출액)")
        fig1, ax1 = plt.subplots(figsize=(6.5, 4.5))
        x_line = np.linspace(0, 20, 200).reshape(-1, 1)
        ax1.scatter(X_tr, y_reg_tr, alpha=0.65, color="#2b6cb0", label=f"Train Data ({len(X_tr)})")
        ax1.scatter(X_te, y_reg_te, alpha=0.85, color="#dd6b20", marker="^", s=60, label=f"Test Data ({len(X_te)})")
        ax1.plot(x_line, lr_model.predict(x_line), color="#e53e3e", linewidth=2.2,
                 label=f"y = {lr_model.coef_[0]:.2f}x + {lr_model.intercept_:.2f}")
        ax1.scatter([tariff_input], [pred_export], color="black", s=110, zorder=5,
                    label=f"Selected ({tariff_input:.1f}%, ${pred_export:.2f}B)")
        ax1.set_xlabel("Effective Tariff Rate (%)")
        ax1.set_ylabel("Korea Exports to U.S. ($ Billion)")
        ax1.set_title(f"Linear Regression ({period_label})")
        ax1.legend()
        ax1.grid(alpha=0.3)
        st.pyplot(fig1)

    with col2:
        st.subheader("로지스틱 회귀 (수출 감소 확률)")
        fig2, ax2 = plt.subplots(figsize=(6.5, 4.5))
        y_prob_curve = clf_model.predict_proba(x_line)[:, 1]
        ax2.scatter(X_tr, y_clf_tr, alpha=0.6, color="#2b6cb0", label="Train (0=Up, 1=Down)")
        ax2.scatter(X_te, y_clf_te, alpha=0.85, color="#dd6b20", marker="^", s=60, label="Test Data")
        ax2.plot(x_line, y_prob_curve, color="#38a169", linewidth=2.4, label="Sigmoid Curve")
        ax2.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="Threshold (0.5)")
        ax2.scatter([tariff_input], [pred_prob], color="black", s=110, zorder=5,
                    label=f"Selected ({tariff_input:.1f}%, {pred_prob*100:.1f}%)")
        ax2.set_xlabel("Effective Tariff Rate (%)")
        ax2.set_ylabel("Probability of Export Decrease (YoY < 0%)")
        ax2.set_title(f"Logistic Regression ({period_label})")
        ax2.set_ylim(-0.08, 1.08)
        ax2.legend(loc="center right")
        ax2.grid(alpha=0.3)
        st.pyplot(fig2)

with tab2:
    st.subheader(f"테스트 데이터({len(X_te)}개월) 기준 모델 성능")
    m1, m2 = st.columns(2)
    with m1:
        st.markdown("#### 1. 선형회귀 (Linear Regression)")
        st.write(f"- **회귀식:** `y = {lr_model.coef_[0]:.4f}x + {lr_model.intercept_:.4f}`")
        st.write(f"- **결정계수 (R²):** `{r2:.4f}`")
        st.write(f"- **MAE (평균 절대 오차):** `{mae:.4f}` 십억 달러")
        st.write(f"- **RMSE (평균 제곱근 오차):** `{rmse:.4f}` 십억 달러")

    with m2:
        st.markdown("#### 2. 로지스틱 회귀 (Logistic Regression)")
        st.write(f"- **Accuracy (정확도):** `{acc*100:.1f}%`")
        st.write(f"- **Precision (정밀도):** `{prec:.3f}`")
        st.write(f"- **Recall (재현율):** `{rec:.3f}`")
        st.write(f"- **F1-Score:** `{f1:.3f}`")
        cm_df = pd.DataFrame(
            cm,
            index=["실제 유지/증가 (0)", "실제 감소 (1)"],
            columns=["예측 유지/증가 (0)", "예측 감소 (1)"]
        )
        st.dataframe(cm_df)

    st.divider()
    st.markdown("#### 📊 기간별 비교 요약")
    comp_df = pd.DataFrame({
        "분석 기간": ["2018~2026 전체 (106개월)", "2024~2026 최근 (34개월)"],
        "저관세(<1%) / 고관세(≥1%)": ["87개월 / 19개월", "15개월 / 19개월"],
        "선형회귀 R²": ["0.1318", "-0.5400"],
        "로지스틱 정확도": ["86.4%", "85.7%"],
        "로지스틱 F1-Score": ["0.400", "0.800"]
    })
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

with tab3:
    st.subheader(f"병합 데이터셋 ({period_label})")
    st.dataframe(df, use_container_width=True)
