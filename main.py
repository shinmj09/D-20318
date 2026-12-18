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
**2018년 1월 ~ 2026년 10월(106개월)** 데이터를 바탕으로 **선형회귀**와 **로지스틱 회귀** 모델을 학습·시각화한 대시보드입니다.
""")

# 2. 데이터 불러오기
@st.cache_data
def load_data():
    return pd.read_csv("merged_tariff_export.csv")

df = load_data()

# 3. 모델 학습 (8:2 분할)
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

# 4. 사이드바 - 사용자 예측 시뮬레이터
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

st.sidebar.divider()
st.sidebar.metric("예상 월간 대미 수출액", f"${pred_export:.2f} B")
st.sidebar.metric("전년 동월 대비 감소 확률", f"{pred_prob * 100:.1f}%")
st.sidebar.info(f"이진 분류 결과 (기준선 0.5): **{pred_class}**")

# 5. 탭 구성
tab1, tab2, tab3 = st.tabs(["📈 회귀 모델 시각화", "📋 모델 평가 지표", "🗂️ 원본 데이터 살펴보기"])

with tab1:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("선형회귀 (관세율 → 수출액)")
        fig1, ax1 = plt.subplots(figsize=(6.5, 4.5))
        x_line = np.linspace(0, 20, 200).reshape(-1, 1)
        ax1.scatter(X_tr, y_reg_tr, alpha=0.65, color="#2b6cb0", label="Train Data (84)")
        ax1.scatter(X_te, y_reg_te, alpha=0.85, color="#dd6b20", marker="^", s=60, label="Test Data (22)")
        ax1.plot(x_line, lr_model.predict(x_line), color="#e53e3e", linewidth=2.2,
                 label=f"y = {lr_model.coef_[0]:.2f}x + {lr_model.intercept_:.2f}")
        ax1.scatter([tariff_input], [pred_export], color="black", s=110, zorder=5,
                    label=f"Selected ({tariff_input:.1f}%, ${pred_export:.2f}B)")
        ax1.set_xlabel("Effective Tariff Rate (%)")
        ax1.set_ylabel("Korea Exports to U.S. ($ Billion)")
        ax1.set_title("Linear Regression")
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
        ax2.set_title("Logistic Regression (Sigmoid)")
        ax2.set_ylim(-0.08, 1.08)
        ax2.legend(loc="center right")
        ax2.grid(alpha=0.3)
        st.pyplot(fig2)

with tab2:
    st.subheader("테스트 데이터(22개월) 기준 모델 성능")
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

    st.info("""
    **💡 분석 결론 및 한계:**  
    선형회귀의 R²가 `0.1318`로 낮게 나타나, 실효관세율 단독 변수만으로는 대미 수출액 변동을 충분히 설명하기 어렵습니다.
    이는 고관세 구간(2025년 이후)에도 반도체·AI 등 주력 품목 수요 및 환율·글로벌 경기 등 외부 요인이 수출에 크게 작용했기 때문입니다.
    """)
