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
    page_title="미국 관세율·환율 vs 한국 대미 수출 다중 회귀분석",
    page_icon="📊",
    layout="wide"
)

st.title("📊 미국 실효관세율·원/달러 환율과 한국 대미 수출액 회귀분석")
st.markdown("""
**USITC DataWeb(관세)** + **K-STAT(대미 수출액)** + **FRED DEXKOUS(원/달러 환율)** 데이터를 병합하여,  
**단순 회귀(관세율 단독)**와 **다중 회귀(관세율 + 환율)** 모델의 성능을 비교하는 대시보드입니다.
""")

# 2. 데이터 불러오기 (merged_tariff_export_fx.csv 우선, 없으면 자동 병합)
@st.cache_data
def load_data():
    base_dir = Path(__file__).parent
    fx_merged_path = base_dir / "merged_tariff_export_fx.csv"
    if fx_merged_path.exists():
        return pd.read_csv(fx_merged_path)
    df_base = pd.read_csv(base_dir / "merged_tariff_export.csv")
    fx = pd.read_csv(base_dir / "DEXKOUS.csv")
    fx["YearMonth"] = fx["observation_date"].str.slice(0, 7)
    fx = fx.rename(columns={"DEXKOUS": "USD_KRW"}).dropna(subset=["USD_KRW"])[["YearMonth", "USD_KRW"]]
    return pd.merge(df_base, fx, on="YearMonth", how="inner").sort_values("YearMonth").reset_index(drop=True)

df_all = load_data()

def adj_r2(r2_val, n, p):
    return 1 - (1 - r2_val) * (n - 1) / (n - p - 1)

def calc_vif(X_df):
    vifs = {}
    for col in X_df.columns:
        others = [c for c in X_df.columns if c != col]
        lr = LinearRegression().fit(X_df[others], X_df[col])
        r2_i = lr.score(X_df[others], X_df[col])
        vifs[col] = 1 / (1 - r2_i) if r2_i < 1 else np.inf
    return vifs

# 3. 사이드바 - 분석 기간 선택 및 시뮬레이터
st.sidebar.header("📅 분석 기간 선택")
period_option = st.sidebar.radio(
    "데이터 범위",
    ["2021-12~2026-10 전체 (59개월)", "2024-01~2026-10 최근 (34개월)"],
    index=0
)

if "2024-01" in period_option:
    df = df_all[df_all["Year"] >= 2024].copy()
    period_label = "2024-01 ~ 2026-10 (34개월)"
else:
    df = df_all.copy()
    period_label = "2021-12 ~ 2026-10 (59개월)"

# 4. 모델 학습 (8:2 분할)
X_simple = df[["Effective_Tariff_Rate"]].values
X_multi = df[["Effective_Tariff_Rate", "USD_KRW"]].values
y_reg = df["Export_USD_B"].values
y_clf = df["Export_Decrease"].values

X_s_tr, X_s_te, X_m_tr, X_m_te, y_reg_tr, y_reg_te, y_clf_tr, y_clf_te = train_test_split(
    X_simple, X_multi, y_reg, y_clf, test_size=0.2, random_state=42
)

# 단순 선형회귀
lr_simple = LinearRegression().fit(X_s_tr, y_reg_tr)
pred_s_te = lr_simple.predict(X_s_te)
r2_s = r2_score(y_reg_te, pred_s_te)
ar2_s = adj_r2(r2_s, len(y_reg_te), 1)
mae_s = mean_absolute_error(y_reg_te, pred_s_te)
rmse_s = np.sqrt(mean_squared_error(y_reg_te, pred_s_te))

# 다중 선형회귀
lr_multi = LinearRegression().fit(X_m_tr, y_reg_tr)
pred_m_te = lr_multi.predict(X_m_te)
r2_m = r2_score(y_reg_te, pred_m_te)
ar2_m = adj_r2(r2_m, len(y_reg_te), 2)
mae_m = mean_absolute_error(y_reg_te, pred_m_te)
rmse_m = np.sqrt(mean_squared_error(y_reg_te, pred_m_te))

# 로지스틱 회귀 (다중)
clf_multi = LogisticRegression(random_state=42).fit(X_m_tr, y_clf_tr)
pred_c_te = clf_multi.predict(X_m_te)
acc_c = accuracy_score(y_clf_te, pred_c_te)
prec_c = precision_score(y_clf_te, pred_c_te, zero_division=0)
rec_c = recall_score(y_clf_te, pred_c_te, zero_division=0)
f1_c = f1_score(y_clf_te, pred_c_te, zero_division=0)
cm = confusion_matrix(y_clf_te, pred_c_te)

vifs = calc_vif(df[["Effective_Tariff_Rate", "USD_KRW"]])

# 사이드바 시뮬레이터
st.sidebar.divider()
st.sidebar.header("🎛️ 예측 시뮬레이터")
tariff_input = st.sidebar.slider("가상의 미국 실효관세율 (%)", 0.0, 20.0, 5.0, 0.1)
fx_input = st.sidebar.slider("가상의 원/달러 환율 (원)", 1150, 1600, 1380, 10)

pred_exp_s = lr_simple.predict([[tariff_input]])[0]
pred_exp_m = lr_multi.predict([[tariff_input, fx_input]])[0]
pred_prob = clf_multi.predict_proba([[tariff_input, fx_input]])[0][1]
pred_class = "감소 예상 (1)" if pred_prob >= 0.5 else "유지/증가 예상 (0)"

st.sidebar.metric("단순 회귀 예상 수출액 (관세율만)", f"${pred_exp_s:.2f} B")
st.sidebar.metric("다중 회귀 예상 수출액 (관세+환율)", f"${pred_exp_m:.2f} B")
st.sidebar.metric("수출 감소 확률 (YoY < 0%)", f"{pred_prob * 100:.1f}%")
st.sidebar.info(f"이진 분류 결과 (기준선 0.5): **{pred_class}**")

# 5. 탭 구성
tab1, tab2, tab3, tab4 = st.tabs([
    "🧊 3D 회귀 평면",
    "📈 실제값 vs 예측값 비교",
    "📋 모델 평가 지표 & VIF",
    "🗂️ 병합 데이터 살펴보기"
])

with tab1:
    st.subheader(f"다중 회귀 3D 평면 그래프 ({period_label})")
    st.caption("단순 회귀가 2D 직선이라면, 독립변수가 2개인 다중 회귀는 3D 공간 위에 **사각형 모양의 평면(Plane)**으로 나타납니다.")
    t_grid, fx_grid = np.meshgrid(
        np.linspace(df["Effective_Tariff_Rate"].min(), df["Effective_Tariff_Rate"].max(), 20),
        np.linspace(df["USD_KRW"].min(), df["USD_KRW"].max(), 20)
    )
    z_grid = lr_multi.coef_[0] * t_grid + lr_multi.coef_[1] * fx_grid + lr_multi.intercept_

    fig3d = plt.figure(figsize=(8.5, 6))
    ax3d = fig3d.add_subplot(111, projection="3d")
    ax3d.scatter(X_m_tr[:, 0], X_m_tr[:, 1], y_reg_tr, color="#2b6cb0", s=45, alpha=0.8, label="Train Data")
    ax3d.scatter(X_m_te[:, 0], X_m_te[:, 1], y_reg_te, color="#dd6b20", marker="^", s=65, alpha=0.95, label="Test Data")
    ax3d.scatter([tariff_input], [fx_input], [pred_exp_m], color="black", s=120, zorder=10, label="Selected Point")
    ax3d.plot_surface(t_grid, fx_grid, z_grid, alpha=0.35, color="#38a169", edgecolor="none")
    ax3d.set_xlabel("Effective Tariff Rate (%)")
    ax3d.set_ylabel("USD/KRW Exchange Rate")
    ax3d.set_zlabel("Korea Exports to U.S. ($B)")
    ax3d.view_init(elev=22, azim=-55)
    ax3d.legend()
    st.pyplot(fig3d)

with tab2:
    st.caption(f"현재 분석 기간: **{period_label}** (학습 {len(y_reg_tr)}개월 / 평가 {len(y_reg_te)}개월)")
    col1, col2 = st.columns(2)

    lims = [
        min(y_reg_te.min(), pred_s_te.min(), pred_m_te.min()) - 1,
        max(y_reg_te.max(), pred_s_te.max(), pred_m_te.max()) + 1
    ]

    with col1:
        st.subheader("단순 회귀 (관세율 단독)")
        fig1, ax1 = plt.subplots(figsize=(6, 4.5))
        ax1.scatter(y_reg_te, pred_s_te, color="#2b6cb0", alpha=0.85, s=70)
        ax1.plot(lims, lims, "r--", linewidth=1.8, label="Perfect Prediction (y=x)")
        ax1.set_title(f"Simple LR | R²={r2_s:.3f}, RMSE=${rmse_s:.2f}B")
        ax1.set_xlabel("Actual Export ($ Billion)")
        ax1.set_ylabel("Predicted Export ($ Billion)")
        ax1.set_xlim(lims)
        ax1.set_ylim(lims)
        ax1.legend()
        ax1.grid(alpha=0.3)
        st.pyplot(fig1)

    with col2:
        st.subheader("다중 회귀 (관세율 + 원/달러 환율)")
        fig2, ax2 = plt.subplots(figsize=(6, 4.5))
        ax2.scatter(y_reg_te, pred_m_te, color="#38a169", alpha=0.85, s=70)
        ax2.plot(lims, lims, "r--", linewidth=1.8, label="Perfect Prediction (y=x)")
        ax2.set_title(f"Multiple LR | R²={r2_m:.3f}, RMSE=${rmse_m:.2f}B")
        ax2.set_xlabel("Actual Export ($ Billion)")
        ax2.set_ylabel("Predicted Export ($ Billion)")
        ax2.set_xlim(lims)
        ax2.set_ylim(lims)
        ax2.legend()
        ax2.grid(alpha=0.3)
        st.pyplot(fig2)

with tab3:
    st.subheader(f"테스트 데이터({len(y_reg_te)}개월) 기준 성능 비교")
    comp_df = pd.DataFrame({
        "모델": ["단순 회귀 (관세율)", "다중 회귀 (관세율 + 환율)"],
        "Test R²": [f"{r2_s:.4f}", f"{r2_m:.4f}"],
        "Adjusted R²": [f"{ar2_s:.4f}", f"{ar2_m:.4f}"],
        "MAE ($B)": [f"{mae_s:.3f}", f"{mae_m:.3f}"],
        "RMSE ($B)": [f"{rmse_s:.3f}", f"{rmse_m:.3f}"]
    })
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 회귀식 및 다중공선성 (VIF)")
        st.write(f"- **단순:** `y = {lr_simple.coef_[0]:.4f}·관세율 + {lr_simple.intercept_:.4f}`")
        st.write(f"- **다중:** `y = {lr_multi.coef_[0]:.4f}·관세율 + {lr_multi.coef_[1]:.4f}·환율 + {lr_multi.intercept_:.4f}`")
        st.write(f"- **VIF (관세율 / 환율):** `{vifs['Effective_Tariff_Rate']:.3f}` / `{vifs['USD_KRW']:.3f}` (10 미만으로 안전)")

    with c2:
        st.markdown("#### 로지스틱 회귀 (다중: 관세율 + 환율)")
        st.write(f"- **Accuracy:** `{acc_c*100:.1f}%` | **F1-Score:** `{f1_c:.3f}`")
        st.write(f"- **Precision:** `{prec_c:.3f}` | **Recall:** `{rec_c:.3f}`")
        cm_df = pd.DataFrame(
            cm,
            index=["실제 유지/증가 (0)", "실제 감소 (1)"],
            columns=["예측 유지/증가 (0)", "예측 감소 (1)"]
        )
        st.dataframe(cm_df)

with tab4:
    st.subheader(f"병합 데이터셋 ({period_label})")
    st.dataframe(df, use_container_width=True)
