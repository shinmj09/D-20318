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
    page_title="미국 관세율·환율 vs 한국 대미 수출 다중 회귀분석 (로그 변환)",
    page_icon="📊",
    layout="wide"
)

st.title("📊 미국 실효관세율·원/달러 환율과 한국 대미 수출액 회귀분석")
st.markdown("""
**USITC DataWeb(관세)** + **K-STAT(대미 수출액)** + **FRED DEXKOUS(원/달러 환율)** 데이터를 병합하여,  
**기존 다중 회귀(Level-Level)**와 **로그 변환 모델(Log-Level / Log-Log)**의 성능을 비교하는 대시보드입니다.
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

# 3. 사이드바 - 분석 기간 선택 (2018~2026 전체 vs 2024~2026 최근)
st.sidebar.header("📅 분석 기간 선택")
min_ym = df_all["YearMonth"].min()
max_ym = df_all["YearMonth"].max()
n_total = len(df_all)

df_recent = df_all[df_all["Year"] >= 2024].copy()
n_recent = len(df_recent)

period_option = st.sidebar.radio(
    "데이터 범위",
    [
        f"전체 기간 ({min_ym}~{max_ym}, {n_total}개월)",
        f"최근 변동기 (2024-01~{max_ym}, {n_recent}개월)"
    ],
    index=0
)

if "2024-01" in period_option:
    df = df_recent.copy()
    period_label = f"2024-01 ~ {max_ym} ({n_recent}개월)"
else:
    df = df_all.copy()
    period_label = f"{min_ym} ~ {max_ym} ({n_total}개월)"

# 4. 모델 학습 (8:2 분할) - 기존 / Log-Level / Log-Log
# 로그 변환을 위해 0보다 큰 값만 안전하게 처리
df = df[(df["Effective_Tariff_Rate"] > 0) & (df["USD_KRW"] > 0) & (df["Export_USD_B"] > 0)].copy()

X_raw = df[["Effective_Tariff_Rate", "USD_KRW"]].values
X_log = np.column_stack([
    np.log(df["Effective_Tariff_Rate"].values),
    np.log(df["USD_KRW"].values)
])
y_raw = df["Export_USD_B"].values
y_log = np.log(y_raw)
y_clf = df["Export_Decrease"].values

X_r_tr, X_r_te, X_l_tr, X_l_te, y_r_tr, y_r_te, y_l_tr, y_l_te, y_c_tr, y_c_te = train_test_split(
    X_raw, X_log, y_raw, y_log, y_clf, test_size=0.2, random_state=42
)

# (1) 기존 Level-Level
lr_raw = LinearRegression().fit(X_r_tr, y_r_tr)
pred_raw_te = lr_raw.predict(X_r_te)
r2_raw = r2_score(y_r_te, pred_raw_te)
ar2_raw = adj_r2(r2_raw, len(y_r_te), 2)
mae_raw = mean_absolute_error(y_r_te, pred_raw_te)
rmse_raw = np.sqrt(mean_squared_error(y_r_te, pred_raw_te))

# (2) Log-Level (종속변수 수출액만 ln 변환)
lr_ly = LinearRegression().fit(X_r_tr, y_l_tr)
pred_ly_scale = lr_ly.predict(X_r_te)
pred_ly_back = np.exp(pred_ly_scale)
r2_ly_log = r2_score(y_l_te, pred_ly_scale)
ar2_ly_log = adj_r2(r2_ly_log, len(y_r_te), 2)
r2_ly_back = r2_score(y_r_te, pred_ly_back)
mae_ly_back = mean_absolute_error(y_r_te, pred_ly_back)
rmse_ly_back = np.sqrt(mean_squared_error(y_r_te, pred_ly_back))

# (3) Log-Log (전체 변수 ln 변환)
lr_ll = LinearRegression().fit(X_l_tr, y_l_tr)
pred_ll_scale = lr_ll.predict(X_l_te)
pred_ll_back = np.exp(pred_ll_scale)
r2_ll_log = r2_score(y_l_te, pred_ll_scale)
ar2_ll_log = adj_r2(r2_ll_log, len(y_r_te), 2)
r2_ll_back = r2_score(y_r_te, pred_ll_back)
mae_ll_back = mean_absolute_error(y_r_te, pred_ll_back)
rmse_ll_back = np.sqrt(mean_squared_error(y_r_te, pred_ll_back))

# 로지스틱 회귀 (다중: 관세율 + 환율)
clf_multi = LogisticRegression(random_state=42).fit(X_r_tr, y_c_tr)
pred_c_te = clf_multi.predict(X_r_te)
acc_c = accuracy_score(y_c_te, pred_c_te)
prec_c = precision_score(y_c_te, pred_c_te, zero_division=0)
rec_c = recall_score(y_c_te, pred_c_te, zero_division=0)
f1_c = f1_score(y_c_te, pred_c_te, zero_division=0)
cm = confusion_matrix(y_c_te, pred_c_te)

vifs = calc_vif(df[["Effective_Tariff_Rate", "USD_KRW"]])

# 사이드바 시뮬레이터
st.sidebar.divider()
st.sidebar.header("🎛️ 예측 시뮬레이터")
tariff_input = st.sidebar.slider("가상의 미국 실효관세율 (%)", 0.5, 20.0, 5.0, 0.1)
fx_input = st.sidebar.slider("가상의 원/달러 환율 (원)", 1100, 1600, 1380, 10)

sim_raw = lr_raw.predict([[tariff_input, fx_input]])[0]
sim_ly = np.exp(lr_ly.predict([[tariff_input, fx_input]])[0])
sim_ll = np.exp(lr_ll.predict([[np.log(tariff_input), np.log(fx_input)]])[0])
sim_prob = clf_multi.predict_proba([[tariff_input, fx_input]])[0][1]
sim_class = "감소 예상 (1)" if sim_prob >= 0.5 else "유지/증가 예상 (0)"

st.sidebar.metric("기존 다중회귀 (Level-Level)", f"${sim_raw:.2f} B")
st.sidebar.metric("Log-Level 예상 수출액", f"${sim_ly:.2f} B")
st.sidebar.metric("Log-Log 예상 수출액", f"${sim_ll:.2f} B")
st.sidebar.metric("수출 감소 확률 (YoY < 0%)", f"{sim_prob * 100:.1f}%")
st.sidebar.info(f"이진 분류 결과 (기준선 0.5): **{sim_class}**")

# 5. 탭 구성
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 실제값 vs 예측값 비교 (로그 포함)",
    "🧊 3D 회귀 평면 (Log-Log)",
    "📋 모델 평가 지표 & 회귀식",
    "🗂️ 병합 데이터 살펴보기"
])

with tab1:
    st.subheader(f"모델별 실제값 vs 예측값 비교 ({period_label})")
    st.caption(f"학습 {len(y_r_tr)}개월 / 평가 {len(y_r_te)}개월 (로그 변환 모델은 원래 단위 $B로 복원하여 비교)")

    lims = [
        min(y_r_te.min(), pred_raw_te.min(), pred_ly_back.min(), pred_ll_back.min()) - 1,
        max(y_r_te.max(), pred_raw_te.max(), pred_ly_back.max(), pred_ll_back.max()) + 1
    ]

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**① 기존 (Level-Level)**")
        fig1, ax1 = plt.subplots(figsize=(5, 4.2))
        ax1.scatter(y_r_te, pred_raw_te, color="#2b6cb0", s=65, alpha=0.85)
        ax1.plot(lims, lims, "r--", linewidth=1.6, label="y=x")
        ax1.set_title(f"R²={r2_raw:.3f}, RMSE=${rmse_raw:.2f}B")
        ax1.set_xlabel("Actual Export ($B)")
        ax1.set_ylabel("Predicted Export ($B)")
        ax1.set_xlim(lims); ax1.set_ylim(lims)
        ax1.legend(); ax1.grid(alpha=0.3)
        st.pyplot(fig1)

    with col2:
        st.markdown("**② Log-Level (ln 수출액)**")
        fig2, ax2 = plt.subplots(figsize=(5, 4.2))
        ax2.scatter(y_r_te, pred_ly_back, color="#38a169", s=65, alpha=0.85)
        ax2.plot(lims, lims, "r--", linewidth=1.6, label="y=x")
        ax2.set_title(f"Log R²={r2_ly_log:.3f}, RMSE=${rmse_ly_back:.2f}B")
        ax2.set_xlabel("Actual Export ($B)")
        ax2.set_ylabel("Predicted Export ($B)")
        ax2.set_xlim(lims); ax2.set_ylim(lims)
        ax2.legend(); ax2.grid(alpha=0.3)
        st.pyplot(fig2)

    with col3:
        st.markdown("**③ Log-Log (전체 ln 변환)**")
        fig3, ax3 = plt.subplots(figsize=(5, 4.2))
        ax3.scatter(y_r_te, pred_ll_back, color="#dd6b20", s=65, alpha=0.85)
        ax3.plot(lims, lims, "r--", linewidth=1.6, label="y=x")
        ax3.set_title(f"Log R²={r2_ll_log:.3f}, RMSE=${rmse_ll_back:.2f}B")
        ax3.set_xlabel("Actual Export ($B)")
        ax3.set_ylabel("Predicted Export ($B)")
        ax3.set_xlim(lims); ax3.set_ylim(lims)
        ax3.legend(); ax3.grid(alpha=0.3)
        st.pyplot(fig3)

with tab2:
    st.subheader(f"Log-Log 다중 회귀 3D 평면 그래프 ({period_label})")
    st.caption("x축: ln(관세율), y축: ln(원/달러 환율), z축: ln(대미 수출액) — 로그 공간 위에서 기울기 자체가 **탄력성(%)**을 의미합니다.")

    t_grid, fx_grid = np.meshgrid(
        np.linspace(X_log[:, 0].min(), X_log[:, 0].max(), 20),
        np.linspace(X_log[:, 1].min(), X_log[:, 1].max(), 20)
    )
    z_grid = lr_ll.coef_[0] * t_grid + lr_ll.coef_[1] * fx_grid + lr_ll.intercept_

    fig3d = plt.figure(figsize=(8.5, 6))
    ax3d = fig3d.add_subplot(111, projection="3d")
    ax3d.scatter(X_l_tr[:, 0], X_l_tr[:, 1], y_l_tr, color="#2b6cb0", s=45, alpha=0.8, label="Train Data")
    ax3d.scatter(X_l_te[:, 0], X_l_te[:, 1], y_l_te, color="#dd6b20", marker="^", s=65, alpha=0.95, label="Test Data")
    ax3d.scatter([np.log(tariff_input)], [np.log(fx_input)], [np.log(sim_ll)], color="black", s=120, zorder=10, label="Selected Point")
    ax3d.plot_surface(t_grid, fx_grid, z_grid, alpha=0.35, color="#dd6b20", edgecolor="none")
    ax3d.set_xlabel("ln(Effective Tariff Rate)")
    ax3d.set_ylabel("ln(USD/KRW)")
    ax3d.set_zlabel("ln(Export $B)")
    ax3d.view_init(elev=22, azim=-55)
    ax3d.legend()
    st.pyplot(fig3d)

with tab3:
    st.subheader(f"테스트 데이터({len(y_r_te)}개월) 기준 성능 비교 — {period_label}")
    comp_df = pd.DataFrame({
        "모델": ["기존 (Level-Level)", "Log-Level (ln 수출액)", "Log-Log (전체 ln 변환)"],
        "로그 스케일 Test R²": ["-", f"{r2_ly_log:.4f}", f"{r2_ll_log:.4f}"],
        "로그 스케일 Adj R²": ["-", f"{ar2_ly_log:.4f}", f"{ar2_ll_log:.4f}"],
        "원래 단위 복원 R²": [f"{r2_raw:.4f}", f"{r2_ly_back:.4f}", f"{r2_ll_back:.4f}"],
        "MAE ($B)": [f"{mae_raw:.3f}", f"{mae_ly_back:.3f}", f"{mae_ll_back:.3f}"],
        "RMSE ($B)": [f"{rmse_raw:.3f}", f"{rmse_ly_back:.3f}", f"{rmse_ll_back:.3f}"]
    })
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 회귀식 및 다중공선성 (VIF)")
        st.write(f"- **기존:** `y = {lr_raw.coef_[0]:.4f}·관세 + {lr_raw.coef_[1]:.4f}·환율 + {lr_raw.intercept_:.4f}`")
        st.write(f"- **Log-Level:** `ln(y) = {lr_ly.coef_[0]:.4f}·관세 + {lr_ly.coef_[1]:.5f}·환율 + {lr_ly.intercept_:.4f}`")
        st.write(f"- **Log-Log:** `ln(y) = {lr_ll.coef_[0]:.4f}·ln(관세) + {lr_ll.coef_[1]:.4f}·ln(환율) + {lr_ll.intercept_:.4f}`")
        st.write(f"- **VIF (관세율 / 환율):** `{vifs['Effective_Tariff_Rate']:.3f}` / `{vifs['USD_KRW']:.3f}` (10 미만 안전)")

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
