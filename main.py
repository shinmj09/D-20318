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
    page_title="미국 관세율·환율·시차 vs 한국 대미 수출 회귀분석",
    page_icon="📊",
    layout="wide"
)

st.title("📊 미국 실효관세율·원/달러 환율·시차 변수와 한국 대미 수출액 회귀분석")
st.markdown("""
**USITC DataWeb(관세)** + **K-STAT(대미 수출액)** + **FRED DEXKOUS(원/달러 환율)** 데이터를 활용하여,  
- **모델 1 (독립변수 1개):** 관세율 단독 → **2D 직선**  
- **모델 2 (독립변수 2개):** 관세율 + 환율 → **3D 평면**  
- **모델 3 (독립변수 3개):** 관세율 + 환율 + 시차 관세율($t-k$) → **4차원 초평면 (실제값 vs 예측값 산점도)**  
세 가지 모델을 한눈에 비교하는 대시보드입니다.
""")

# 2. 데이터 불러오기 (merged_tariff_export_fx.csv 우선, 없으면 자동 병합)
@st.cache_data
def load_data():
    base_dir = Path(__file__).parent
    fx_merged_path = base_dir / "merged_tariff_export_fx.csv"
    if fx_merged_path.exists():
        df_base = pd.read_csv(fx_merged_path)
    else:
        df_raw = pd.read_csv(base_dir / "merged_tariff_export.csv")
        fx = pd.read_csv(base_dir / "DEXKOUS.csv")
        fx["YearMonth"] = fx["observation_date"].str.slice(0, 7)
        fx = fx.rename(columns={"DEXKOUS": "USD_KRW"}).dropna(subset=["USD_KRW"])[["YearMonth", "USD_KRW"]]
        df_base = pd.merge(df_raw, fx, on="YearMonth", how="inner")
    return df_base.sort_values("YearMonth").reset_index(drop=True)

df_all = load_data()

def adj_r2(r2_val, n, p):
    if n - p - 1 <= 0:
        return np.nan
    return 1 - (1 - r2_val) * (n - 1) / (n - p - 1)

def calc_vif(X_df):
    vifs = {}
    for col in X_df.columns:
        others = [c for c in X_df.columns if c != col]
        lr = LinearRegression().fit(X_df[others], X_df[col])
        r2_i = lr.score(X_df[others], X_df[col])
        vifs[col] = 1 / (1 - r2_i) if r2_i < 1 else np.inf
    return vifs

# 3. 사이드바 설정
st.sidebar.header("⚙️ 분석 설정")
lag_k = st.sidebar.selectbox("시차(Lag) 개월 수 (t-k월 관세율)", [1, 2, 3], index=0)

use_log = st.sidebar.toggle("로그 변환(Log-Log) 적용하기", value=False)
mode_label = "Log-Log (ln 변환)" if use_log else "Level-Level (원래 단위)"

# 시차 변수 생성 (기간 필터링 전에 전체 시계열에서 shift 후 결측 제거)
df_lagged = df_all.copy()
lag_col = f"Tariff_Lag{lag_k}"
df_lagged[lag_col] = df_lagged["Effective_Tariff_Rate"].shift(lag_k)
df_lagged = df_lagged.dropna(subset=[lag_col]).reset_index(drop=True)

min_ym = df_lagged["YearMonth"].min()
max_ym = df_lagged["YearMonth"].max()
n_total = len(df_lagged)

df_recent = df_lagged[df_lagged["Year"] >= 2024].copy()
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
    df = df_lagged.copy()
    period_label = f"{min_ym} ~ {max_ym} ({n_total}개월)"

# 로그 변환 안전 처리
if use_log:
    df = df[
        (df["Effective_Tariff_Rate"] > 0)
        & (df["USD_KRW"] > 0)
        & (df[lag_col] > 0)
        & (df["Export_USD_B"] > 0)
    ].copy()

# 4. 모델 학습 (8:2 분할)
if use_log:
    X1 = np.log(df[["Effective_Tariff_Rate"]].values)
    X2 = np.log(df[["Effective_Tariff_Rate", "USD_KRW"]].values)
    X3 = np.log(df[["Effective_Tariff_Rate", "USD_KRW", lag_col]].values)
    y = np.log(df["Export_USD_B"].values)
else:
    X1 = df[["Effective_Tariff_Rate"]].values
    X2 = df[["Effective_Tariff_Rate", "USD_KRW"]].values
    X3 = df[["Effective_Tariff_Rate", "USD_KRW", lag_col]].values
    y = df["Export_USD_B"].values

y_raw = df["Export_USD_B"].values
y_clf = df["Export_Decrease"].values

(
    X1_tr, X1_te,
    X2_tr, X2_te,
    X3_tr, X3_te,
    y_tr, y_te,
    y_raw_tr, y_raw_te,
    y_c_tr, y_c_te
) = train_test_split(X1, X2, X3, y, y_raw, y_clf, test_size=0.2, random_state=42)

# 세 모델 학습
m1 = LinearRegression().fit(X1_tr, y_tr)
m2 = LinearRegression().fit(X2_tr, y_tr)
m3 = LinearRegression().fit(X3_tr, y_tr)

def eval_model(model, X_te, p):
    pred_scale = model.predict(X_te)
    r2_scale = r2_score(y_te, pred_scale)
    ar2_scale = adj_r2(r2_scale, len(y_te), p)
    if use_log:
        pred_back = np.exp(pred_scale)
    else:
        pred_back = pred_scale
    r2_back = r2_score(y_raw_te, pred_back)
    mae_back = mean_absolute_error(y_raw_te, pred_back)
    rmse_back = np.sqrt(mean_squared_error(y_raw_te, pred_back))
    return pred_scale, pred_back, r2_scale, ar2_scale, r2_back, mae_back, rmse_back

p1_s, p1_b, r2_1, ar2_1, r2b_1, mae_1, rmse_1 = eval_model(m1, X1_te, 1)
p2_s, p2_b, r2_2, ar2_2, r2b_2, mae_2, rmse_2 = eval_model(m2, X2_te, 2)
p3_s, p3_b, r2_3, ar2_3, r2b_3, mae_3, rmse_3 = eval_model(m3, X3_te, 3)

# 로지스틱 회귀 (3변수 기준)
clf3 = LogisticRegression(random_state=42).fit(X3_tr, y_c_tr)
pred_c_te = clf3.predict(X3_te)
acc_c = accuracy_score(y_c_te, pred_c_te)
prec_c = precision_score(y_c_te, pred_c_te, zero_division=0)
rec_c = recall_score(y_c_te, pred_c_te, zero_division=0)
f1_c = f1_score(y_c_te, pred_c_te, zero_division=0)
cm = confusion_matrix(y_c_te, pred_c_te)

vifs3 = calc_vif(df[["Effective_Tariff_Rate", "USD_KRW", lag_col]])

# 사이드바 예측 시뮬레이터
st.sidebar.divider()
st.sidebar.header("🎛️ 예측 시뮬레이터")
tariff_in = st.sidebar.slider("당월 실효관세율 (%)", 0.5, 20.0, 5.0, 0.1)
fx_in = st.sidebar.slider("당월 원/달러 환율 (원)", 1100, 1600, 1380, 10)
lag_in = st.sidebar.slider(f"{lag_k}개월 전 실효관세율 (%)", 0.5, 20.0, 4.5, 0.1)

if use_log:
    s1 = np.exp(m1.predict([[np.log(tariff_in)]])[0])
    s2 = np.exp(m2.predict([[np.log(tariff_in), np.log(fx_in)]])[0])
    s3 = np.exp(m3.predict([[np.log(tariff_in), np.log(fx_in), np.log(lag_in)]])[0])
    sim_prob = clf3.predict_proba([[np.log(tariff_in), np.log(fx_in), np.log(lag_in)]])[0][1]
else:
    s1 = m1.predict([[tariff_in]])[0]
    s2 = m2.predict([[tariff_in, fx_in]])[0]
    s3 = m3.predict([[tariff_in, fx_in, lag_in]])[0]
    sim_prob = clf3.predict_proba([[tariff_in, fx_in, lag_in]])[0][1]

st.sidebar.metric("모델 1 (관세 단독)", f"${s1:.2f} B")
st.sidebar.metric("모델 2 (관세+환율)", f"${s2:.2f} B")
st.sidebar.metric(f"모델 3 (관세+환율+t-{lag_k}관세)", f"${s3:.2f} B")
st.sidebar.metric("수출 감소 확률 (YoY < 0%)", f"{sim_prob * 100:.1f}%")

# 5. 탭 구성
tab1, tab2, tab3, tab4 = st.tabs([
    "📐 모델별 시각화 (2D·3D·초평면)",
    "📈 실제값 vs 예측값 비교 (3개 모델)",
    "📋 평가 지표 & 회귀식 & VIF",
    "🗂️ 병합 데이터 (시차 포함)"
])

with tab1:
    st.subheader(f"독립변수 개수에 따른 회귀 모델 시각화 ({period_label} | {mode_label})")
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("**① 모델 1: 관세율 단독 (2D 직선)**")
        fig1, ax1 = plt.subplots(figsize=(6, 4.8))
        x_line = np.linspace(X1.min(), X1.max(), 100).reshape(-1, 1)
        y_line = m1.predict(x_line)
        ax1.scatter(X1_tr, y_tr, color="#2b6cb0", alpha=0.75, label="Train")
        ax1.scatter(X1_te, y_te, color="#dd6b20", marker="^", s=65, label="Test")
        ax1.plot(x_line, y_line, color="#e53e3e", linewidth=2.0, label="Regression Line")
        ax1.set_xlabel("ln(Tariff)" if use_log else "Effective Tariff Rate (%)")
        ax1.set_ylabel("ln(Export $B)" if use_log else "Export ($B)")
        ax1.set_title(f"Simple LR (1 Var) | R²={r2_1:.3f}")
        ax1.legend(); ax1.grid(alpha=0.3)
        st.pyplot(fig1)

    with col_b:
        st.markdown("**② 모델 2: 관세율 + 환율 (3D 사각형 평면)**")
        t_grid, fx_grid = np.meshgrid(
            np.linspace(X2[:, 0].min(), X2[:, 0].max(), 18),
            np.linspace(X2[:, 1].min(), X2[:, 1].max(), 18)
        )
        z_grid = m2.coef_[0] * t_grid + m2.coef_[1] * fx_grid + m2.intercept_
        fig2 = plt.figure(figsize=(6.4, 5.2))
        ax2 = fig2.add_subplot(111, projection="3d")
        ax2.scatter(X2_tr[:, 0], X2_tr[:, 1], y_tr, color="#2b6cb0", s=38, alpha=0.8, label="Train")
        ax2.scatter(X2_te[:, 0], X2_te[:, 1], y_te, color="#dd6b20", marker="^", s=58, label="Test")
        ax2.plot_surface(t_grid, fx_grid, z_grid, alpha=0.35, color="#38a169", edgecolor="none")
        ax2.set_xlabel("ln(Tariff)" if use_log else "Tariff (%)")
        ax2.set_ylabel("ln(USD/KRW)" if use_log else "USD/KRW")
        ax2.set_zlabel("ln(Export $B)" if use_log else "Export ($B)")
        ax2.set_title(f"Multiple LR (2 Vars) | R²={r2_2:.3f}")
        ax2.view_init(elev=22, azim=-55)
        ax2.legend()
        st.pyplot(fig2)

    st.divider()
    st.markdown(f"**③ 모델 3: 관세율 + 환율 + {lag_k}개월 전 관세율 (4차원 초평면 → 산점도 대체)**")
    st.caption("독립변수가 3개이므로 종속변수까지 총 4차원이 되어 도형으로 직접 그릴 수 없습니다. 대신 **실제 수출액 vs 모델 예측 수출액** 산점도로 빨간 점선(y=x)에 얼마나 모이는지 확인합니다.")

    lims3 = [min(y_raw_te.min(), p3_b.min()) - 1, max(y_raw_te.max(), p3_b.max()) + 1]
    fig3, ax3 = plt.subplots(figsize=(7.5, 4.5))
    ax3.scatter(y_raw_te, p3_b, color="#805ad5", s=75, alpha=0.88, label=f"Model 3 Test (t-{lag_k} lag)")
    ax3.plot(lims3, lims3, "r--", linewidth=1.6, label="Perfect Prediction (y=x)")
    ax3.set_xlabel("Actual Export ($B)")
    ax3.set_ylabel("Predicted Export ($B)")
    ax3.set_title(f"Multiple LR (3 Vars: Tariff + FX + Tariff_Lag{lag_k}) | R²={r2_3:.3f}, RMSE=${rmse_3:.2f}B")
    ax3.set_xlim(lims3); ax3.set_ylim(lims3)
    ax3.legend(); ax3.grid(alpha=0.3)
    st.pyplot(fig3)

with tab2:
    st.subheader(f"실제값 vs 예측값 산점도 비교 ({period_label} | {mode_label})")
    st.caption(f"학습 {len(y_tr)}개월 / 평가 {len(y_te)}개월 (원래 단위 $B 기준 비교)")

    lims_all = [
        min(y_raw_te.min(), p1_b.min(), p2_b.min(), p3_b.min()) - 1,
        max(y_raw_te.max(), p1_b.max(), p2_b.max(), p3_b.max()) + 1
    ]

    c1, c2, c3 = st.columns(3)
    items = [
        (c1, "① 모델 1 (관세 단독)", p1_b, r2_1, rmse_1, "#2b6cb0"),
        (c2, "② 모델 2 (관세+환율)", p2_b, r2_2, rmse_2, "#38a169"),
        (c3, f"③ 모델 3 (관세+환율+t-{lag_k}관세)", p3_b, r2_3, rmse_3, "#805ad5"),
    ]
    for col, title, preds, r2v, rmsev, color in items:
        with col:
            st.markdown(f"**{title}**")
            fig, ax = plt.subplots(figsize=(5, 4.2))
            ax.scatter(y_raw_te, preds, color=color, s=65, alpha=0.85)
            ax.plot(lims_all, lims_all, "r--", linewidth=1.6, label="y=x")
            ax.set_title(f"R²={r2v:.3f}, RMSE=${rmsev:.2f}B")
            ax.set_xlabel("Actual Export ($B)")
            ax.set_ylabel("Predicted Export ($B)")
            ax.set_xlim(lims_all); ax.set_ylim(lims_all)
            ax.legend(); ax.grid(alpha=0.3)
            st.pyplot(fig)

with tab3:
    st.subheader(f"테스트 데이터({len(y_te)}개월) 기준 성능 비교 — {period_label} ({mode_label})")
    comp_df = pd.DataFrame({
        "모델": [
            "모델 1 (관세율)",
            "모델 2 (관세율 + 환율)",
            f"모델 3 (관세율 + 환율 + t-{lag_k} 관세율)"
        ],
        "Test R²": [f"{r2_1:.4f}", f"{r2_2:.4f}", f"{r2_3:.4f}"],
        "Adjusted R²": [f"{ar2_1:.4f}", f"{ar2_2:.4f}", f"{ar2_3:.4f}"],
        "원래 단위($B) R²": [f"{r2b_1:.4f}", f"{r2b_2:.4f}", f"{r2b_3:.4f}"],
        "MAE ($B)": [f"{mae_1:.3f}", f"{mae_2:.3f}", f"{mae_3:.3f}"],
        "RMSE ($B)": [f"{rmse_1:.3f}", f"{rmse_2:.3f}", f"{rmse_3:.3f}"]
    })
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 회귀식 및 모델 3 다중공선성 (VIF)")
        st.write(f"- **모델 1:** `y = {m1.coef_[0]:.4f}·관세 + {m1.intercept_:.4f}`")
        st.write(f"- **모델 2:** `y = {m2.coef_[0]:.4f}·관세 + {m2.coef_[1]:.4f}·환율 + {m2.intercept_:.4f}`")
        st.write(f"- **모델 3:** `y = {m3.coef_[0]:.4f}·관세 + {m3.coef_[1]:.4f}·환율 + {m3.coef_[2]:.4f}·t-{lag_k}관세 + {m3.intercept_:.4f}`")
        st.write(
            f"- **VIF (관세 / 환율 / t-{lag_k}관세):** "
            f"`{vifs3['Effective_Tariff_Rate']:.3f}` / `{vifs3['USD_KRW']:.3f}` / `{vifs3[lag_col]:.3f}`"
        )
        if max(vifs3.values()) >= 10:
            st.warning("당월 관세율과 시차 관세율의 상관관계가 높아 VIF가 10 이상입니다 (다중공선성 주의).")

    with c2:
        st.markdown("#### 로지스틱 회귀 (모델 3 기준)")
        st.write(f"- **Accuracy:** `{acc_c*100:.1f}%` | **F1-Score:** `{f1_c:.3f}`")
        st.write(f"- **Precision:** `{prec_c:.3f}` | **Recall:** `{rec_c:.3f}`")
        cm_df = pd.DataFrame(
            cm,
            index=["실제 유지/증가 (0)", "실제 감소 (1)"],
            columns=["예측 유지/증가 (0)", "예측 감소 (1)"]
        )
        st.dataframe(cm_df)

with tab4:
    st.subheader(f"병합 데이터셋 ({period_label}, 시차 t-{lag_k} 포함)")
    st.dataframe(df, use_container_width=True)
분석 중
