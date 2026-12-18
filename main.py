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
    page_title="미국 관세율·환율·시차 vs 한국 대미 수출 회귀분석 (기간별 비교)",
    page_icon="📊",
    layout="wide"
)

st.title("📊 미국 실효관세율·원/달러 환율·시차 변수와 한국 대미 수출액 회귀분석")
st.markdown("""
- **모델 1 (독립변수 1개):** 관세율 단독 (원본 데이터 그대로 사용) → **2D 직선**  
- **모델 2 (독립변수 2개):** 관세율 + 환율 (원본 데이터 그대로 사용) → **3D 평면**  
- **모델 3 (독립변수 3개):** 관세율 + 환율 + 시차 관세율($t-k$) (모델 3에만 시차 결측 제거 적용) → **4차원 초평면 (실제값 vs 예측값 산점도)**  

위 3가지 모델을 **전체 기간(원본)**과 **2024년 이후(최근 변동기)** 두 버전으로 각각 독립적으로 학습·비교합니다.
""")

# 2. 데이터 불러오기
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
lag_k = st.sidebar.selectbox("모델 3 시차(Lag) 개월 수 (t-k월 관세율)", [1, 2, 3], index=0)
use_log = st.sidebar.toggle("로그 변환(Log-Log) 적용하기", value=True)
mode_label = "Log-Log (ln 변환)" if use_log else "Level-Level (원래 단위)"
lag_col = f"Tariff_Lag{lag_k}"

# 4. 기간별 독립 학습/평가 함수
# (모델 1·2는 시차 결측 제거 전 원본 데이터 사용, 모델 3만 시차 결측 제거 데이터 사용)
def fit_period_models(df_base_all, is_recent=False):
    # 전체 시계열에서 미리 시차 열 생성 (2024년 필터링 시 2024-01의 직전 달을 2023-12에서 가져오기 위함)
    df_with_lag = df_base_all.copy()
    df_with_lag[lag_col] = df_with_lag["Effective_Tariff_Rate"].shift(lag_k)

    if is_recent:
        df_12 = df_base_all[df_base_all["Year"] >= 2024].copy().reset_index(drop=True)
        df_3 = df_with_lag[df_with_lag["Year"] >= 2024].dropna(subset=[lag_col]).copy().reset_index(drop=True)
    else:
        df_12 = df_base_all.copy().reset_index(drop=True)
        df_3 = df_with_lag.dropna(subset=[lag_col]).copy().reset_index(drop=True)

    if use_log:
        df_12 = df_12[
            (df_12["Effective_Tariff_Rate"] > 0)
            & (df_12["USD_KRW"] > 0)
            & (df_12["Export_USD_B"] > 0)
        ].copy().reset_index(drop=True)
        df_3 = df_3[
            (df_3["Effective_Tariff_Rate"] > 0)
            & (df_3["USD_KRW"] > 0)
            & (df_3[lag_col] > 0)
            & (df_3["Export_USD_B"] > 0)
        ].copy().reset_index(drop=True)

    # 모델 1 & 모델 2 (시차 미적용 원본 데이터셋 기준)
    X1 = np.log(df_12[["Effective_Tariff_Rate"]].values) if use_log else df_12[["Effective_Tariff_Rate"]].values
    X2 = np.log(df_12[["Effective_Tariff_Rate", "USD_KRW"]].values) if use_log else df_12[["Effective_Tariff_Rate", "USD_KRW"]].values
    y12 = np.log(df_12["Export_USD_B"].values) if use_log else df_12["Export_USD_B"].values
    y12_raw = df_12["Export_USD_B"].values

    X1_tr, X1_te, X2_tr, X2_te, y12_tr, y12_te, y12r_tr, y12r_te = train_test_split(
        X1, X2, y12, y12_raw, test_size=0.2, random_state=42
    )

    m1 = LinearRegression().fit(X1_tr, y12_tr)
    m2 = LinearRegression().fit(X2_tr, y12_tr)

    # 모델 3 (시차 적용 데이터셋 기준)
    X3 = np.log(df_3[["Effective_Tariff_Rate", "USD_KRW", lag_col]].values) if use_log else df_3[["Effective_Tariff_Rate", "USD_KRW", lag_col]].values
    y3 = np.log(df_3["Export_USD_B"].values) if use_log else df_3["Export_USD_B"].values
    y3_raw = df_3["Export_USD_B"].values
    y3_clf = df_3["Export_Decrease"].values

    X3_tr, X3_te, y3_tr, y3_te, y3r_tr, y3r_te, y3c_tr, y3c_te = train_test_split(
        X3, y3, y3_raw, y3_clf, test_size=0.2, random_state=42
    )

    m3 = LinearRegression().fit(X3_tr, y3_tr)
    clf3 = LogisticRegression(random_state=42).fit(X3_tr, y3c_tr)

    def eval_m(model, X_te, y_te_s, y_te_r, p):
        ps = model.predict(X_te)
        r2_s = r2_score(y_te_s, ps)
        ar2_s = adj_r2(r2_s, len(y_te_s), p)
        pb = np.exp(ps) if use_log else ps
        r2_b = r2_score(y_te_r, pb)
        mae_b = mean_absolute_error(y_te_r, pb)
        rmse_b = np.sqrt(mean_squared_error(y_te_r, pb))
        return {"pred_s": ps, "pred_b": pb, "r2": r2_s, "ar2": ar2_s, "r2_b": r2_b, "mae": mae_b, "rmse": rmse_b}

    e1 = eval_m(m1, X1_te, y12_te, y12r_te, 1)
    e2 = eval_m(m2, X2_te, y12_te, y12r_te, 2)
    e3 = eval_m(m3, X3_te, y3_te, y3r_te, 3)

    pred_c = clf3.predict(X3_te)
    clf_res = {
        "acc": accuracy_score(y3c_te, pred_c),
        "prec": precision_score(y3c_te, pred_c, zero_division=0),
        "rec": recall_score(y3c_te, pred_c, zero_division=0),
        "f1": f1_score(y3c_te, pred_c, zero_division=0),
        "cm": confusion_matrix(y3c_te, pred_c)
    }

    return {
        "df_12": df_12, "df_3": df_3,
        "X1": X1, "X2": X2, "X3": X3,
        "X1_tr": X1_tr, "X1_te": X1_te,
        "X2_tr": X2_tr, "X2_te": X2_te,
        "y12_tr": y12_tr, "y12_te": y12_te, "y12r_te": y12r_te,
        "y3_tr": y3_tr, "y3_te": y3_te, "y3r_te": y3r_te,
        "m1": m1, "m2": m2, "m3": m3, "clf3": clf3,
        "e1": e1, "e2": e2, "e3": e3,
        "clf_res": clf_res,
        "vifs3": calc_vif(df_3[["Effective_Tariff_Rate", "USD_KRW", lag_col]])
    }

res_full = fit_period_models(df_all, is_recent=False)
res_2024 = fit_period_models(df_all, is_recent=True)

min_ym = df_all["YearMonth"].min()
max_ym = df_all["YearMonth"].max()

# 5. 사이드바 시뮬레이터 (전체 기간 기준 / 2024 이후 기준 동시 표시)
st.sidebar.divider()
st.sidebar.header("🎛️ 예측 시뮬레이터")
tariff_in = st.sidebar.slider("당월 실효관세율 (%)", 0.5, 20.0, 5.0, 0.1)
fx_in = st.sidebar.slider("당월 원/달러 환율 (원)", 1100, 1600, 1380, 10)
lag_in = st.sidebar.slider(f"{lag_k}개월 전 실효관세율 (%)", 0.5, 20.0, 4.5, 0.1)

def predict_sim(res):
    if use_log:
        s1 = np.exp(res["m1"].predict([[np.log(tariff_in)]])[0])
        s2 = np.exp(res["m2"].predict([[np.log(tariff_in), np.log(fx_in)]])[0])
        s3 = np.exp(res["m3"].predict([[np.log(tariff_in), np.log(fx_in), np.log(lag_in)]])[0])
    else:
        s1 = res["m1"].predict([[tariff_in]])[0]
        s2 = res["m2"].predict([[tariff_in, fx_in]])[0]
        s3 = res["m3"].predict([[tariff_in, fx_in, lag_in]])[0]
    return s1, s2, s3

fs1, fs2, fs3 = predict_sim(res_full)
rs1, rs2, rs3 = predict_sim(res_2024)

st.sidebar.markdown("**전체 기간 예상 수출액**")
st.sidebar.write(f"M1: `${fs1:.2f}B` | M2: `${fs2:.2f}B` | M3: `${fs3:.2f}B`")
st.sidebar.markdown("**2024~ 예상 수출액**")
st.sidebar.write(f"M1: `${rs1:.2f}B` | M2: `${rs2:.2f}B` | M3: `${rs3:.2f}B`")

# 6. 화면 렌더링 함수 (전체 기간 / 2024~ 각각 동일 구조로 출력)
def render_period_view(res, title_label):
    st.caption(
        f"모드: **{mode_label}** | "
        f"모델 1·2 데이터: **{len(res['df_12'])}개월** (시차 미적용 원본) | "
        f"모델 3 데이터: **{len(res['df_3'])}개월** (t-{lag_k} 시차 적용)"
    )

    # (1) 평가 지표 표
    comp_df = pd.DataFrame({
        "모델": [
            f"모델 1 (관세 단독, n={len(res['df_12'])})",
            f"모델 2 (관세+환율, n={len(res['df_12'])})",
            f"모델 3 (관세+환율+t-{lag_k}관세, n={len(res['df_3'])})"
        ],
        "Test R²": [f"{res['e1']['r2']:.4f}", f"{res['e2']['r2']:.4f}", f"{res['e3']['r2']:.4f}"],
        "Adjusted R²": [f"{res['e1']['ar2']:.4f}", f"{res['e2']['ar2']:.4f}", f"{res['e3']['ar2']:.4f}"],
        "원래 단위($B) R²": [f"{res['e1']['r2_b']:.4f}", f"{res['e2']['r2_b']:.4f}", f"{res['e3']['r2_b']:.4f}"],
        "MAE ($B)": [f"{res['e1']['mae']:.3f}", f"{res['e2']['mae']:.3f}", f"{res['e3']['mae']:.3f}"],
        "RMSE ($B)": [f"{res['e1']['rmse']:.3f}", f"{res['e2']['rmse']:.3f}", f"{res['e3']['rmse']:.3f}"]
    })
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    # (2) 3개 모델 시각화 (1변수 2D 직선, 2변수 3D 평면, 3변수 산점도)
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**① 모델 1: 관세 단독 (2D 직선)**")
        fig1, ax1 = plt.subplots(figsize=(5, 4.2))
        x_line = np.linspace(res["X1"].min(), res["X1"].max(), 100).reshape(-1, 1)
        y_line = res["m1"].predict(x_line)
        ax1.scatter(res["X1_tr"], res["y12_tr"], color="#2b6cb0", alpha=0.75, label="Train")
        ax1.scatter(res["X1_te"], res["y12_te"], color="#dd6b20", marker="^", s=55, label="Test")
        ax1.plot(x_line, y_line, color="#e53e3e", linewidth=1.8, label="Line")
        ax1.set_xlabel("ln(Tariff)" if use_log else "Tariff (%)")
        ax1.set_ylabel("ln(Export $B)" if use_log else "Export ($B)")
        ax1.set_title(f"R²={res['e1']['r2']:.3f} | RMSE=${res['e1']['rmse']:.2f}B")
        ax1.legend(); ax1.grid(alpha=0.3)
        st.pyplot(fig1)

    with col2:
        st.markdown("**② 모델 2: 관세 + 환율 (3D 평면)**")
        t_grid, fx_grid = np.meshgrid(
            np.linspace(res["X2"][:, 0].min(), res["X2"][:, 0].max(), 16),
            np.linspace(res["X2"][:, 1].min(), res["X2"][:, 1].max(), 16)
        )
        z_grid = res["m2"].coef_[0] * t_grid + res["m2"].coef_[1] * fx_grid + res["m2"].intercept_
        fig2 = plt.figure(figsize=(5.3, 4.4))
        ax2 = fig2.add_subplot(111, projection="3d")
        ax2.scatter(res["X2_tr"][:, 0], res["X2_tr"][:, 1], res["y12_tr"], color="#2b6cb0", s=32, alpha=0.8)
        ax2.scatter(res["X2_te"][:, 0], res["X2_te"][:, 1], res["y12_te"], color="#dd6b20", marker="^", s=50)
        ax2.plot_surface(t_grid, fx_grid, z_grid, alpha=0.35, color="#38a169", edgecolor="none")
        ax2.set_xlabel("ln(Tariff)" if use_log else "Tariff")
        ax2.set_ylabel("ln(FX)" if use_log else "FX")
        ax2.set_zlabel("ln(Exp)" if use_log else "Exp($B)")
        ax2.set_title(f"R²={res['e2']['r2']:.3f} | RMSE=${res['e2']['rmse']:.2f}B")
        ax2.view_init(elev=22, azim=-55)
        st.pyplot(fig2)

    with col3:
        st.markdown(f"**③ 모델 3: +t-{lag_k}관세 (초평면 → 산점도)**")
        y3r = res["y3r_te"]
        p3b = res["e3"]["pred_b"]
        lims = [min(y3r.min(), p3b.min()) - 1, max(y3r.max(), p3b.max()) + 1]
        fig3, ax3 = plt.subplots(figsize=(5, 4.2))
        ax3.scatter(y3r, p3b, color="#805ad5", s=65, alpha=0.88, label="Test")
        ax3.plot(lims, lims, "r--", linewidth=1.6, label="y=x")
        ax3.set_xlabel("Actual Export ($B)")
        ax3.set_ylabel("Predicted Export ($B)")
        ax3.set_title(f"R²={res['e3']['r2']:.3f} | RMSE=${res['e3']['rmse']:.2f}B")
        ax3.set_xlim(lims); ax3.set_ylim(lims)
        ax3.legend(); ax3.grid(alpha=0.3)
        st.pyplot(fig3)

    # (3) 회귀식 & VIF & 로지스틱
    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("#### 회귀식 및 모델 3 VIF")
        m1, m2, m3 = res["m1"], res["m2"], res["m3"]
        st.write(f"- **모델 1:** `y = {m1.coef_[0]:.4f}·관세 + {m1.intercept_:.4f}`")
        st.write(f"- **모델 2:** `y = {m2.coef_[0]:.4f}·관세 + {m2.coef_[1]:.4f}·환율 + {m2.intercept_:.4f}`")
        st.write(f"- **모델 3:** `y = {m3.coef_[0]:.4f}·관세 + {m3.coef_[1]:.4f}·환율 + {m3.coef_[2]:.4f}·t-{lag_k}관세 + {m3.intercept_:.4f}`")
        vifs = res["vifs3"]
        st.write(
            f"- **모델 3 VIF (관세 / 환율 / t-{lag_k}관세):** "
            f"`{vifs['Effective_Tariff_Rate']:.3f}` / `{vifs['USD_KRW']:.3f}` / `{vifs[lag_col]:.3f}`"
        )
        if max(vifs.values()) >= 10:
            st.warning("당월 관세율과 시차 관세율의 상관관계가 높아 VIF가 10 이상입니다.")

    with c_right:
        st.markdown("#### 로지스틱 회귀 (모델 3 기준)")
        cr = res["clf_res"]
        st.write(f"- **Accuracy:** `{cr['acc']*100:.1f}%` | **F1-Score:** `{cr['f1']:.3f}`")
        st.write(f"- **Precision:** `{cr['prec']:.3f}` | **Recall:** `{cr['rec']:.3f}`")
        cm_df = pd.DataFrame(
            cr["cm"],
            index=["실제 유지/증가 (0)", "실제 감소 (1)"],
            columns=["예측 유지/증가 (0)", "예측 감소 (1)"]
        )
        st.dataframe(cm_df)

# 7. 메인 탭: 원본 전체 기간 vs 2024년 이후 각각 분리 표시
tab_full, tab_2024, tab_data = st.tabs([
    f"🌐 버전 1: 전체 기간 ({min_ym} ~ {max_ym})",
    f"📅 버전 2: 최근 변동기 (2024-01 ~ {max_ym})",
    "🗂️ 데이터셋 확인"
])

with tab_full:
    st.subheader(f"버전 1 — 전체 기간 ({min_ym} ~ {max_ym})")
    render_period_view(res_full, "전체 기간")

with tab_2024:
    st.subheader(f"버전 2 — 최근 변동기 (2024-01 ~ {max_ym})")
    render_period_view(res_2024, "2024년 이후")

with tab_data:
    st.subheader("전체 기간 데이터셋 (시차 열 포함)")
    df_show = df_all.copy()
    df_show[lag_col] = df_show["Effective_Tariff_Rate"].shift(lag_k)
    st.dataframe(df_show, use_container_width=True)
