from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    r2_score, mean_absolute_error, mean_squared_error,
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)

# 1. 페이지 설정
st.set_page_config(
    page_title="미국 관세율·환율·산업생산지수 vs 한국 대미 수출 회귀분석",
    page_icon="📊",
    layout="wide"
)

st.title("📊 미국 실효관세율·원/달러 환율·미국 산업생산지수(INDPRO)와 한국 대미 수출액 분석")
st.markdown("""
- **모델 1 (독립변수 1개):** 실효관세율 단독 → **2D 직선**  
- **모델 2 (독립변수 2개):** 실효관세율 + 원/달러 환율 → **3D 평면**  
- **모델 3 (독립변수 3개):** 실효관세율 + 원/달러 환율 + **미국 산업생산지수(INDPRO)** → **실제값 vs 예측값 산점도**  

시차 변수(`t-k`)는 제거하고, 표본 수 부족에 따른 평가 흔들림을 보완하기 위해 **5-Fold 교차검증 평균 $R^2$**를 함께 제공합니다.
""")

# 2. 데이터 불러오기 및 병합 (INDPRO.csv 자동 병합)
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

    indpro_path = base_dir / "INDPRO.csv"
    if not indpro_path.exists():
        st.error("저장소에 `INDPRO.csv` 파일이 없습니다. FRED에서 내려받은 `INDPRO.csv`를 업로드해 주세요.")
        st.stop()

    ip = pd.read_csv(indpro_path)
    # FRED CSV 날짜 열 이름 자동 대응 (observation_date 또는 DATE)
    date_col = "observation_date" if "observation_date" in ip.columns else ip.columns[0]
    val_col = "INDPRO" if "INDPRO" in ip.columns else ip.columns[1]
    ip["YearMonth"] = ip[date_col].astype(str).str.slice(0, 7)
    ip["INDPRO"] = pd.to_numeric(ip[val_col], errors="coerce")
    ip = ip.dropna(subset=["INDPRO"])[["YearMonth", "INDPRO"]]

    df_merged = pd.merge(df_base, ip, on="YearMonth", how="inner")
    if "Year" not in df_merged.columns:
        df_merged["Year"] = df_merged["YearMonth"].str.slice(0, 4).astype(int)
    return df_merged.sort_values("YearMonth").reset_index(drop=True)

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
use_log = st.sidebar.toggle("로그 변환(Log-Log) 적용하기", value=True)
mode_label = "Log-Log (ln 변환)" if use_log else "Level-Level (원래 단위)"
cv_folds = st.sidebar.slider("교차검증 폴드 수 (K-Fold)", min_value=3, max_value=10, value=5, step=1)

# 4. 기간별 독립 학습/평가 함수
def fit_period_models(df_base_all, is_recent=False):
    if is_recent:
        df = df_base_all[df_base_all["Year"] >= 2024].copy().reset_index(drop=True)
    else:
        df = df_base_all.copy().reset_index(drop=True)

    if use_log:
        df = df[
            (df["Effective_Tariff_Rate"] > 0)
            & (df["USD_KRW"] > 0)
            & (df["INDPRO"] > 0)
            & (df["Export_USD_B"] > 0)
        ].copy().reset_index(drop=True)

    X1 = np.log(df[["Effective_Tariff_Rate"]].values) if use_log else df[["Effective_Tariff_Rate"]].values
    X2 = np.log(df[["Effective_Tariff_Rate", "USD_KRW"]].values) if use_log else df[["Effective_Tariff_Rate", "USD_KRW"]].values
    X3 = np.log(df[["Effective_Tariff_Rate", "USD_KRW", "INDPRO"]].values) if use_log else df[["Effective_Tariff_Rate", "USD_KRW", "INDPRO"]].values
    y = np.log(df["Export_USD_B"].values) if use_log else df["Export_USD_B"].values
    y_raw = df["Export_USD_B"].values
    y_clf = df["Export_Decrease"].values

    X1_tr, X1_te, X2_tr, X2_te, X3_tr, X3_te, y_tr, y_te, yr_tr, yr_te, yc_tr, yc_te = train_test_split(
        X1, X2, X3, y, y_raw, y_clf, test_size=0.2, random_state=42
    )

    m1 = LinearRegression().fit(X1_tr, y_tr)
    m2 = LinearRegression().fit(X2_tr, y_tr)
    m3 = LinearRegression().fit(X3_tr, y_tr)
    clf3 = LogisticRegression(random_state=42).fit(X3_tr, yc_tr)

    # K-Fold 교차검증 평균 R² (표본 부족으로 인한 분할 운 편차 완화)
    n_splits = min(cv_folds, len(df))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    cv1 = cross_val_score(LinearRegression(), X1, y, cv=kf, scoring="r2").mean()
    cv2 = cross_val_score(LinearRegression(), X2, y, cv=kf, scoring="r2").mean()
    cv3 = cross_val_score(LinearRegression(), X3, y, cv=kf, scoring="r2").mean()

    def eval_m(model, X_full, X_te, y_te_s, y_te_r, p):
        ps = model.predict(X_te)
        r2_s = r2_score(y_te_s, ps)
        # 전체 데이터 설명력 (In-Sample R² & Adjusted R²)
        full_lr = LinearRegression().fit(X_full, y)
        r2_in = full_lr.score(X_full, y)
        ar2_in = adj_r2(r2_in, len(y), p)
        pb = np.exp(ps) if use_log else ps
        r2_b = r2_score(y_te_r, pb)
        mae_b = mean_absolute_error(y_te_r, pb)
        rmse_b = np.sqrt(mean_squared_error(y_te_r, pb))
        return {
            "pred_s": ps, "pred_b": pb,
            "r2": r2_s, "r2_in": r2_in, "ar2_in": ar2_in,
            "r2_b": r2_b, "mae": mae_b, "rmse": rmse_b
        }

    e1 = eval_m(m1, X1, X1_te, y_te, yr_te, 1)
    e2 = eval_m(m2, X2, X2_te, y_te, yr_te, 2)
    e3 = eval_m(m3, X3, X3_te, y_te, yr_te, 3)

    pred_c = clf3.predict(X3_te)
    clf_res = {
        "acc": accuracy_score(yc_te, pred_c),
        "prec": precision_score(yc_te, pred_c, zero_division=0),
        "rec": recall_score(yc_te, pred_c, zero_division=0),
        "f1": f1_score(yc_te, pred_c, zero_division=0),
        "cm": confusion_matrix(yc_te, pred_c)
    }

    return {
        "df": df,
        "X1": X1, "X2": X2, "X3": X3,
        "X1_tr": X1_tr, "X1_te": X1_te,
        "X2_tr": X2_tr, "X2_te": X2_te,
        "y_tr": y_tr, "y_te": y_te, "yr_te": yr_te,
        "m1": m1, "m2": m2, "m3": m3, "clf3": clf3,
        "e1": e1, "e2": e2, "e3": e3,
        "cv": (cv1, cv2, cv3), "n_splits": n_splits,
        "clf_res": clf_res,
        "vifs3": calc_vif(df[["Effective_Tariff_Rate", "USD_KRW", "INDPRO"]])
    }

res_full = fit_period_models(df_all, is_recent=False)
res_2024 = fit_period_models(df_all, is_recent=True)

min_ym = df_all["YearMonth"].min()
max_ym = df_all["YearMonth"].max()

# 5. 사이드바 시뮬레이터
st.sidebar.divider()
st.sidebar.header("🎛️ 예측 시뮬레이터")
tariff_in = st.sidebar.slider("실효관세율 (%)", 0.5, 20.0, 5.0, 0.1)
fx_in = st.sidebar.slider("원/달러 환율 (원)", 1100, 1600, 1380, 10)
ip_default = float(round(df_all["INDPRO"].iloc[-1], 1))
ip_min = float(np.floor(df_all["INDPRO"].min() - 5))
ip_max = float(np.ceil(df_all["INDPRO"].max() + 5))
ip_in = st.sidebar.slider("미국 산업생산지수 (INDPRO)", ip_min, ip_max, ip_default, 0.5)

def predict_sim(res):
    if use_log:
        s1 = np.exp(res["m1"].predict([[np.log(tariff_in)]])[0])
        s2 = np.exp(res["m2"].predict([[np.log(tariff_in), np.log(fx_in)]])[0])
        s3 = np.exp(res["m3"].predict([[np.log(tariff_in), np.log(fx_in), np.log(ip_in)]])[0])
    else:
        s1 = res["m1"].predict([[tariff_in]])[0]
        s2 = res["m2"].predict([[tariff_in, fx_in]])[0]
        s3 = res["m3"].predict([[tariff_in, fx_in, ip_in]])[0]
    return s1, s2, s3

fs1, fs2, fs3 = predict_sim(res_full)
rs1, rs2, rs3 = predict_sim(res_2024)

st.sidebar.markdown("**전체 기간 예상 수출액**")
st.sidebar.write(f"M1: `${fs1:.2f}B` | M2: `${fs2:.2f}B` | M3: `${fs3:.2f}B`")
st.sidebar.markdown("**2024~ 예상 수출액**")
st.sidebar.write(f"M1: `${rs1:.2f}B` | M2: `${rs2:.2f}B` | M3: `${rs3:.2f}B`")

# 6. 화면 렌더링 함수
def render_period_view(res):
    n = len(res["df"])
    st.caption(
        f"모드: **{mode_label}** | "
        f"데이터 수: **{n}개월** (모델 1·2·3 동일 기준) | "
        f"교차검증: **{res['n_splits']}-Fold**"
    )

    comp_df = pd.DataFrame({
        "모델": [
            "모델 1 (관세 단독)",
            "모델 2 (관세 + 환율)",
            "모델 3 (관세 + 환율 + INDPRO)"
        ],
        f"{res['n_splits']}-Fold 평균 R²": [f"{res['cv'][0]:.4f}", f"{res['cv'][1]:.4f}", f"{res['cv'][2]:.4f}"],
        "8:2 Test R²": [f"{res['e1']['r2']:.4f}", f"{res['e2']['r2']:.4f}", f"{res['e3']['r2']:.4f}"],
        "전체 설명력 R²": [f"{res['e1']['r2_in']:.4f}", f"{res['e2']['r2_in']:.4f}", f"{res['e3']['r2_in']:.4f}"],
        "Adjusted R²": [f"{res['e1']['ar2_in']:.4f}", f"{res['e2']['ar2_in']:.4f}", f"{res['e3']['ar2_in']:.4f}"],
        "MAE ($B)": [f"{res['e1']['mae']:.3f}", f"{res['e2']['mae']:.3f}", f"{res['e3']['mae']:.3f}"],
        "RMSE ($B)": [f"{res['e1']['rmse']:.3f}", f"{res['e2']['rmse']:.3f}", f"{res['e3']['rmse']:.3f}"]
    })
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**① 모델 1: 관세 단독 (2D 직선)**")
        fig1, ax1 = plt.subplots(figsize=(5, 4.2))
        x_line = np.linspace(res["X1"].min(), res["X1"].max(), 100).reshape(-1, 1)
        y_line = res["m1"].predict(x_line)
        ax1.scatter(res["X1_tr"], res["y_tr"], color="#2b6cb0", alpha=0.75, label="Train")
        ax1.scatter(res["X1_te"], res["y_te"], color="#dd6b20", marker="^", s=55, label="Test")
        ax1.plot(x_line, y_line, color="#e53e3e", linewidth=1.8, label="Line")
        ax1.set_xlabel("ln(Tariff)" if use_log else "Tariff (%)")
        ax1.set_ylabel("ln(Export $B)" if use_log else "Export ($B)")
        ax1.set_title(f"CV R²={res['cv'][0]:.3f} | RMSE=${res['e1']['rmse']:.2f}B")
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
        ax2.scatter(res["X2_tr"][:, 0], res["X2_tr"][:, 1], res["y_tr"], color="#2b6cb0", s=32, alpha=0.8)
        ax2.scatter(res["X2_te"][:, 0], res["X2_te"][:, 1], res["y_te"], color="#dd6b20", marker="^", s=50)
        ax2.plot_surface(t_grid, fx_grid, z_grid, alpha=0.35, color="#38a169", edgecolor="none")
        ax2.set_xlabel("ln(Tariff)" if use_log else "Tariff")
        ax2.set_ylabel("ln(FX)" if use_log else "FX")
        ax2.set_zlabel("ln(Exp)" if use_log else "Exp($B)")
        ax2.set_title(f"CV R²={res['cv'][1]:.3f} | RMSE=${res['e2']['rmse']:.2f}B")
        ax2.view_init(elev=22, azim=-55)
        st.pyplot(fig2)

    with col3:
        st.markdown("**③ 모델 3: +INDPRO (실제 vs 예측)**")
        yr = res["yr_te"]
        p3b = res["e3"]["pred_b"]
        lims = [min(yr.min(), p3b.min()) - 1, max(yr.max(), p3b.max()) + 1]
        fig3, ax3 = plt.subplots(figsize=(5, 4.2))
        ax3.scatter(yr, p3b, color="#805ad5", s=65, alpha=0.88, label="Test")
        ax3.plot(lims, lims, "r--", linewidth=1.6, label="y=x")
        ax3.set_xlabel("Actual Export ($B)")
        ax3.set_ylabel("Predicted Export ($B)")
        ax3.set_title(f"CV R²={res['cv'][2]:.3f} | RMSE=${res['e3']['rmse']:.2f}B")
        ax3.set_xlim(lims); ax3.set_ylim(lims)
        ax3.legend(); ax3.grid(alpha=0.3)
        st.pyplot(fig3)

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("#### 회귀식 및 모델 3 VIF (다중공선성)")
        m1, m2, m3 = res["m1"], res["m2"], res["m3"]
        st.write(f"- **모델 1:** `y = {m1.coef_[0]:.4f}·관세 + {m1.intercept_:.4f}`")
        st.write(f"- **모델 2:** `y = {m2.coef_[0]:.4f}·관세 + {m2.coef_[1]:.4f}·환율 + {m2.intercept_:.4f}`")
        st.write(f"- **모델 3:** `y = {m3.coef_[0]:.4f}·관세 + {m3.coef_[1]:.4f}·환율 + {m3.coef_[2]:.4f}·INDPRO + {m3.intercept_:.4f}`")
        vifs = res["vifs3"]
        st.write(
            f"- **모델 3 VIF (관세 / 환율 / INDPRO):** "
            f"`{vifs['Effective_Tariff_Rate']:.3f}` / `{vifs['USD_KRW']:.3f}` / `{vifs['INDPRO']:.3f}`"
        )
        if max(vifs.values()) >= 10:
            st.warning("독립변수 간 상관관계가 높아 VIF가 10 이상입니다.")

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

# 7. 메인 탭
tab_full, tab_2024, tab_data = st.tabs([
    f"🌐 버전 1: 전체 기간 ({min_ym} ~ {max_ym})",
    f"📅 버전 2: 최근 변동기 (2024-01 ~ {max_ym})",
    "🗂️ 데이터셋 확인"
])

with tab_full:
    st.subheader(f"버전 1 — 전체 기간 ({min_ym} ~ {max_ym})")
    render_period_view(res_full)

with tab_2024:
    st.subheader(f"버전 2 — 최근 변동기 (2024-01 ~ {max_ym})")
    render_period_view(res_2024)

with tab_data:
    st.subheader("병합된 전체 기간 데이터셋 (INDPRO 포함)")
    st.dataframe(df_all, use_container_width=True)
