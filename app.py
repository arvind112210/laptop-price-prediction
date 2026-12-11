from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features import ALL_FEATURE_COLS, build_feature_table, compute_ppi

MODEL_PATH = ROOT / "models" / "laptop_price_pipeline.pkl"
DATA_PATH = ROOT / "data" / "laptop_data.csv"

st.set_page_config(page_title="Laptop Price Predictor", page_icon="💻", layout="wide")


@st.cache_resource
def load_pipeline():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained pipeline not found at {MODEL_PATH}. Run `python src/train.py` first."
        )
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_catalog() -> pd.DataFrame:
    raw = pd.read_csv(DATA_PATH)
    return build_feature_table(raw, drop_dupes=True)


pipeline = load_pipeline()
catalog = load_catalog()

st.title("💻 Laptop Price Predictor")
st.caption("End-to-End Regression Pipeline • Feature Engineering + Scikit-Learn Pipeline + Streamlit")

st.sidebar.header("About This App")
st.sidebar.write(
    "Predicts laptop prices in INR (₹) from hardware specifications using a "
    "scikit-learn preprocessing and regression pipeline trained on deduplicated laptop data."
)
# Replace lines 46-49 in app.py:
st.sidebar.markdown("**Latest Holdout Benchmark (20% Split):**")
st.sidebar.markdown("- **Model:** XGBoost Regressor (Log-Price Target)")
st.sidebar.markdown("- **Log R² / RMSE:** `0.9012` / `0.1941`")
st.sidebar.markdown("- **INR MAE / RMSE:** `₹10,222` / `₹17,656`")

st.subheader("1. Core Hardware & System")
c1, c2, c3 = st.columns(3)

with c1:
    company = st.selectbox("Brand (Company)", sorted(catalog["Company"].dropna().unique()))
    typename = st.selectbox("Form Factor (TypeName)", sorted(catalog["TypeName"].dropna().unique()))
    os_clean = st.selectbox("Operating System", sorted(catalog["os_clean"].dropna().unique()))

with c2:
    cpu_family = st.selectbox("Processor Family", sorted(catalog["cpu_family"].dropna().unique()))
    cpu_ghz = st.number_input("Processor Clock Speed (GHz)", min_value=0.8, max_value=5.0, value=2.4, step=0.1)
    gpu_brand = st.selectbox("Graphics Brand", sorted(catalog["gpu_brand"].dropna().unique()))

with c3:
    ram_gb = st.selectbox("RAM (GB)", [4, 8, 12, 16, 24, 32, 64], index=1)
    weight_kg = st.number_input("Weight (kg)", min_value=0.6, max_value=5.5, value=1.8, step=0.1)

st.subheader("2. Display & Storage")
d1, d2, d3 = st.columns(3)

with d1:
    inches = st.number_input("Screen Size (Inches)", min_value=10.0, max_value=18.5, value=15.6, step=0.1)
    resolution = st.selectbox(
        "Resolution",
        [
            "1920x1080",
            "1366x768",
            "1600x900",
            "1440x900",
            "2304x1440",
            "2560x1440",
            "2560x1600",
            "2880x1800",
            "3200x1800",
            "3840x2160",
        ],
    )
    is_ips = st.checkbox("IPS Panel", value=False)
    is_touchscreen = st.checkbox("Touchscreen", value=False)

with d2:
    ssd_gb = st.selectbox("SSD Storage (GB)", [0, 128, 256, 512, 1024, 2048], index=2)
    hdd_gb = st.selectbox("HDD Storage (GB)", [0, 500, 1024, 2048], index=0)

with d3:
    flash_gb = st.selectbox("Flash Storage (GB)", [0, 32, 64, 128, 256, 512], index=0)
    hybrid_gb = st.selectbox("Hybrid Storage (GB)", [0, 508, 1024], index=0)

ppi = compute_ppi(resolution, inches)
st.info(f"Calculated Pixel Density (PPI): **{ppi:.2f}**")

if st.button("Predict Laptop Price", type="primary", width="stretch"):
    input_df = pd.DataFrame(
        [
            {
                "ram_gb": int(ram_gb),
                "weight_kg": float(weight_kg),
                "ppi": float(ppi),
                "cpu_ghz": float(cpu_ghz),
                "ssd_gb": int(ssd_gb),
                "hdd_gb": int(hdd_gb),
                "flash_gb": int(flash_gb),
                "hybrid_gb": int(hybrid_gb),
                "is_touchscreen": int(is_touchscreen),
                "is_ips": int(is_ips),
                "Company": company,
                "TypeName": typename,
                "cpu_family": cpu_family,
                "gpu_brand": gpu_brand,
                "os_clean": os_clean,
            }
        ]
    )[ALL_FEATURE_COLS]

    pred_log = float(pipeline.predict(input_df)[0])
    pred_inr = float(np.exp(pred_log))

    st.success(f"### Estimated Laptop Price: **₹ {pred_inr:,.0f}**")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("RAM", f"{ram_gb} GB")
    m2.metric("SSD / HDD", f"{ssd_gb} / {hdd_gb} GB")
    m3.metric("PPI", f"{ppi:.1f}")
    m4.metric("Weight", f"{weight_kg:.1f} kg")

    with st.expander("View Model Input Row"):
        st.dataframe(input_df.astype(str), width="stretch")