# Laptop Price Prediction

An end-to-end machine learning web application that predicts laptop prices in **Indian Rupees (₹)** from hardware specifications. Built from scratch with a shared feature-engineering module, multi-model benchmark (`Ridge Regression` vs. `Random Forest`), an EDA & evaluation notebook, and an interactive **Streamlit** interface.

---

## Overview

Raw laptop listings store hardware specifications as unstructured text strings—such as `"IPS Panel Full HD 1920x1080"`, `"Intel Core i7 7700HQ 2.8GHz"`, and `"256GB SSD + 1TB HDD"`. This project converts those strings into clean numerical and categorical features and wraps preprocessing and regression inside a single scikit-learn pipeline.

Key engineering highlights:
- **Zero Train/Inference Drift:** A single shared module (`src/features.py`) handles all regex parsing and feature extraction for both training (`src/train.py`) and live predictions (`app.py`).
- **Leakage-Free Workflow:** Exact duplicate laptop configurations are removed before splitting into train and test sets, and scaling/encoding is fitted strictly on training folds inside `models/laptop_price_pipeline.pkl`.
- **Interactive Web App:** A clean Streamlit UI (`app.py`) computes pixel density (`PPI`) automatically and returns real-time price estimates in `₹`.

---

## Project Structure

- `app.py` — Streamlit web application for interactive price estimation
- `data/laptop_data.csv` — Raw dataset (1,303 rows; 1,274 unique configurations)
- `models/laptop_price_pipeline.pkl` — Trained scikit-learn preprocessing and regression pipeline
- `notebooks/laptop_price_eda.ipynb` — Exploratory data analysis, distributions, cross-validation, and residual plots
- `src/features.py` — Shared parsing and feature-engineering functions
- `src/train.py` — Model training, holdout comparison, and pipeline serialization
- `requirements.txt` — Python dependencies
- `LICENSE` — Repository license
- `README.md` — Project documentation

---

## Dataset & Data Provenance

- **Raw Size:** `1,303` rows and `12` columns (`Unnamed: 0`, `Company`, `TypeName`, `Inches`, `ScreenResolution`, `Cpu`, `Ram`, `Memory`, `Gpu`, `OpSys`, `Weight`, `Price`).
- **Cleaning & Deduplication:** Dropped the index column `Unnamed: 0` and removed `29` exact duplicate specification rows, leaving `1,274` unique laptops with `0` missing values.
- **Target Variable (`Price`):** Retail prices in INR (`₹`), ranging from **₹9,271** to **₹3,24,955** (median **₹52,055**, mean **₹59,870**).
- **Historical Context:** The dataset captures 2017–2018 retail hardware pricing (Intel 6th–8th Gen CPUs, Nvidia GTX 900/10-series GPUs), where large SSDs (such as 1 TB SSDs) carried a higher price premium than current-year retail pricing.

---

## Feature Engineering (`src/features.py`)

The pipeline extracts **15 features** (`10` numeric + `5` categorical) from raw specifications:

### Numeric Features (Scaled with `StandardScaler`)
| Feature | Source Column(s) | How It Is Extracted |
| :--- | :--- | :--- |
| `ram_gb` | `Ram` | Removes `"GB"` and converts to integer (e.g., `"16GB"` -> `16`). |
| `weight_kg` | `Weight` | Removes `"kg"` and converts to float (e.g., `"1.80kg"` -> `1.8`). |
| `ppi` | `ScreenResolution`, `Inches` | Extracts screen width and height ($W \times H$) and computes $\sqrt{W^2 + H^2} / \text{Inches}$. |
| `cpu_ghz` | `Cpu` | Extracts processor clock speed in GHz (e.g., `"2.4GHz"` -> `2.4`). |
| `ssd_gb` | `Memory` | Parses single or dual-drive strings (`+`) and sums SSD capacity in GB (`1TB` = `1024` GB). |
| `hdd_gb` | `Memory` | Sums HDD storage capacity in GB. |
| `flash_gb` | `Memory` | Sums Flash storage capacity in GB. |
| `hybrid_gb` | `Memory` | Sums Hybrid storage capacity in GB. |
| `is_touchscreen` | `ScreenResolution` | `1` if `"Touchscreen"` is present, otherwise `0`. |
| `is_ips` | `ScreenResolution` | `1` if `"IPS"` is present, otherwise `0`. |

### Categorical Features (Encoded with `OneHotEncoder`)
| Feature | Source Column | Categories / Grouping |
| :--- | :--- | :--- |
| `Company` | `Company` | 19 laptop brands (Dell, Lenovo, HP, Asus, Acer, MSI, Apple, etc.). |
| `TypeName` | `TypeName` | 6 form factors (`Notebook`, `Ultrabook`, `Gaming`, `2 in 1 Convertible`, `Workstation`, `Netbook`). |
| `cpu_family` | `Cpu` | `Intel Core i7`, `Intel Core i5`, `Intel Core i3`, `Intel Core M / Xeon`, `Intel Celeron / Pentium / Atom`, `AMD Ryzen`, `AMD Other`. |
| `gpu_brand` | `Gpu` | `Intel`, `Nvidia`, `AMD`, `Other`. |
| `os_clean` | `OpSys` | `Windows`, `macOS`, `Linux`, `Other / No OS`. |

### Target Transformation
Laptop prices are right-skewed, so models are trained on `log(Price)` and converted back to INR via `exp(prediction)` during evaluation and inference.

---

## Model Benchmark (80/20 Holdout Split)

`src/train.py` compares candidate regressors on the same deduplicated 80/20 split (`random_state=42`) and saves the lowest-RMSE pipeline to `models/laptop_price_pipeline.pkl`:

| Model | Log R² | Log RMSE | INR MAE | INR RMSE |
| :--- | :---: | :---: | :---: | :---: |
| **Ridge Regression (`alpha=10.0`)** | 0.8343 | 0.2514 | ₹13,462 | ₹27,067 |
| **Random Forest Regressor** | **0.8779** | **0.2158** | **₹11,192** | **₹20,446** |

> If `xgboost` is installed (`python -m pip install xgboost`), `src/train.py` also evaluates a regularized `XGBRegressor` automatically and saves whichever model achieves the lowest `Log RMSE`.

---

## Quickstart

1. **Install dependencies:**
   `python -m pip install -r requirements.txt`

2. **Train and save the model pipeline:**
   `python src/train.py`

3. **Run the Streamlit web app:**
   `python -m streamlit run app.py`

4. **Push updates to GitHub:**
   `git add . && git commit -m "Complete laptop price prediction project" && git push`

---

## Author

**Arvind Kumar Meena**  
B.Tech in Mathematics and Computing, IIT Guwahati  
GitHub: [github.com/arvind112210](https://github.com/arvind112210)