import re
import numpy as np
import pandas as pd

FEATURE_NUM_COLS = [
    "ram_gb",
    "weight_kg",
    "ppi",
    "cpu_ghz",
    "ssd_gb",
    "hdd_gb",
    "flash_gb",
    "hybrid_gb",
    "is_touchscreen",
    "is_ips",
]

FEATURE_CAT_COLS = [
    "Company",
    "TypeName",
    "cpu_family",
    "gpu_brand",
    "os_clean",
]

ALL_FEATURE_COLS = FEATURE_NUM_COLS + FEATURE_CAT_COLS


def parse_resolution_wh(res_str: str) -> tuple[float, float]:
    match = re.search(r"(\d+)\s*x\s*(\d+)", str(res_str))
    if not match:
        return (np.nan, np.nan)
    return (float(match.group(1)), float(match.group(2)))


def compute_ppi(resolution: str, inches: float) -> float:
    w, h = parse_resolution_wh(resolution)
    if np.isnan(w) or np.isnan(h) or not inches or inches <= 0:
        return np.nan
    return float(np.sqrt(w**2 + h**2) / float(inches))


def parse_memory_gb(mem_str: str) -> dict[str, int]:
    totals = {"ssd_gb": 0, "hdd_gb": 0, "flash_gb": 0, "hybrid_gb": 0}
    for part in str(mem_str).split("+"):
        p = part.strip()
        m = re.match(r"^(\d+(?:\.\d+)?)\s*(GB|TB)\s+(.*)$", p, flags=re.IGNORECASE)
        if not m:
            continue
        val = float(m.group(1))
        unit = m.group(2).upper()
        kind = m.group(3).strip().lower()
        gb = int(round(val * 1024)) if unit == "TB" else int(round(val))

        if "ssd" in kind:
            totals["ssd_gb"] += gb
        elif "hdd" in kind:
            totals["hdd_gb"] += gb
        elif "flash" in kind:
            totals["flash_gb"] += gb
        elif "hybrid" in kind:
            totals["hybrid_gb"] += gb
    return totals


def parse_cpu_info(cpu_str: str) -> tuple[str, float]:
    s = str(cpu_str).strip()
    m_ghz = re.search(r"(\d+(?:\.\d+)?)\s*GHz", s, flags=re.IGNORECASE)
    ghz = float(m_ghz.group(1)) if m_ghz else np.nan

    low = s.lower()
    if low.startswith("amd"):
        family = "AMD Ryzen" if "ryzen" in low else "AMD Other"
    elif "core i3" in low:
        family = "Intel Core i3"
    elif "core i5" in low:
        family = "Intel Core i5"
    elif "core i7" in low:
        family = "Intel Core i7"
    elif "core m" in low or "xeon" in low:
        family = "Intel Core M / Xeon"
    else:
        family = "Intel Celeron / Pentium / Atom"

    return (family, ghz)


def parse_gpu_brand(gpu_str: str) -> str:
    s = str(gpu_str).strip()
    if not s:
        return "Other"
    low = s.lower()
    first = low.split()[0]

    if "intel" in first:
        return "Intel"
    if "amd" in first:
        return "AMD"
    if "nvidia" in first:
        if "quadro" in low:
            return "Nvidia Quadro"
        if any(tok in low for tok in ["gtx 1070", "gtx1070", "gtx 1080", "gtx1080", "gtx 980", "gtx 970", "980 sli"]):
            return "Nvidia GTX High"
        if any(tok in low for tok in ["gtx 1050", "gtx1050", "gtx 1060", "gtx1060", "gtx 960", "gtx 950", "960m", "950m", "960"]):
            return "Nvidia GTX Mid"
        return "Nvidia Entry / MX"
    return "Other"


def parse_os_clean(os_str: str) -> str:
    s = str(os_str).strip().lower()
    if "windows" in s:
        return "Windows"
    if "mac" in s:
        return "macOS"
    if "linux" in s:
        return "Linux"
    return "Other / No OS"


def build_feature_table(raw_df: pd.DataFrame, drop_dupes: bool = True) -> pd.DataFrame:
    df = raw_df.copy()
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    if drop_dupes:
        df = df.drop_duplicates().reset_index(drop=True)

    df["ram_gb"] = (
        df["Ram"].astype(str).str.replace("GB", "", regex=False).str.strip().astype(int)
    )
    df["weight_kg"] = (
        df["Weight"].astype(str).str.replace("kg", "", regex=False).str.strip().astype(float)
    )
    df["ppi"] = [
        compute_ppi(r, inc) for r, inc in zip(df["ScreenResolution"], df["Inches"])
    ]
    df["is_touchscreen"] = (
        df["ScreenResolution"].astype(str).str.contains("Touchscreen", case=False, na=False).astype(int)
    )
    df["is_ips"] = (
        df["ScreenResolution"].astype(str).str.contains("IPS", case=False, na=False).astype(int)
    )

    mem_parsed = df["Memory"].apply(parse_memory_gb).apply(pd.Series)
    df = pd.concat([df, mem_parsed], axis=1)

    cpu_parsed = df["Cpu"].apply(parse_cpu_info)
    df["cpu_family"] = [c[0] for c in cpu_parsed]
    df["cpu_ghz"] = [c[1] for c in cpu_parsed]

    df["gpu_brand"] = df["Gpu"].apply(parse_gpu_brand)
    df["os_clean"] = df["OpSys"].apply(parse_os_clean)

    return df