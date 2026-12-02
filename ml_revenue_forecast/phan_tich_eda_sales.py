from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    default_input = here / "data" / "raw" / "analytical" / "sales.csv"
    default_output = here / "eda"
    parser = argparse.ArgumentParser(
        description="Phan tich EDA sales.csv cho bai toan du bao doanh thu. Chi doc du lieu goc."
    )
    parser.add_argument("--input", type=Path, default=default_input,
                        help="Duong dan sales.csv (mac dinh: data/raw/analytical/sales.csv).")
    parser.add_argument("--output", type=Path, default=default_output,
                        help="Thu muc xuat bao cao EDA (mac dinh: eda/).")
    return parser.parse_args()


def save_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.4f")


def main() -> int:
    args = parse_args()
    input_path = args.input.resolve()
    output_dir = args.output.resolve()

    print("=" * 76)
    print("EDA DATASET DATATHON 2026 - SALES.CSV")
    print("Che do: CHI DOC du lieu goc; chi tao bao cao va bieu do EDA.")
    print("=" * 76)

    if not input_path.is_file():
        print(f"LOI: Khong tim thay file: {input_path}", file=sys.stderr)
        return 1

    try:
        df = pd.read_csv(input_path)
    except Exception as exc:
        print(f"LOI khi doc CSV: {exc}", file=sys.stderr)
        return 1

    required = {"Date", "Revenue", "COGS"}
    missing_cols = required.difference(df.columns)
    if missing_cols:
        print(f"LOI: Thieu cot bat buoc: {sorted(missing_cols)}", file=sys.stderr)
        return 1

    # Parse/convert only in memory; the source CSV is never rewritten.
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for col in ["Revenue", "COGS"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    issues = []
    if df["Date"].isna().any():
        issues.append(f"Date khong doc duoc: {int(df['Date'].isna().sum())} dong")
    for col in ["Revenue", "COGS"]:
        if df[col].isna().any():
            issues.append(f"{col} khong phai so hoac bi thieu: {int(df[col].isna().sum())} dong")

    if issues:
        print("DU LIEU CAN KIEM TRA LAI:")
        for item in issues:
            print("-", item)
        print("Dung EDA de tranh tinh toan tren du lieu khong hop le.", file=sys.stderr)
        return 1

    df = df.sort_values("Date").reset_index(drop=True)
    if df["Date"].duplicated().any():
        dup_count = int(df["Date"].duplicated(keep=False).sum())
        print(f"CANH BAO: Co {dup_count} dong thuoc ngay Date bi trung. Script khong tu dong gop ngay.")
    if (df["Revenue"] < 0).any() or (df["COGS"] < 0).any():
        print("CANH BAO: Phat hien Revenue/COGS am; can xem xet nghiep vu truoc khi xu ly.")

    output_dir.mkdir(parents=True, exist_ok=True)

    # General statistics
    rev = df["Revenue"]
    cogs = df["COGS"]
    gross_profit_proxy = rev - cogs
    date_span_days = int((df["Date"].max() - df["Date"].min()).days + 1)
    pearson_corr = df[["Revenue", "COGS"]].corr(method="pearson").loc["Revenue", "COGS"]

    metrics = [
        ("So_dong", len(df)),
        ("Ngay_bat_dau", df["Date"].min().date().isoformat()),
        ("Ngay_ket_thuc", df["Date"].max().date().isoformat()),
        ("So_ngay_lich_trong_khoang", date_span_days),
        ("So_ngay_Date_trung", int(df["Date"].duplicated().sum())),
        ("So_gia_tri_thieu_Date", int(df["Date"].isna().sum())),
        ("So_gia_tri_thieu_Revenue", int(df["Revenue"].isna().sum())),
        ("So_gia_tri_thieu_COGS", int(df["COGS"].isna().sum())),
        ("Revenue_Tong", rev.sum()),
        ("Revenue_Trung_binh", rev.mean()),
        ("Revenue_Trung_vi", rev.median()),
        ("Revenue_Do_lech_chuan", rev.std()),
        ("Revenue_Nho_nhat", rev.min()),
        ("Revenue_Lon_nhat", rev.max()),
        ("Revenue_Q01", rev.quantile(0.01)),
        ("Revenue_Q05", rev.quantile(0.05)),
        ("Revenue_Q25", rev.quantile(0.25)),
        ("Revenue_Q75", rev.quantile(0.75)),
        ("Revenue_Q95", rev.quantile(0.95)),
        ("Revenue_Q99", rev.quantile(0.99)),
        ("Revenue_He_so_bien_dong", rev.std() / rev.mean() if rev.mean() else np.nan),
        ("Revenue_Do_lech_phan_phoi", rev.skew()),
        ("COGS_Tong", cogs.sum()),
        ("COGS_Trung_binh", cogs.mean()),
        ("Tuong_quan_Pearson_Revenue_COGS", pearson_corr),
        ("So_ngay_Revenue_nho_hon_COGS", int((rev < cogs).sum())),
        ("Gross_profit_proxy_Trung_binh", gross_profit_proxy.mean()),
        ("Gross_profit_proxy_Tong", gross_profit_proxy.sum()),
    ]
    save_csv(pd.DataFrame(metrics, columns=["Chi_tieu", "Gia_tri"]), output_dir / "01_thong_ke_tong_quan.csv")

    # Time-based aggregations
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Weekday_num"] = df["Date"].dt.dayofweek
    df["Weekday"] = df["Date"].dt.day_name()
    df["Quarter"] = df["Date"].dt.quarter

    yearly = df.groupby("Year").agg(
        Days=("Revenue", "size"), Revenue_Total=("Revenue", "sum"),
        Revenue_Mean=("Revenue", "mean"), Revenue_Median=("Revenue", "median"),
        Revenue_Std=("Revenue", "std"), Revenue_Min=("Revenue", "min"),
        Revenue_Max=("Revenue", "max"), COGS_Total=("COGS", "sum"),
        COGS_Mean=("COGS", "mean")
    ).reset_index()
    yearly["Revenue_Total_YoY_pct"] = yearly["Revenue_Total"].pct_change() * 100
    yearly["Revenue_Mean_YoY_pct"] = yearly["Revenue_Mean"].pct_change() * 100
    save_csv(yearly, output_dir / "02_thong_ke_theo_nam.csv")

    monthly = df.groupby("Month").agg(
        Days=("Revenue", "size"), Revenue_Total=("Revenue", "sum"),
        Revenue_Mean=("Revenue", "mean"), Revenue_Median=("Revenue", "median"),
        Revenue_Std=("Revenue", "std")
    ).reindex(range(1, 13)).reset_index()
    save_csv(monthly, output_dir / "03_thong_ke_theo_thang_trong_nam.csv")

    weekday = df.groupby(["Weekday_num", "Weekday"]).agg(
        Days=("Revenue", "size"), Revenue_Total=("Revenue", "sum"),
        Revenue_Mean=("Revenue", "mean"), Revenue_Median=("Revenue", "median"),
        Revenue_Std=("Revenue", "std")
    ).reset_index().sort_values("Weekday_num")
    save_csv(weekday, output_dir / "04_thong_ke_theo_thu_trong_tuan.csv")

    quarter = df.groupby(["Year", "Quarter"]).agg(
        Days=("Revenue", "size"), Revenue_Total=("Revenue", "sum"),
        Revenue_Mean=("Revenue", "mean")
    ).reset_index()
    save_csv(quarter, output_dir / "05_thong_ke_theo_quy.csv")

    # IQR flags are diagnostic only; no rows are removed.
    q1, q3 = rev.quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    flagged = df.loc[(rev < lower) | (rev > upper), ["Date", "Revenue", "COGS"]].copy()
    flagged["Loai_co_dau_hieu"] = np.where(flagged["Revenue"] > upper, "Cao_bat_thuong_theo_IQR", "Thap_bat_thuong_theo_IQR")
    flagged["Nguong_duoi_IQR"] = lower
    flagged["Nguong_tren_IQR"] = upper
    flagged = flagged.sort_values("Revenue", ascending=False)
    save_csv(flagged, output_dir / "06_ngay_co_dau_hieu_bat_thuong_IQR.csv")

    # Correlation and derived gross-profit proxy (descriptive only).
    corr = df[["Revenue", "COGS"]].corr(method="pearson").reset_index().rename(columns={"index": "Bien"})
    save_csv(corr, output_dir / "07_ma_tran_tuong_quan.csv")

    # Charts. matplotlib default colors/styles are intentionally retained.
    plt.figure(figsize=(14, 5))
    plt.plot(df["Date"], rev, linewidth=0.7, label="Revenue theo ngay")
    plt.plot(df["Date"], rev.rolling(30, min_periods=1).mean(), linewidth=1.8, label="Trung binh truot 30 ngay")
    plt.title("Doanh thu theo ngay va trung binh truot 30 ngay")
    plt.xlabel("Ngay")
    plt.ylabel("Revenue (VND)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "01_chuoi_doanh_thu_va_rolling30.png", dpi=150)
    plt.close()

    plt.figure(figsize=(9, 5))
    plt.hist(rev, bins=40, edgecolor="black")
    plt.title("Phan phoi doanh thu theo ngay")
    plt.xlabel("Revenue (VND)")
    plt.ylabel("So ngay")
    plt.tight_layout()
    plt.savefig(output_dir / "02_phan_phoi_doanh_thu.png", dpi=150)
    plt.close()

    plt.figure(figsize=(11, 5))
    plt.bar(yearly["Year"].astype(str), yearly["Revenue_Mean"])
    plt.title("Doanh thu trung binh theo nam")
    plt.xlabel("Nam")
    plt.ylabel("Revenue trung binh/ngay (VND)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_dir / "03_doanh_thu_trung_binh_theo_nam.png", dpi=150)
    plt.close()

    month_names = ["Thang 1", "Thang 2", "Thang 3", "Thang 4", "Thang 5", "Thang 6",
                   "Thang 7", "Thang 8", "Thang 9", "Thang 10", "Thang 11", "Thang 12"]
    plt.figure(figsize=(11, 5))
    plt.bar(month_names, monthly["Revenue_Mean"])
    plt.title("Doanh thu trung binh theo thang (gop cac nam)")
    plt.xlabel("Thang")
    plt.ylabel("Revenue trung binh/ngay (VND)")
    plt.xticks(rotation=35)
    plt.tight_layout()
    plt.savefig(output_dir / "04_mua_vu_theo_thang.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.bar(weekday["Weekday"], weekday["Revenue_Mean"])
    plt.title("Doanh thu trung binh theo thu trong tuan")
    plt.xlabel("Thu")
    plt.ylabel("Revenue trung binh/ngay (VND)")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(output_dir / "05_doanh_thu_theo_thu.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 6))
    plt.scatter(cogs, rev, alpha=0.35, s=12)
    plt.title(f"Revenue va COGS (Pearson r = {pearson_corr:.3f})")
    plt.xlabel("COGS (VND)")
    plt.ylabel("Revenue (VND)")
    plt.tight_layout()
    plt.savefig(output_dir / "06_tuong_quan_revenue_cogs.png", dpi=150)
    plt.close()

    # Human-readable findings. These are descriptive, not automatic data-cleaning decisions.
    full_years = yearly.loc[yearly["Days"] >= 365]
    max_year_row = full_years.loc[full_years["Revenue_Total"].idxmax()] if not full_years.empty else None
    max_month_row = monthly.loc[monthly["Revenue_Mean"].idxmax()]
    min_month_row = monthly.loc[monthly["Revenue_Mean"].idxmin()]
    max_day = df.loc[rev.idxmax()]
    min_day = df.loc[rev.idxmin()]
    lines = [
        "KET QUA EDA SALES.CSV",
        "Chi doc du lieu goc; cac ngay co dau hieu bat thuong chi duoc danh dau, khong bi xoa.",
        "",
        f"So dong: {len(df):,}",
        f"Khoang thoi gian: {df['Date'].min().date()} den {df['Date'].max().date()} ({date_span_days:,} ngay lich).",
        f"Tong Revenue: {rev.sum():,.2f} VND.",
        f"Revenue trung binh/ngay: {rev.mean():,.2f} VND; trung vi: {rev.median():,.2f} VND.",
        f"Revenue min: {rev.min():,.2f} VND vao {min_day['Date'].date()}.",
        f"Revenue max: {rev.max():,.2f} VND vao {max_day['Date'].date()}.",
        f"He so bien dong (std/mean): {rev.std()/rev.mean():.2%}; skewness: {rev.skew():.3f}.",
        f"Tuong quan Pearson Revenue-COGS: {pearson_corr:.4f}.",
        f"So ngay Revenue < COGS: {int((rev < cogs).sum()):,}.",
        f"Nguong IQR danh dau Revenue: duoi {lower:,.2f} hoac tren {upper:,.2f} VND; so ngay bi danh dau: {len(flagged):,}.",
        f"Thang co Revenue trung binh cao nhat (gop cac nam): thang {int(max_month_row['Month'])}.",
        f"Thang co Revenue trung binh thap nhat (gop cac nam): thang {int(min_month_row['Month'])}.",
        "",
        "LUU Y DIEN GIAI:",
        "- Nam 2012 chi co 181 ngay, khong so sanh tong doanh thu 2012 truc tiep voi mot nam day du.",
        "- Trung binh theo thang gop tat ca cac nam co the bi anh huong boi thay doi xu huong giua cac nam.",
        "- COGS chi duoc phan tich mo ta; khong dua COGS cung ngay vao feature du bao neu gia tri tuong lai chua biet.",
        "- Cac diem IQR la ung vien can xem xet theo nghiep vu, khong dong nghia voi loi du lieu.",
        "- Khong xao tron ngau nhien khi chia train/validation/test cho chuoi thoi gian.",
    ]
    if max_year_row is not None:
        lines.insert(13, f"Nam co tong Revenue cao nhat trong cac nam du lieu day du: {int(max_year_row['Year'])} ({max_year_row['Revenue_Total']:,.2f} VND).")
    (output_dir / "08_ket_luan_eda.txt").write_text("\n".join(lines), encoding="utf-8")

    print(f"Doc: {input_path}")
    print(f"So dong: {len(df):,}; tu {df['Date'].min().date()} den {df['Date'].max().date()}")
    print(f"Revenue mean={rev.mean():,.2f}; median={rev.median():,.2f}; min={rev.min():,.2f}; max={rev.max():,.2f}")
    print(f"Pearson(Revenue, COGS)={pearson_corr:.4f}; IQR flagged days={len(flagged)} (khong bi xoa)")
    print(f"Da xuat bao cao va bieu do vao: {output_dir}")
    print("Du lieu CSV goc khong bi sua hoac xoa.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
