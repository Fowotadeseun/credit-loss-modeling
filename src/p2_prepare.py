"""Projects 2 and 3. Build model-ready arrays from Fannie Mae single-family loan performance data.

For each acquisition quarter this script keeps, per loan:
  - the first 12 monthly performance records (the observation window),
  - origination attributes,
  - the realized net credit loss after the window, as a share of the original balance.

Usage: python src/p2_prepare.py            (writes data/fnma_prepared/<quarter>.npz)
"""
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

RAW = "data/fnma/parquet"
OUT = "data/fnma_prepared"
WINDOW = 12
LIQUIDATED = ["02", "03", "09", "15"]  # third-party sale, short sale, REO disposition, note sale
AMBIGUOUS = ["06", "16"]               # repurchase, reperforming loan sale: no loss is reported

STATIC_NUM = ["Original_Interest_Rate", "Original_UPB", "Original_Loan_Term",
              "Original_Loan_to_Value_Ratio_LTV", "Original_Combined_Loan_to_Value_Ratio_CLTV",
              "Number_of_Borrowers", "Debt_To_Income_DTI", "Borrower_Credit_Score_at_Origination",
              "Mortgage_Insurance_Percentage", "Number_of_Units"]
STATIC_CAT = ["Channel", "First_Time_Home_Buyer_Indicator", "Loan_Purpose", "Property_Type",
              "Occupancy_Status", "Property_State", "Amortization_Type"]
MONTHLY = ["Monthly_Reporting_Period", "Loan_Age", "Current_Actual_UPB", "Current_Interest_Rate",
           "Current_Loan_Delinquency_Status", "Modification_Flag"]
COSTS = ["Foreclosure_Costs", "Property_Preservation_and_Repair_Costs", "Asset_Recovery_Costs",
         "Miscellaneous_Holding_Expenses_and_Credits", "Associated_Taxes_for_Holding_Property"]
PROCEEDS = ["Net_Sales_Proceeds", "Credit_Enhancement_Proceeds", "Repurchase_Make_Whole_Proceeds",
            "Other_Foreclosure_Proceeds"]
TERMINAL = ["Zero_Balance_Code", "Zero_Balance_Effective_Date", "UPB_at_the_Time_of_Removal",
            "Disposition_Date", "Last_Paid_Installment_Date"] + COSTS + PROCEEDS
SEQ_FEATURES = ["delinq", "delinq_unknown", "upb_ratio", "upb_missing", "rate_delta", "modified", "loan_age"]


def months_between(a: pd.Series, b: pd.Series) -> pd.Series:
    return (b.dt.year - a.dt.year) * 12 + (b.dt.month - a.dt.month)


def prepare(quarter: str) -> dict:
    cols = ["Loan_Identifier"] + MONTHLY + STATIC_NUM + STATIC_CAT + TERMINAL
    d = ds.dataset(f"{RAW}/{quarter}.parquet").to_table(columns=cols).to_pandas()
    d = d.sort_values(["Loan_Identifier", "Monthly_Reporting_Period"], kind="stable").reset_index(drop=True)
    g = d.groupby("Loan_Identifier", sort=False)
    d["k"] = g.cumcount()
    n_rec = g["k"].transform("size")
    n_loans_raw = int(g.ngroups)

    # ---- outcome, from the terminal record of each loan
    last = d[d["k"] == n_rec - 1].set_index("Loan_Identifier")
    code = last["Zero_Balance_Code"].astype("object").where(last["Zero_Balance_Code"].notna(), "none")
    liq = code.isin(LIQUIDATED)
    disp = pd.to_datetime(last["Disposition_Date"]).fillna(pd.to_datetime(last["Zero_Balance_Effective_Date"]))
    lpi = pd.to_datetime(last["Last_Paid_Installment_Date"])
    carry_months = months_between(lpi, disp).clip(lower=0).fillna(0)
    upb = last["UPB_at_the_Time_of_Removal"].fillna(0.0)
    # Interest carried while delinquent, following Fannie Mae's published net-loss calculation.
    carry = upb * ((last["Current_Interest_Rate"].fillna(last["Original_Interest_Rate"]) / 100 - 0.0035) / 12) * carry_months
    net_loss = upb + carry + last[COSTS].fillna(0).sum(axis=1) - last[PROCEEDS].fillna(0).sum(axis=1)
    net_loss = net_loss.where(liq, 0.0).clip(lower=0.0)
    loss_rate = (net_loss / last["Original_UPB"]).astype(np.float32)
    end_k = (n_rec[d["k"] == n_rec - 1].values - 1)  # record index of the terminal row

    # ---- cohort: at least WINDOW records, still on the books at the end of the window, clear outcome
    keep = (end_k >= WINDOW) & (~code.isin(AMBIGUOUS).values) & last["Original_UPB"].notna().values
    ids = last.index[keep]
    info = {"quarter": quarter, "loans_raw": n_loans_raw, "loans_kept": int(keep.sum()),
            "dropped_left_within_window": int((end_k < WINDOW).sum()),
            "dropped_ambiguous_exit": int(code.isin(AMBIGUOUS).sum())}

    # ---- observation window
    w = d[(d["k"] < WINDOW) & d["Loan_Identifier"].isin(ids)]
    assert len(w) == len(ids) * WINDOW
    dl = w["Current_Loan_Delinquency_Status"]
    dnum = pd.to_numeric(dl, errors="coerce")
    upb_m = w["Current_Actual_UPB"].fillna(0.0)
    seq = np.stack([
        dnum.fillna(0).clip(upper=6).values,
        dnum.isna().values.astype(np.float32),
        np.where(upb_m > 0, upb_m / w["Original_UPB"], 0.0),
        (upb_m <= 0).values.astype(np.float32),          # balances are masked in the first six reports
        (w["Current_Interest_Rate"] - w["Original_Interest_Rate"]).fillna(0.0).values,
        (w["Modification_Flag"] == "Y").values.astype(np.float32),
        w["Loan_Age"].fillna(0).values / 12.0,
    ], axis=1).astype(np.float32).reshape(len(ids), WINDOW, len(SEQ_FEATURES))

    first = d[(d["k"] == 0) & d["Loan_Identifier"].isin(ids)].set_index("Loan_Identifier").loc[ids]
    out = {
        "seq": seq,
        "static_num": first[STATIC_NUM].astype(np.float32).values,
        "static_cat": first[STATIC_CAT].astype("object").where(first[STATIC_CAT].notna(), "missing").values.astype("U8"),
        "loss_rate": loss_rate[keep].values,
        "liquidated": liq[keep].values.astype(np.int8),
        "orig_upb": last["Original_UPB"][keep].values.astype(np.float32),
        "exit_code": code[keep].values.astype(str),
        "months_on_book": (end_k[keep] + 1).astype(np.int16),
    }
    info["loss_event_rate"] = float((out["loss_rate"] > 0).mean())
    info["loss_dollars"] = float((out["loss_rate"] * out["orig_upb"]).sum())
    info["balance_dollars"] = float(out["orig_upb"].sum())
    return out, info


def main():
    os.makedirs(OUT, exist_ok=True)
    quarters = sorted(os.path.basename(p).replace(".parquet", "") for p in glob.glob(f"{RAW}/*.parquet"))
    if len(sys.argv) > 1:
        quarters = sys.argv[1:]
    infos = []
    for q in quarters:
        t0 = time.time()
        out, info = prepare(q)
        np.savez(f"{OUT}/{q}.npz", **out)
        info["seconds"] = round(time.time() - t0)
        infos.append(info)
        print(info, flush=True)
    pd.DataFrame(infos).to_csv(f"{OUT}/summary_{quarters[0]}_{quarters[-1]}.csv", index=False)


if __name__ == "__main__":
    main()
