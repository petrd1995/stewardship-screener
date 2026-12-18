"""Layer 1 metrics and flags (US, v0). Reads fundamentals from screener.duckdb, writes
`metrics` (one row per company, latest fiscal year) and `flags` (one row per company x metric).
All thresholds come from config.yaml.
"""
import duckdb
import numpy as np
import pandas as pd

from common import CFG, DB_PATH, OUT_DIR

M = CFG["metrics"]

ZERO_FILL = ["st_investments", "lt_investments", "short_borrowings", "st_debt", "lt_debt", "inventory",
             "cap_software", "acquisitions", "buybacks", "dividends", "equity_issued", "debt_issued",
             "goodwill", "intangibles", "goodwill_impairment", "interest_expense"]


def safe_div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where((b == 0) | pd.isna(b) | pd.isna(a), np.nan, a / b)
    return out


def derive(g):
    """Per-company annual derived series. g is sorted by fy_end."""
    g = g.copy()
    g[ZERO_FILL] = g[ZERO_FILL].fillna(0.0)
    # liquid assets: use the combined cash + short-term investments line when it is larger
    combo = g["cash_and_sti"] - g["cash"]
    g["st_investments"] = np.fmax(g["st_investments"], combo.fillna(0))
    g["gross_profit"] = g["gross_profit"].fillna(g["revenue"] - g["cost_of_revenue"])
    g["ebit"] = g["operating_income"].fillna(g["pretax_income"] + g["interest_expense"])
    lo, hi = CFG["defaults"]["tax_rate_clip"]
    etr = pd.Series(safe_div(g["income_tax"], g["pretax_income"]), index=g.index)
    etr = etr.where(g["pretax_income"] > 0).clip(lo, hi).fillna(CFG["defaults"]["tax_rate"])
    g["nopat"] = g["ebit"] * (1 - etr)
    g["total_debt"] = g["lt_debt"] + g["st_debt"] + g["short_borrowings"]
    g["total_liab"] = g["total_liabilities"].fillna(g["total_assets"] - g["equity_total"])
    op_wc = (g["current_assets"] - g["cash"] - g["st_investments"]) - (
        g["current_liabilities"] - g["st_debt"] - g["short_borrowings"])
    op_ic = op_wc + g["ppe_net"] + g["goodwill"] + g["intangibles"]   # NaN if PP&E line missing -> fallback below
    fin_ic = g["equity_total"] + g["total_debt"] - g["cash"] - g["st_investments"] - g["lt_investments"]
    # operating view by default; if it is far below the financing view, a balance-sheet line was
    # probably missed (e.g. oil & gas properties under a company-specific tag) -> use the financing view
    suspect = (fin_ic > 0) & (op_ic < 0.5 * fin_ic)
    g["ic"] = op_ic.where(~suspect, fin_ic).fillna(fin_ic)
    avg_ic = (g["ic"] + g["ic"].shift(1)) / 2
    lo_c, hi_c = M["roic_level"]["cap"]
    g["roic"] = pd.Series(safe_div(g["nopat"], avg_ic.where(avg_ic > 0)), index=g.index).clip(lo_c, hi_c)
    # negative/zero invested capital with positive NOPAT = extremely capital-light: treat as the cap
    g.loc[(avg_ic <= 0) & (g["nopat"] > 0), "roic"] = hi_c
    g["avg_assets"] = (g["total_assets"] + g["total_assets"].shift(1)) / 2
    # capitalizing development/software moves spending from operating to investing cash flow, so
    # raw CFO flatters companies that capitalize; cash conversion and accruals use the adjusted CFO
    g["adj_cfo"] = g["cfo"] - g["cap_software"]
    g["fcf"] = g["cfo"] - g["capex"]
    g["owner_fcf"] = g["cfo"] - g["capex"] - g["cap_software"] - g["sbc"].fillna(0)
    g["ofps"] = safe_div(g["owner_fcf"], g["shares_diluted"])
    # Piotroski components
    g["roa"] = safe_div(g["net_income"], g["avg_assets"])
    g["lev"] = safe_div(g["lt_debt"], g["avg_assets"])
    g["cur_ratio"] = safe_div(g["current_assets"], g["current_liabilities"])
    g["gm"] = safe_div(g["gross_profit"], g["revenue"])
    g["turnover"] = safe_div(g["revenue"], g["avg_assets"])
    # Dechow inputs
    wc = (g["current_assets"] - g["cash"] - g["st_investments"]) - (
        g["current_liabilities"] - g["st_debt"] - g["short_borrowings"])
    nco = (g["total_assets"] - g["current_assets"] - g["lt_investments"]) - (
        g["total_liab"] - g["current_liabilities"] - g["lt_debt"])
    fin = (g["st_investments"] + g["lt_investments"]) - g["total_debt"]
    g["rsst_acc"] = safe_div(wc.diff() + nco.diff() + fin.diff(), g["avg_assets"])
    g["ch_rec"] = safe_div(g["receivables"].diff(), g["avg_assets"])
    g["ch_inv"] = safe_div(g["inventory"].diff(), g["avg_assets"])
    g["soft_assets"] = safe_div(g["total_assets"] - g["ppe_net"].fillna(0) - g["cash"], g["total_assets"])
    cash_sales = g["revenue"] - g["receivables"].diff()
    g["ch_cs"] = safe_div(cash_sales, cash_sales.shift(1)) - 1
    g["ch_roa"] = g["roa"] - g["roa"].shift(1)
    g["issue"] = ((g["debt_issued"] > 0) | (g["equity_issued"] > 0)).astype(float)
    return g


def window(s, n):
    return s.iloc[-n:] if len(s) >= n else s.iloc[0:0]


def growth_smoothed(s, w, k):
    """Annualized growth between the average of the first k and last k values of a w-year window."""
    s = s.dropna()
    if len(s) < w + 1:
        return np.nan
    s = s.iloc[-(w + 1):]
    start, end = s.iloc[:k].mean(), s.iloc[-k:].mean()
    years = w - (k - 1)
    if end <= 0:
        return -1.0          # owner FCF per share negative at the end: treated as -100%
    if start <= 0:
        return 1.0           # turned positive: capped at +100%
    return (end / start) ** (1 / years) - 1


def company_metrics(g):
    t = g.iloc[-1]
    prev = g.iloc[-2] if len(g) > 1 else None
    out = {"fy_end": t["fy_end"], "years": len(g)}
    r = g["roic"].dropna()
    w = M["roic_level"]["window"]
    out["roic_median_10y"] = r.iloc[-w:].median() if len(r) >= CFG["history"]["min_years_for_trend"] else np.nan
    wb = M["roic_bad_years"]["window"]
    out["roic_bad_years_10y"] = int((r.iloc[-wb:] < M["roic_bad_years"]["hurdle"]).sum()) if len(r) >= CFG["history"]["min_years_for_trend"] else np.nan
    # Piotroski (latest year vs prior year), score on available tests
    if prev is not None:
        tests = {
            "roa_pos": t["roa"] > 0 if pd.notna(t["roa"]) else None,
            "cfo_pos": t["cfo"] > 0 if pd.notna(t["cfo"]) else None,
            "d_roa": t["roa"] > prev["roa"] if pd.notna(t["roa"]) and pd.notna(prev["roa"]) else None,
            "cfo_gt_ni": t["cfo"] > t["net_income"] if pd.notna(t["cfo"]) and pd.notna(t["net_income"]) else None,
            "d_lev": t["lev"] < prev["lev"] if pd.notna(t["lev"]) and pd.notna(prev["lev"]) else None,
            "d_cur": t["cur_ratio"] > prev["cur_ratio"] if pd.notna(t["cur_ratio"]) and pd.notna(prev["cur_ratio"]) else None,
            "no_dil": t["shares_diluted"] <= prev["shares_diluted"] if pd.notna(t["shares_diluted"]) and pd.notna(prev["shares_diluted"]) else None,
            "d_gm": t["gm"] > prev["gm"] if pd.notna(t["gm"]) and pd.notna(prev["gm"]) else None,
            "d_turn": t["turnover"] > prev["turnover"] if pd.notna(t["turnover"]) and pd.notna(prev["turnover"]) else None,
        }
        avail = [v for v in tests.values() if v is not None]
        out["piotroski"] = sum(avail) * 9 / len(avail) if len(avail) >= 7 else np.nan
        out["piotroski_tests"] = len(avail)
    # owner FCF per share growth
    k = M["owner_fcf_per_share_growth"]["smoothing_years"]
    for w in M["owner_fcf_per_share_growth"]["windows"]:
        out[f"ofps_growth_{w}y"] = growth_smoothed(g["ofps"], w, k)
    # dilution
    w = M["net_dilution"]["window"]
    sh = g["shares_diluted"].where(g["shares_diluted"] > 0).dropna()
    out["dilution_5y"] = (sh.iloc[-1] / sh.iloc[-(w + 1)]) ** (1 / w) - 1 if len(sh) >= w + 1 else np.nan
    # SBC burden
    w = M["sbc_burden"]["window"]
    sbc, fcf, rev = window(g["sbc"], w).sum(), window(g["fcf"], w).sum(), window(g["revenue"], w).sum()
    out["sbc_to_fcf"] = (sbc / fcf if fcf > 0 else (9.99 if sbc > 0 else np.nan)) if len(g) >= w else np.nan
    out["sbc_to_revenue"] = sbc / rev if rev > 0 else np.nan
    # cash conversion
    w = M["cash_conversion"]["window"]
    ni = window(g["net_income"], w).sum()
    adj_cfo = window(g["adj_cfo"], w).sum()
    out["cash_conversion_5y"] = adj_cfo / ni if ni > 0 and len(g) >= w else np.nan
    # accruals (v1.5): (NI - (CFO - capitalized dev/software)) / average total assets
    w = M["accruals"]["window"]
    acc = safe_div(g["net_income"] - g["adj_cfo"], g["avg_assets"])
    out["accruals_3y"] = pd.Series(acc).iloc[-w:].mean() if len(g) > w else np.nan
    # working capital gaps
    n, gap = M["working_capital"]["consecutive_years"], M["working_capital"]["gap_pp"]
    gr = g["revenue"].pct_change()
    rec_gap = g["receivables"].pct_change() - gr
    inv_gap = (g["inventory"].replace(0, np.nan).pct_change()) - gr
    out["wc_rec_gap_last"] = rec_gap.iloc[-1]
    out["wc_inv_gap_last"] = inv_gap.iloc[-1]
    out["wc_flag"] = bool(((rec_gap.iloc[-n:] > gap).all() and rec_gap.iloc[-n:].notna().all()) or
                          ((inv_gap.iloc[-n:] > gap).all() and inv_gap.iloc[-n:].notna().all()))
    # Dechow F (latest year; inputs winsorized later across panel)
    for c in ("rsst_acc", "ch_rec", "ch_inv", "soft_assets", "ch_cs", "ch_roa", "issue"):
        out["dechow_" + c] = t[c]
    # asset growth
    w = M["asset_growth"]["window"]
    ta = g["total_assets"].dropna()
    out["asset_growth_3y"] = (ta.iloc[-1] / ta.iloc[-(w + 1)]) ** (1 / w) - 1 if len(ta) >= w + 1 else np.nan
    # underinvestment
    n = M["underinvestment"]["consecutive_years"]
    ratio = pd.Series(safe_div(g["capex"], g["da"]))
    out["capex_to_da_3y"] = ratio.iloc[-n:].mean() if len(g) >= n else np.nan
    out["underinvest_flag"] = bool(len(g) >= n and (ratio.iloc[-n:] < M["underinvestment"]["capex_to_da_below"]).all())
    # R&D through downturns
    w = M["rnd_downturn"]["window"]
    if g["rnd"].notna().sum() >= 3:
        rg, rv = g["rnd"].pct_change().iloc[-w:], gr.iloc[-w:]
        out["rnd_cut_in_downturn_count"] = int(((rv < 0) & (rg < -M["rnd_downturn"]["cut_threshold"])).sum())
        out["rnd_downturn_years"] = int((rv < 0).sum())
        cuts = rg[(rv < 0)]
        out["rnd_max_cut_in_downturn"] = float(-cuts.min()) if len(cuts.dropna()) and cuts.min() < 0 else 0.0
    # cycle context: operating margin vs its own history, and how cyclical the company is
    cp = M["cycle_peak"]
    om = pd.Series(safe_div(g["ebit"], g["revenue"])).iloc[-cp["window"]:].dropna()
    if len(om) >= CFG["history"]["min_years_for_trend"]:
        out["op_margin_recent"] = om.iloc[-cp["recent_years"]:].mean()
        out["op_margin_median_10y"] = om.median()
        out["op_margin_own_pct"] = (om <= om.iloc[-1]).mean()
        out["op_margin_std_10y"] = om.std()
        out["revenue_growth_std_10y"] = gr.iloc[-cp["window"]:].std()
        out["had_downturn"] = bool((gr.iloc[-cp["window"]:] <= -cp["downturn_revenue_drop"]).any())
    # cash tax gap
    w = M["cash_tax_gap"]["window"]
    pt = window(g["pretax_income"], w).sum()
    if pt > 0 and len(g) >= w:
        out["book_etr_5y"] = window(g["income_tax"], w).sum() / pt
        out["cash_etr_5y"] = window(g["cash_taxes"], w).sum() / pt
        out["cash_tax_gap_5y"] = out["book_etr_5y"] - out["cash_etr_5y"]
    return out


def dechow_f(df):
    c = M["dechow_f"]["coef"]
    cols = ["rsst_acc", "ch_rec", "ch_inv", "soft_assets", "ch_cs", "ch_roa"]
    x = df[["dechow_" + k for k in cols] + ["dechow_issue"]].copy()
    for k in cols:  # winsorize 1/99 like the paper
        s = x["dechow_" + k]
        x["dechow_" + k] = s.clip(s.quantile(0.01), s.quantile(0.99))
    v = c["intercept"] + sum(c[k] * x["dechow_" + k] for k in cols) + c["issue"] * x["dechow_issue"]
    p = np.exp(v) / (1 + np.exp(v))
    return p / M["dechow_f"]["unconditional_p"]


def flags(met):
    """Turn metrics into green/amber/grey rows using config thresholds (sector-relative where set)."""
    rows = []

    def pct(col):
        return met.groupby("sector")[col].rank(pct=True)

    p = {c: pct(c) for c in ["roic_median_10y", "dilution_5y", "sbc_to_fcf",
                             "accruals_3y", "asset_growth_3y"]}
    roic_sector_median = met.groupby("sector")["roic_median_10y"].transform("median")
    cp = M["cycle_peak"]
    cyc = ((met["revenue_growth_std_10y"].rank(pct=True) > cp["cyclical_if_universe_pct_above"]) |
           (met["op_margin_std_10y"].rank(pct=True) > cp["cyclical_if_universe_pct_above"]))
    ratio = met["op_margin_recent"] / met["op_margin_median_10y"].where(met["op_margin_median_10y"] > 0)
    cyc = cyc & met["had_downturn"].fillna(False).astype(bool)
    met["cyclical"] = cyc
    met["cycle_peak"] = cyc & (ratio >= cp["margin_vs_median_at_least"]) & (met["op_margin_own_pct"] >= cp["own_history_pct_at_least"])
    met["margin_vs_median"] = ratio
    for i, m in met.iterrows():
        def add(pillar, metric, value, amber, rule, sector_pct=np.nan, info=False):
            status = "grey" if pd.isna(value) else ("amber" if amber else ("info" if info else "green"))
            rows.append(dict(ticker=m.ticker, sector=m.sector, pillar=pillar, metric=metric, value=value,
                             sector_pct=sector_pct, status=status, rule=rule))
        sp = {k: v.loc[i] for k, v in p.items()}
        add("economics", "ROIC median 10y", m.roic_median_10y, sp["roic_median_10y"] < M["roic_level"]["amber_if_sector_pct_below"],
            "bottom sector quartile", sp["roic_median_10y"])
        rb = M["roic_bad_years"]
        rb_info = m.sector in rb["info_only_sectors"]
        add("economics", "ROIC bad years (of 10)", m.roic_bad_years_10y,
            (not rb_info) and m.roic_bad_years_10y >= rb["amber_if_at_least"],
            f">= {rb['amber_if_at_least']} years below {rb['hurdle']:.0%}; utilities info only", info=rb_info)
        add("economics", "Piotroski F (0-9)", m.get("piotroski"), m.get("piotroski", 99) <= M["piotroski"]["amber_if_at_most"],
            f"<= {M['piotroski']['amber_if_at_most']}")
        g5, g10 = m.ofps_growth_5y, m.ofps_growth_10y
        of = M["owner_fcf_per_share_growth"]
        info_sector = m.sector in of["info_only_sectors"]
        add("capital_allocation", "Owner FCF/share growth 5y", g5,
            (not info_sector) and g5 < of["amber_if_5y_below"] and (pd.isna(g10) or g10 < of["amber_if_5y_below"]),
            "5y AND 10y negative (10y missing: 5y alone); utilities info only", info=info_sector)
        add("capital_allocation", "Owner FCF/share growth 10y", m.ofps_growth_10y, False, "info", info=True)
        add("capital_allocation", "Diluted shares CAGR 5y", m.dilution_5y,
            sp["dilution_5y"] > M["net_dilution"]["amber_if_sector_pct_above"] and (pd.isna(g5) or g5 < 0),
            "top 20% in sector AND per-share value not growing", sp["dilution_5y"])
        sb = M["sbc_burden"]
        add("capital_allocation", "SBC / FCF 3y", m.sbc_to_fcf,
            sp["sbc_to_fcf"] > sb["amber_if_sector_pct_above"] and m.sbc_to_fcf > sb["and_absolute_above"],
            f"top 10% in sector AND > {sb['and_absolute_above']:.0%}", sp["sbc_to_fcf"])
        add("capital_allocation", "Asset growth 3y", m.asset_growth_3y,
            sp["asset_growth_3y"] > M["asset_growth"]["amber_if_sector_pct_above"] and m.roic_median_10y < roic_sector_median.loc[i],
            "top 10% in sector AND ROIC below sector median", sp["asset_growth_3y"])
        heavy = m.sector in M["underinvestment"]["asset_heavy_sectors"]
        add("capital_allocation", "Capex / D&A 3y", m.capex_to_da_3y, heavy and m.underinvest_flag,
            "< 0.8 for 3 yrs (asset-heavy sectors)", info=not heavy)
        rd = M["rnd_downturn"]
        add("capital_allocation", "R&D cut in revenue-down year (count, 10y)", m.get("rnd_cut_in_downturn_count"),
            (m.get("rnd_cut_in_downturn_count") or 0) >= rd["amber_if_events_at_least"]
            or (m.get("rnd_max_cut_in_downturn") or 0) > rd["amber_if_single_cut_above"],
            f">= {rd['amber_if_events_at_least']} events OR one cut > {rd['amber_if_single_cut_above']:.0%}")
        add("accounting", "Cash conversion 5y", m.cash_conversion_5y, m.cash_conversion_5y < M["cash_conversion"]["amber_if_below"],
            f"< {M['cash_conversion']['amber_if_below']}")
        add("accounting", "Accruals 3y (NI-adj. CFO)/assets", m.accruals_3y, sp["accruals_3y"] > M["accruals"]["amber_if_sector_pct_above"],
            "top 10% in sector", sp["accruals_3y"])
        add("accounting", "Receivable/inventory growth gap", m.wc_rec_gap_last, m.wc_flag,
            f"> {M['working_capital']['gap_pp']:.0%} for {M['working_capital']['consecutive_years']} yrs")
        add("accounting", "Dechow F-score", m.dechow_f, m.dechow_f >= M["dechow_f"]["amber_if_at_least"],
            f">= {M['dechow_f']['amber_if_at_least']}")
        add("context", "Possible cycle peak (recent margin / 10y median)", m.margin_vs_median, False,
            "info: cyclical (volatile, with a revenue drop >= 5% in 10y) and recent margin >= 1.25x its 10y median, near its 10y high",
            info=bool(m.cycle_peak))
        add("accounting", "Book minus cash tax rate 5y", m.get("cash_tax_gap_5y"),
            (m.get("cash_tax_gap_5y") or 0) > M["cash_tax_gap"]["amber_if_gap_above"],
            f"> {M['cash_tax_gap']['amber_if_gap_above']:.0%}")
    return pd.DataFrame(rows)


def main():
    OUT_DIR.mkdir(exist_ok=True)
    con = duckdb.connect(str(DB_PATH))
    excl = CFG["universe"]["excluded_sectors"]
    f = con.execute("SELECT f.*, u.sector, u.name FROM fundamentals f JOIN universe u USING (ticker)").df()
    f = f[~f.sector.isin(excl)].sort_values(["ticker", "fy_end"])
    recs = []
    for tk, g in f.groupby("ticker"):
        d = derive(g.reset_index(drop=True))
        r = company_metrics(d)
        r.update(ticker=tk, sector=g.sector.iloc[0], name=g.name.iloc[0])
        recs.append(r)
    met = pd.DataFrame(recs)
    met["dechow_f"] = dechow_f(met)
    fl = flags(met)
    fl["config_version"] = CFG["version"]
    con.execute("CREATE OR REPLACE TABLE metrics AS SELECT * FROM met")
    con.execute("CREATE OR REPLACE TABLE flags AS SELECT * FROM fl")
    met.to_csv(OUT_DIR / "out_metrics.csv", index=False)
    fl.to_csv(OUT_DIR / "out_flags.csv", index=False)
    s = fl.pivot_table(index="metric", columns="status", values="ticker", aggfunc="count", fill_value=0)
    print(f"companies: {len(met)}")
    print(s.to_string())


if __name__ == "__main__":
    main()
