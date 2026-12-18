"""Unit tests on small synthetic inputs (no SEC download needed): python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import build_fundamentals as bf  # noqa: E402
import metrics as mt  # noqa: E402


# ---------- build_fundamentals ----------

def _fact(val, end, filed, start=None, form="10-K", accn=None):
    f = {"val": val, "end": end, "filed": filed, "form": form, "accn": accn or f"acc-{filed}"}
    if start:
        f["start"] = start
    return f


def test_pick_takes_first_reported_value():
    gaap = {"NetIncomeLoss": {"units": {"USD": [
        _fact(120, "2023-12-31", "2025-02-01", start="2023-01-01"),   # later restatement
        _fact(100, "2023-12-31", "2024-02-01", start="2023-01-01"),   # first reported
        _fact(30, "2023-12-31", "2024-02-01", start="2023-10-01"),    # a quarter: ignored
    ]}}}
    val, tag, filed = bf.pick(gaap, ["NetIncomeLoss"], "2023-12-31", True, "USD")
    assert (val, tag, filed) == (100, "NetIncomeLoss", "2024-02-01")


def test_pick_falls_back_to_next_tag():
    gaap = {"SalesRevenueNet": {"units": {"USD": [_fact(50, "2023-12-31", "2024-02-01", start="2023-01-01")]}}}
    val, tag, _ = bf.pick(gaap, bf.DURATION["revenue"], "2023-12-31", True, "USD")
    assert (val, tag) == (50, "SalesRevenueNet")


def test_split_adjusted_shares_restates_pre_split_years():
    tag = "WeightedAverageNumberOfDilutedSharesOutstanding"
    facts = [
        # 10-K filed 2023: FY2021 and FY2022 on the old basis
        _fact(100, "2021-12-31", "2023-02-01", start="2021-01-01"),
        _fact(98, "2022-12-31", "2023-02-01", start="2022-01-01"),
        # 10-K filed 2024 after a 4:1 split: FY2022 restated, FY2023 new
        _fact(392, "2022-12-31", "2024-02-01", start="2022-01-01"),
        _fact(390, "2023-12-31", "2024-02-01", start="2023-01-01"),
    ]
    out, used = bf.split_adjusted_shares({tag: {"units": {"shares": facts}}}, [tag])
    assert used == tag
    assert out["2021-12-31"][0] == pytest.approx(400)
    assert out["2022-12-31"][0] == pytest.approx(392)
    assert out["2023-12-31"][0] == pytest.approx(390)


# ---------- metrics ----------

FIELDS = list(bf.DURATION) + list(bf.INSTANT) + ["shares_diluted"]


def company(n=11, **over):
    """A steady synthetic company: revenue +5%/yr, net income 10% of revenue, CFO = 1.2x net income."""
    yrs = np.arange(n)
    rev = 1000 * 1.05 ** yrs
    base = {k: np.full(n, np.nan) for k in FIELDS}
    base.update(
        revenue=rev, cost_of_revenue=0.6 * rev, operating_income=0.15 * rev, pretax_income=0.13 * rev,
        income_tax=0.03 * rev, net_income=0.10 * rev, cfo=0.12 * rev, capex=0.04 * rev, cap_software=0.0 * rev,
        sbc=0.01 * rev, da=0.04 * rev, rnd=0.05 * rev, cash_taxes=0.03 * rev, interest_expense=0.01 * rev,
        total_assets=1.5 * rev, current_assets=0.5 * rev, current_liabilities=0.3 * rev,
        total_liabilities=0.7 * rev, cash=0.1 * rev, receivables=0.15 * rev, inventory=0.1 * rev,
        ppe_net=0.5 * rev, goodwill=0.2 * rev, intangibles=0.05 * rev, lt_debt=0.3 * rev,
        equity=0.8 * rev, equity_total=0.8 * rev, shares_diluted=np.full(n, 100.0),
    )
    base.update({k: np.asarray(v, dtype=float) for k, v in over.items()})
    df = pd.DataFrame(base)
    df["fy_end"] = [f"{2015 + i}-12-31" for i in yrs]
    return df


def test_growth_smoothed():
    s = pd.Series([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])     # window 5, smoothing 3: 1 -> 2 over 3 years
    assert mt.growth_smoothed(s, 5, 3) == pytest.approx(2 ** (1 / 3) - 1)
    assert mt.growth_smoothed(pd.Series([1.0] * 5 + [-1.0] * 1), 5, 1) == -1.0   # negative at the end
    assert np.isnan(mt.growth_smoothed(pd.Series([1.0] * 3), 5, 3))              # too short


def test_accruals_subtract_capitalized_development_from_cfo():
    """v1.5: accruals = (NI - (CFO - capitalized dev/software)) / avg assets, as cash conversion does."""
    plain = mt.company_metrics(mt.derive(company()))
    rev = 1000 * 1.05 ** np.arange(11)
    capdev = mt.company_metrics(mt.derive(company(cap_software=0.05 * rev)))
    # same company, but 5% of revenue moved from operating costs into investing cash flow:
    # CFO is 5% of revenue higher, and so is the capitalized amount
    shifted = mt.company_metrics(mt.derive(company(cfo=0.17 * rev, cap_software=0.05 * rev)))
    assert capdev["accruals_3y"] > plain["accruals_3y"]          # less adjusted cash -> higher accruals
    assert shifted["accruals_3y"] == pytest.approx(plain["accruals_3y"])   # capitalizing no longer looks cleaner
    assert shifted["cash_conversion_5y"] == pytest.approx(plain["cash_conversion_5y"])


def test_accruals_value():
    rev = 1000 * 1.05 ** np.arange(11)
    m = mt.company_metrics(mt.derive(company(cap_software=0.02 * rev)))
    ni, cfo, cap = 0.10 * rev, 0.12 * rev, 0.02 * rev
    avg_ta = (1.5 * rev + np.r_[np.nan, 1.5 * rev[:-1]]) / 2
    expected = np.mean(((ni - (cfo - cap)) / avg_ta)[-3:])
    assert m["accruals_3y"] == pytest.approx(expected)


def test_core_metrics_on_steady_company():
    m = mt.company_metrics(mt.derive(company()))
    assert m["cash_conversion_5y"] == pytest.approx(1.2)
    assert m["roic_bad_years_10y"] == 0
    assert m["dilution_5y"] == pytest.approx(0.0)
    assert m["ofps_growth_10y"] == pytest.approx(0.05)
    assert 0 <= m["piotroski"] <= 9


def test_flags_statuses():
    rows = []
    for i, sector in enumerate(["Industrials"] * 6 + ["Utilities"] * 2):
        m = mt.company_metrics(mt.derive(company()))
        m.update(ticker=f"T{i}", sector=sector, name=f"Co {i}")
        rows.append(m)
    met = pd.DataFrame(rows)
    met.loc[0, "cash_conversion_5y"] = 0.5                     # below 0.8 -> amber
    met.loc[1, "piotroski"] = np.nan                           # missing -> grey, never green
    met["dechow_f"] = mt.dechow_f(met)
    fl = mt.flags(met)
    st = fl.set_index(["ticker", "metric"]).status
    assert st[("T0", "Cash conversion 5y")] == "amber"
    assert st[("T2", "Cash conversion 5y")] == "green"
    assert st[("T1", "Piotroski F (0-9)")] == "grey"
    assert st[("T6", "ROIC bad years (of 10)")] in {"info", "grey"}      # utilities: info only
    assert set(fl.status) <= {"green", "amber", "grey", "info"}
