"""Build an annual, point-in-time fundamentals table for the S&P 500 from the SEC
companyfacts bulk file (www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip).

Output: table `fundamentals` in screener.duckdb, one row per company per fiscal year end,
plus `field_sources` (which XBRL tag supplied each value) for auditing.
"""
import json
import zipfile
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd
import yaml

ROOT = Path(__file__).parent
CFG = yaml.safe_load(open(ROOT / "config.yaml"))
ANNUAL_FORMS = {"10-K", "10-K/A", "10-KT", "10-KT/A"}

# Field -> ordered list of us-gaap tags (first tag with a value for that period wins).
DURATION = {
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet",
                "SalesRevenueGoodsNet", "RevenuesNetOfInterestExpense"],
    "cost_of_revenue": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold",
                        "CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization"],
    "gross_profit": ["GrossProfit"],
    "operating_income": ["OperatingIncomeLoss"],
    "pretax_income": ["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
                      "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
                      "IncomeLossFromContinuingOperationsBeforeIncomeTaxesDomestic"],
    "income_tax": ["IncomeTaxExpenseBenefit"],
    "net_income": ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"],
    "cfo": ["NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets",
              "PaymentsToAcquireOtherPropertyPlantAndEquipment", "PaymentsForProceedsFromProductiveAssets",
              "PaymentsForCapitalImprovements"],
    "cap_software": ["PaymentsToDevelopSoftware", "PaymentsForSoftware"],
    "sbc": ["ShareBasedCompensation", "AllocatedShareBasedCompensationExpense"],
    "da": ["DepreciationDepletionAndAmortization", "DepreciationAmortizationAndAccretionNet",
           "DepreciationAndAmortization", "Depreciation"],
    "rnd": ["ResearchAndDevelopmentExpense", "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"],
    "cash_taxes": ["IncomeTaxesPaidNet", "IncomeTaxesPaid"],
    "acquisitions": ["PaymentsToAcquireBusinessesNetOfCashAcquired"],
    "buybacks": ["PaymentsForRepurchaseOfCommonStock"],
    "dividends": ["PaymentsOfDividends", "PaymentsOfDividendsCommonStock"],
    "debt_issued": ["ProceedsFromIssuanceOfLongTermDebt", "ProceedsFromIssuanceOfDebt",
                    "ProceedsFromIssuanceOfSeniorLongTermDebt"],
    "equity_issued": ["ProceedsFromIssuanceOfCommonStock"],
    "goodwill_impairment": ["GoodwillImpairmentLoss"],
    "interest_expense": ["InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt",
                         "InterestAndDebtExpense"],
}
SHARES = {"shares_diluted": ["WeightedAverageNumberOfDilutedSharesOutstanding"]}
INSTANT = {
    "total_assets": ["Assets"],
    "current_assets": ["AssetsCurrent"],
    "current_liabilities": ["LiabilitiesCurrent"],
    "total_liabilities": ["Liabilities"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue",
             "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"],
    "st_investments": ["ShortTermInvestments", "MarketableSecuritiesCurrent",
                       "AvailableForSaleSecuritiesDebtSecuritiesCurrent", "AvailableForSaleSecuritiesCurrent",
                       "HeldToMaturitySecuritiesCurrent"],
    "cash_and_sti": ["CashCashEquivalentsAndShortTermInvestments"],
    "lt_investments": ["LongTermInvestments", "MarketableSecuritiesNoncurrent",
                       "AvailableForSaleSecuritiesDebtSecuritiesNoncurrent"],
    "receivables": ["AccountsReceivableNetCurrent", "ReceivablesNetCurrent"],
    "inventory": ["InventoryNet"],
    "ppe_net": ["PropertyPlantAndEquipmentNet",
                "OilAndGasPropertyFullCostMethodNet", "OilAndGasPropertySuccessfulEffortMethodNet",
                "PublicUtilitiesPropertyPlantAndEquipmentNet",
                "PropertyPlantAndEquipmentAndFinanceLeaseRightOfUseAssetAfterAccumulatedDepreciationAndAmortization"],
    "ppe_gross": ["PropertyPlantAndEquipmentGross"],
    "goodwill": ["Goodwill"],
    "intangibles": ["IntangibleAssetsNetExcludingGoodwill", "FiniteLivedIntangibleAssetsNet"],
    "lt_debt": ["LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations"],
    "st_debt": ["LongTermDebtCurrent", "DebtCurrent", "LongTermDebtAndCapitalLeaseObligationsCurrent"],
    "short_borrowings": ["ShortTermBorrowings", "CommercialPaper"],
    "equity": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "equity_total": ["StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest", "StockholdersEquity"],
}


def _d(s):
    return date.fromisoformat(s)


def annual_ends(gaap):
    """Fiscal year end dates = ends of ~1-year durations reported in 10-K filings."""
    ends = set()
    for tag in ("NetIncomeLoss", "ProfitLoss", "NetCashProvidedByUsedInOperatingActivities",
                "Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax"):
        for unit in gaap.get(tag, {}).get("units", {}).values():
            for f in unit:
                if f.get("form") in ANNUAL_FORMS and "start" in f:
                    days = (_d(f["end"]) - _d(f["start"])).days
                    if 350 <= days <= 380:
                        ends.add(f["end"])
    ends = sorted(ends)
    # drop near-duplicate ends (e.g. 52/53-week calendars reported both ways)
    out = []
    for e in ends:
        if out and (_d(e) - _d(out[-1])).days < 300:
            out[-1] = e
        else:
            out.append(e)
    return out


def pick(gaap, tags, end, duration, unit_name):
    """Earliest-filed (point-in-time) annual value for a period end; first tag that has one."""
    for tag in tags:
        facts = gaap.get(tag, {}).get("units", {}).get(unit_name, [])
        cands = []
        for f in facts:
            if f["end"] != end or f.get("form") not in ANNUAL_FORMS:
                continue
            if duration:
                if "start" not in f:
                    continue
                if not 350 <= (_d(f["end"]) - _d(f["start"])).days <= 380:
                    continue
            elif "start" in f:
                continue
            cands.append(f)
        if cands:
            key = (lambda f: f["filed"]) if CFG["universe"]["point_in_time"] else (lambda f: [-ord(c) for c in f["filed"]])
            best = sorted(cands, key=key)[0]
            return best["val"], tag, best["filed"]
    return None, None, None


def split_adjusted_shares(gaap, tags, unit="shares"):
    """Annual diluted share counts, as first reported but restated to today's share basis.
    Consecutive 10-K filings report overlapping years; a jump in the same period's value
    between two filings (ratio far from 1) is a split (or reverse split)."""
    for tag in tags:
        facts = [f for f in gaap.get(tag, {}).get("units", {}).get(unit, [])
                 if f.get("form") in ANNUAL_FORMS and "start" in f
                 and 350 <= (_d(f["end"]) - _d(f["start"])).days <= 380 and f["val"]]
        if facts:
            break
    else:
        return {}, None
    by_filing = {}
    for f in facts:
        by_filing.setdefault((f["filed"], f["accn"]), {})[f["end"]] = f["val"]
    filings = sorted(by_filing)
    factor_after = [1.0] * len(filings)          # cumulative factor to restate a filing to today
    ratios = []
    for i in range(len(filings) - 1):
        a, b = by_filing[filings[i]], by_filing[filings[i + 1]]
        common = sorted(set(a) & set(b))
        r = b[common[-1]] / a[common[-1]] if common else 1.0
        ratios.append(r if abs(r - 1) > 0.3 else 1.0)
    for i in range(len(filings) - 2, -1, -1):
        factor_after[i] = factor_after[i + 1] * ratios[i]
    out = {}
    for i, fk in enumerate(filings):
        for end, val in by_filing[fk].items():
            if end not in out:                   # earliest filing first = point in time
                out[end] = (val * factor_after[i], fk[0])
    return out, tag


def company_rows(d):
    gaap = d["facts"].get("us-gaap", {})
    ends = annual_ends(gaap)[-CFG["history"]["max_years"]:]
    rows, sources = [], []
    shares, sh_tag = split_adjusted_shares(gaap, SHARES["shares_diluted"])
    eps, _ = split_adjusted_shares(gaap, ["EarningsPerShareDiluted"], unit="USD/shares")
    for end in ends:
        row = {"fy_end": end}
        filed_dates = []
        for spec, duration, unit in ((DURATION, True, "USD"), (INSTANT, False, "USD")):
            for field, tags in spec.items():
                val, tag, filed = pick(gaap, tags, end, duration, unit)
                row[field] = val
                if tag:
                    sources.append({"fy_end": end, "field": field, "tag": tag})
                    filed_dates.append(filed)
        val, filed = shares.get(end, (None, None))
        src = f"{sh_tag} (split-adjusted)"
        if val is None and end in eps and eps[end][0] and row.get("net_income"):
            val, filed = row["net_income"] / eps[end][0], eps[end][1]   # multi-class companies (e.g. GOOGL)
            src = "NetIncomeLoss / EarningsPerShareDiluted (split-adjusted)"
            if val <= 0:
                val = None
        row["shares_diluted"] = val
        if val is not None:
            sources.append({"fy_end": end, "field": "shares_diluted", "tag": src})
            filed_dates.append(filed)
        row["filed"] = min(filed_dates) if filed_dates else None
        rows.append(row)
    return rows, sources


def main():
    uni = pd.read_csv(ROOT / "data" / "constituents.csv")
    uni = uni.rename(columns={"Symbol": "ticker", "Security": "name", "GICS Sector": "sector",
                              "GICS Sub-Industry": "sub_industry", "CIK": "cik"})
    uni = uni.drop_duplicates("cik")          # dual share classes (GOOGL/GOOG etc.) -> one company
    z = zipfile.ZipFile(ROOT / "data" / "companyfacts.zip")
    have = set(z.namelist())
    all_rows, all_src, missing = [], [], []
    for r in uni.itertuples():
        fn = f"CIK{int(r.cik):010d}.json"
        if fn not in have:
            missing.append(r.ticker)
            continue
        rows, src = company_rows(json.loads(z.read(fn)))
        for x in rows:
            x.update(ticker=r.ticker)
        for x in src:
            x.update(ticker=r.ticker)
        all_rows += rows
        all_src += src
    f = pd.DataFrame(all_rows)
    s = pd.DataFrame(all_src)
    con = duckdb.connect(str(ROOT / "screener.duckdb"))
    con.execute("CREATE OR REPLACE TABLE universe AS SELECT ticker, name, sector, sub_industry, cik FROM uni")
    con.execute("CREATE OR REPLACE TABLE fundamentals AS SELECT * FROM f")
    con.execute("CREATE OR REPLACE TABLE field_sources AS SELECT * FROM s")
    print(f"companies: {f.ticker.nunique()}, rows: {len(f)}, missing files: {missing}")
    cov = f.drop(columns=["ticker", "fy_end", "filed"]).notna().mean().sort_values()
    print("field coverage (share of company-years with a value):")
    print(cov.round(2).to_string())


if __name__ == "__main__":
    main()
