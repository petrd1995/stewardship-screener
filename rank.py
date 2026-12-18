"""Ranking view (separate from the flag screen, which it never replaces).

Eligible companies (few flags, enough data) get a sector-relative score per pillar; the rank score
is the weighted average of the pillar scores. A sector cap keeps the top list diverse, and a
weight-free Pareto check marks companies no other company beats on all three pillars.
Reads tables `metrics` and `flags`, writes table `ranking` and out_ranking.csv. Settings: config.yaml → ranking.
"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).parent
CFG = yaml.safe_load(open(ROOT / "config.yaml"))
R = CFG["ranking"]


def eligibility(flags):
    core = flags[flags.metric.isin(R["eligibility"]["core_metrics"])]
    e = pd.DataFrame({
        "red": flags[flags.status == "red"].groupby("ticker").size(),
        "amber": flags[flags.status == "amber"].groupby("ticker").size(),
        "grey_core": core[core.status == "grey"].groupby("ticker").size(),
    }).reindex(flags.ticker.unique()).fillna(0).astype(int)
    el = R["eligibility"]
    e["eligible"] = (e.red <= el["max_red"]) & (e.amber <= el["max_amber"]) & (e.grey_core <= el["max_grey_core"])
    return e


def pillar_scores(met):
    met = met.copy()
    for c, cap in R.get("score_caps", {}).items():
        met[c] = met[c].clip(upper=cap)
    for c, sectors in R.get("info_only", {}).items():
        met.loc[met.sector.isin(sectors), c] = np.nan
    out = pd.DataFrame(index=met.index)
    driver = pd.DataFrame(index=met.index)
    for pillar, cols in R["pillar_metrics"].items():
        pcts = pd.DataFrame({
            c: met.groupby("sector")[c].rank(pct=True, ascending=d > 0) for c, d in cols.items()
        })
        enough = pcts.notna().sum(axis=1) >= R["min_metrics_per_pillar"]
        out[pillar] = pcts.mean(axis=1).where(enough)
        driver[pillar] = pcts.fillna(-1).idxmax(axis=1).where(enough)   # strongest metric in the pillar
    return out, driver


def pareto_front(scores):
    x = scores.to_numpy()
    front = np.ones(len(x), dtype=bool)
    for i in range(len(x)):
        better_eq = (x >= x[i]).all(axis=1)
        strictly = (x > x[i]).any(axis=1)
        if (better_eq & strictly).any():
            front[i] = False
    return front


def main():
    con = duckdb.connect(str(ROOT / "screener.duckdb"))
    met = con.execute("SELECT * FROM metrics").df().set_index("ticker")
    flags = con.execute("SELECT * FROM flags").df()
    el = eligibility(flags)
    ps, drv = pillar_scores(met)                     # percentiles vs the full sector, not only eligible peers
    w = pd.Series(R["pillar_weights"])
    df = met[["name", "sector", "cyclical", "cycle_peak", "margin_vs_median"]].join(el).join(ps).join(drv.add_suffix("_driver"))
    df["score"] = (df[w.index] * w).sum(axis=1, min_count=len(w)) / w.sum()
    df["rankable"] = df.eligible & df.score.notna()
    r = df[df.rankable].sort_values("score", ascending=False).copy()
    r["rank"] = np.arange(1, len(r) + 1)
    r["pareto"] = pareto_front(r[list(w.index)])
    # top list with sector cap
    picked, per_sector = [], {}
    for tk, row in r.iterrows():
        if per_sector.get(row.sector, 0) < R["max_per_sector"]:
            picked.append(tk)
            per_sector[row.sector] = per_sector.get(row.sector, 0) + 1
        if len(picked) == R["top_n"]:
            break
    r["top_list"] = r.index.isin(picked)
    out = df.join(r[["rank", "pareto", "top_list"]]).reset_index()
    out["top_list"] = out["top_list"].fillna(False).astype(bool)
    out["pareto"] = out["pareto"].fillna(False).astype(bool)
    out["config_version"] = CFG["version"]
    con.execute("CREATE OR REPLACE TABLE ranking AS SELECT * FROM out")
    out.sort_values("rank").to_csv(ROOT / "out_ranking.csv", index=False)

    cols = ["rank", "ticker", "name", "sector", "score", "economics", "capital_allocation", "accounting", "amber", "pareto", "cycle_peak"]
    print(f"eligible and scored: {int(df.rankable.sum())} of {len(df)}; Pareto front: {int(r.pareto.sum())}")
    print(out[out.top_list].sort_values("rank")[cols].round(2).to_string(index=False))
    print("\nholdings:")
    print(out[out.ticker.isin(R["holdings"])][cols + ["eligible"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
