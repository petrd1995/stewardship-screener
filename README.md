# stewardship-screener

Layer 1 of the stewardship screener: automated number checks for the S&P 500 (excluding Financials
and Real Estate), built from the SEC's XBRL bulk financials, plus a separate ranking view.

**The spec is the Screener design tab of the Stewardship doc**
(<https://claude.ai/artifact/3yEk97e4AE8dctCjyzQiEU#c968b033-a2b5>). It owns the metric definitions,
thresholds, decisions log, results and known data limits; this repo owns the code. Every threshold,
window and grouping lives in `config.yaml`, never in the code.

## Run

Python 3.11+.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# The SEC asks automated clients to identify themselves:
export SEC_USER_AGENT="Your Name your@email"            # PowerShell: $env:SEC_USER_AGENT="Your Name your@email"

python download.py            # data/companyfacts.zip (~1.4 GB) + data/constituents.csv; --force to refresh
python build_fundamentals.py  # annual point-in-time fundamentals (~30 s)
python metrics.py             # metrics + green / amber / grey / info flags
python rank.py                # ranking view (optional; never replaces the flags)
python -m pytest -q           # unit tests on synthetic data, no download needed
```

To try other settings without touching the production rules, copy `config.yaml` and point
`SCREENER_CONFIG` at the copy (the sandbox idea in the spec's App requirements).

## Outputs

`screener.duckdb` holds the tables `universe`, `fundamentals`, `field_sources` (which XBRL tag
supplied each value), `metrics`, `flags` and `ranking`. CSV copies go to `out/`:
`out_metrics.csv`, `out_flags.csv`, `out_ranking.csv`. Every flag row carries `config_version`.

Downloads (`data/`), outputs (`out/`) and the database are not committed; the pipeline rebuilds them.

## Files

| File | What it does |
|---|---|
| `config.yaml` | every threshold, window, sector grouping and ranking weight (the future parameter panel) |
| `common.py` | loads the config, repo-relative paths, the SEC User-Agent |
| `download.py` | fetches the SEC companyfacts bulk file and the S&P 500 list with GICS sectors |
| `build_fundamentals.py` | maps us-gaap tags to ~45 fields per fiscal year; values as first reported; split-adjusted shares |
| `metrics.py` | derived series, Layer 1 metrics, sector-relative flags |
| `rank.py` | eligibility, pillar scores, weighted rank, sector cap, Pareto-front marker |
| `tests/` | unit tests for the tag picking, split adjustment, metrics and flag statuses |
