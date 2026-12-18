"""Shared settings for the pipeline scripts: config, paths and the SEC request header."""
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).parent


def load_config(path=None):
    """Read config.yaml (or SCREENER_CONFIG, for a sandbox copy with other settings)."""
    path = Path(path or os.environ.get("SCREENER_CONFIG") or ROOT / "config.yaml")
    with open(path) as fh:
        return yaml.safe_load(fh)


CFG = load_config()
DATA_DIR = ROOT / CFG["paths"]["data_dir"]
OUT_DIR = ROOT / CFG["paths"]["out_dir"]
DB_PATH = ROOT / CFG["paths"]["db"]


def sec_user_agent():
    """The SEC asks automated clients to identify themselves ("Name email") in the User-Agent."""
    ua = os.environ.get("SEC_USER_AGENT") or CFG["sec"].get("user_agent") or ""
    if "@" not in ua:
        raise SystemExit('Set SEC_USER_AGENT to "Your Name your@email" (SEC fair-access rule).')
    return ua
