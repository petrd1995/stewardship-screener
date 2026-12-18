"""Download the inputs: SEC companyfacts bulk file (~1.4 GB) and the S&P 500 list with GICS sectors.

    SEC_USER_AGENT="Your Name your@email" python download.py [--force]

Files already present are kept unless --force is given.
"""
import sys
import urllib.request

from common import CFG, DATA_DIR, sec_user_agent


def fetch(url, dest, headers):
    if dest.exists() and "--force" not in sys.argv:
        print(f"keep {dest.name} ({dest.stat().st_size / 1e6:.0f} MB); use --force to refresh")
        return
    print(f"download {url}")
    req = urllib.request.Request(url, headers=headers)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as fh:
        while chunk := r.read(1 << 20):
            fh.write(chunk)
    tmp.replace(dest)
    print(f"  -> {dest} ({dest.stat().st_size / 1e6:.0f} MB)")


def main():
    DATA_DIR.mkdir(exist_ok=True)
    src = CFG["sources"]
    fetch(src["companyfacts_url"], DATA_DIR / "companyfacts.zip", {"User-Agent": sec_user_agent()})
    fetch(src["constituents_url"], DATA_DIR / "constituents.csv", {"User-Agent": "stewardship-screener"})


if __name__ == "__main__":
    main()
