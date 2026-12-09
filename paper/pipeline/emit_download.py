"""Download (and cache) the EMIT L2A reflectance granules used by the scene figures.

Granules are looked up in NASA CMR by the acquisition timestamp in the scene's
`fid` (configs/scenes.yaml) and downloaded from LP DAAC with an Earthdata
Login. Files land in a persistent cache that lives outside outputs/ and outside
git (`granule_cache` in configs/paper.yaml, overridable with
$EMIT_GRANULE_CACHE), so each granule is downloaded once:

    <cache>/<GranuleUR>/<GranuleUR>.nc

Downloads resume from a .part file if interrupted, and are verified against
the SHA-512 checksum CMR publishes before being moved into place.

Earthdata credentials, in order of precedence:
  1. $EARTHDATA_TOKEN                       (bearer token from urs.earthdata.nasa.gov)
  2. $EARTHDATA_USERNAME / $EARTHDATA_PASSWORD
  3. ~/.netrc:  machine urs.earthdata.nasa.gov login <user> password <pass>

Usage:
    python pipeline/emit_download.py --check          # test the login (1 kB ranged read)
    python pipeline/emit_download.py                  # every scene in configs/scenes.yaml with a fid
    python pipeline/emit_download.py FC-8 FC-35       # specific scenes
    python pipeline/emit_download.py --list           # show cache status
"""

import argparse
import hashlib
import json
import netrc
import os
import re
import sys
import time
from pathlib import Path

import requests
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as C

CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
URS = "urs.earthdata.nasa.gov"
SHORT_NAME = "EMITL2ARFL"
CHUNK = 8 << 20


# ------------------------------------------------------------------ config --
def cache_dir():
    env = os.environ.get("EMIT_GRANULE_CACHE")
    d = Path(os.path.expanduser(env)) if env else C.CFG["granule_cache"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def scenes_config():
    with open(C.PAPER_DIR / "configs" / "scenes.yaml") as f:
        return yaml.safe_load(f)


# -------------------------------------------------------------------- auth --
class EarthdataSession(requests.Session):
    """Keeps credentials across the LP DAAC -> URS -> CloudFront redirect
    chain, but only sends them to URS (NASA's documented pattern)."""

    def __init__(self):
        super().__init__()
        token = os.environ.get("EARTHDATA_TOKEN")
        if token:
            self.headers["Authorization"] = f"Bearer {token}"
            return
        user, pw = os.environ.get("EARTHDATA_USERNAME"), os.environ.get("EARTHDATA_PASSWORD")
        if not (user and pw):
            try:
                auth = netrc.netrc().authenticators(URS)
            except (FileNotFoundError, netrc.NetrcParseError):
                auth = None
            if not auth:
                raise SystemExit(
                    "No Earthdata credentials. Set $EARTHDATA_TOKEN, or $EARTHDATA_USERNAME/"
                    f"$EARTHDATA_PASSWORD, or add to ~/.netrc:\n  machine {URS} login <user> password <pass>\n"
                    "(chmod 600 ~/.netrc). Register at https://urs.earthdata.nasa.gov/.")
            user, pw = auth[0], auth[2]
        self.auth = (user, pw)

    def rebuild_auth(self, prepared_request, response):
        headers = prepared_request.headers
        if "Authorization" in headers and self.auth is not None:
            orig = requests.utils.urlparse(response.request.url).hostname
            new = requests.utils.urlparse(prepared_request.url).hostname
            if orig != new and new != URS and orig != URS:
                del headers["Authorization"]
        elif self.auth is None and "Authorization" in headers:
            # bearer token: drop it when leaving NASA hosts (signed S3/CloudFront URL)
            new = requests.utils.urlparse(prepared_request.url).hostname or ""
            if not new.endswith("nasa.gov"):
                del headers["Authorization"]


# --------------------------------------------------------------------- CMR --
def timestamp(fid):
    m = re.search(r"(\d{8}t\d{6})", fid.lower())
    if not m:
        raise ValueError(f"no YYYYMMDDTHHMMSS timestamp in fid {fid!r}")
    return m.group(1).upper()


def cmr_lookup(fid, version="001"):
    """-> dict(granule, url, sha512, size) for the L2A RFL .nc of this fid.

    version: EMITL2ARFL collection version. 002 (reprocessed, 2026-11) drops the
    _<orbit>_<scene> suffix from the granule name but keeps the same file layout.
    """
    pat = f"EMIT_L2A_RFL_{version}_{timestamp(fid)}*"
    r = requests.get(CMR, params={"short_name": SHORT_NAME, "version": version, "readable_granule_name": pat,
                                  "options[readable_granule_name][pattern]": "true"}, timeout=60)
    r.raise_for_status()
    items = r.json()["items"]
    if len(items) != 1:
        raise RuntimeError(f"{fid}: CMR returned {len(items)} {SHORT_NAME} granules for {pat}")
    u = items[0]["umm"]
    gid = u["GranuleUR"]
    name = f"{gid}.nc"
    info = next(f for f in u["DataGranule"]["ArchiveAndDistributionInformation"] if f["Name"] == name)
    url = next(x["URL"] for x in u["RelatedUrls"] if x["URL"].startswith("https") and x["URL"].endswith(name))
    ck = info.get("Checksum", {})
    return dict(granule=gid, url=url, sha512=ck.get("Value") if ck.get("Algorithm") == "SHA-512" else None)


# ---------------------------------------------------------------- download --
def sha512(path):
    h = hashlib.sha512()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()


def _fmt(n):
    return f"{n / 1e9:.2f} GB"


def download(url, dest, expected_sha=None, session=None, retries=5):
    dest = Path(dest)
    part = dest.with_suffix(dest.suffix + ".part")
    s = session or EarthdataSession()
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with s.get(url, headers=headers, stream=True, timeout=(30, 300)) as r:
                if r.status_code == 416:          # .part already complete
                    break
                if r.status_code in (401, 403):
                    raise SystemExit(f"Earthdata login refused ({r.status_code}) for {url}. Check your "
                                     "credentials and that LP DAAC is authorised for your account.")
                r.raise_for_status()
                if have and r.status_code != 206:  # server ignored Range: start over
                    have = 0
                total = have + int(r.headers.get("content-length", 0))
                t0, got = time.time(), 0
                with open(part, "ab" if have else "wb") as f:
                    for b in r.iter_content(CHUNK):
                        f.write(b)
                        got += len(b)
                        if got % (256 << 20) < CHUNK:
                            rate = got / max(time.time() - t0, 1e-6) / 1e6
                            print(f"    {_fmt(have + got)} / {_fmt(total)}  ({rate:.1f} MB/s)", flush=True)
            break
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as e:
            print(f"    attempt {attempt}/{retries} failed: {e}; retrying in {10 * attempt} s", flush=True)
            time.sleep(10 * attempt)
    else:
        raise RuntimeError(f"download failed after {retries} attempts: {url}")
    if expected_sha:
        print("    verifying SHA-512 ...", flush=True)
        got = sha512(part)
        if got != expected_sha:
            bad = part.with_suffix(".corrupt")
            part.rename(bad)
            raise RuntimeError(f"checksum mismatch for {dest.name} (moved to {bad}); rerun to re-download")
    part.rename(dest)
    return dest


def granule_path(name, download_missing=True, session=None):
    """Local path of the scene's L2A RFL .nc, downloading it into the cache if needed.

    Scenes with an explicit `nc_file` (e.g. the local test-scene) use that file as is.
    """
    cfg = scenes_config()[name]
    if "nc_file" in cfg:
        p = Path(os.path.expanduser(cfg["nc_file"]))
        p = p if p.is_absolute() else (C.PAPER_DIR / "configs" / p).resolve()
        if not p.exists():
            raise SystemExit(f"{name}: nc_file {p} does not exist")
        return p
    root = cache_dir()
    gid = cfg.get("granule")
    if gid and (root / gid / f"{gid}.nc").exists():
        return root / gid / f"{gid}.nc"
    if not download_missing:
        raise SystemExit(f"{name}: granule not in cache {root}; run pipeline/emit_download.py {name}")
    info = cmr_lookup(cfg["fid"], str(cfg.get("rfl_version", "001")))
    if gid and gid != info["granule"]:
        print(f"  note: scenes.yaml granule {gid} != CMR {info['granule']}; using CMR")
    d = root / info["granule"]
    d.mkdir(exist_ok=True)
    dest = d / f"{info['granule']}.nc"
    if dest.exists():
        return dest
    print(f"{name}: downloading {info['granule']} -> {d}", flush=True)
    download(info["url"], dest, info["sha512"], session=session)
    (d / "cmr.json").write_text(json.dumps(dict(fid=cfg["fid"], **info), indent=2))
    print(f"{name}: ok ({_fmt(dest.stat().st_size)})", flush=True)
    return dest


def check_login():
    cfg = next(c for c in scenes_config().values() if "fid" in c)
    info = cmr_lookup(cfg["fid"])
    r = EarthdataSession().get(info["url"], headers={"Range": "bytes=0-1023"}, timeout=60)
    ok = r.status_code in (200, 206) and r.content[:4] == b"\x89HDF"
    print(f"Earthdata login {'OK' if ok else 'FAILED'} (HTTP {r.status_code}) for {info['granule']}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenes", nargs="*", help="scene keys in configs/scenes.yaml (default: all with a fid)")
    ap.add_argument("--check", action="store_true", help="only test the Earthdata login")
    ap.add_argument("--list", action="store_true", help="show cache status and exit")
    a = ap.parse_args()
    if a.check:
        sys.exit(0 if check_login() else 1)
    cfg = scenes_config()
    names = a.scenes or [k for k, v in cfg.items() if "fid" in v and "nc_file" not in v]
    print("granule cache:", cache_dir())
    if a.list:
        for n in names:
            gid = cfg[n].get("granule")
            p = cache_dir() / str(gid) / f"{gid}.nc"
            print(f"  {n:8s} {gid}  {'cached' if p.exists() else 'missing'}")
        return
    s = EarthdataSession()
    for n in names:
        print(f"{n}: {granule_path(n, session=s)}")


if __name__ == "__main__":
    main()
