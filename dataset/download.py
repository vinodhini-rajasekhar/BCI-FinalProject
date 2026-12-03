#!/usr/bin/env python3
"""Download the MEG-MASC dataset (Gwilliams et al., 2023) from OSF.

MEG-MASC is split across four public OSF components (storage limits), which
together form one BIDS dataset (~107 GB). This script walks all four, merges
them into a single BIDS tree under ``dataset/meg-masc/`` (git-ignored), and
skips files that are already present with the expected size, so it can be
re-run to resume an interrupted download.

Only the Python standard library is needed.

OSF rate-limits its API (HTTP 429). The script waits and retries when that
happens, and caches the file list of each component in ``<out>/.osf_listing/``
so later runs skip the listing. An OSF personal access token (osf.io, Settings,
Personal access tokens) in the ``OSF_TOKEN`` environment variable gives higher
rate limits.

Examples
--------
    # See what would be downloaded (and how big it is) without downloading
    python dataset/download.py --dry-run

    # Metadata, events and stimuli for everyone, no raw MEG (~1.6 GB)
    python dataset/download.py --no-meg

    # Everything for subjects 01 and 02, session 0 only
    python dataset/download.py --subjects 01 02 --sessions 0

    # The full dataset (~107 GB)
    python dataset/download.py
"""

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

OSF_NODES = ["ag3kj", "h2tzn", "u5327", "dr4wy"]
API = "https://api.osf.io/v2/nodes/{node}/files/osfstorage/?page[size]=100"
RAW_MEG_EXTENSIONS = (".con", ".mrk")
DEFAULT_OUT = Path(__file__).resolve().parent / "meg-masc"
LISTING_DIR = ".osf_listing"  # cached file lists, inside --out
REQUEST_DELAY = 0.5  # seconds between API requests


def _request(url):
    req = urllib.request.Request(url, headers={"User-Agent": "meg-masc-downloader"})
    token = os.environ.get("OSF_TOKEN")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    return req


def _wait(exc, attempt):
    """Seconds to wait before retrying: honour Retry-After on 429/503, else back off."""
    if isinstance(exc, urllib.error.HTTPError):
        if exc.code in (429, 503):
            retry_after = exc.headers.get("Retry-After", "")
            if retry_after.isdigit():
                return min(int(retry_after) + 1, 900)
            return min(60 * 2 ** attempt, 600)  # rate limited: 1, 2, 4, 8, 10 ... min
        if 400 <= exc.code < 500:
            raise exc  # other client errors (404, 403) will not fix themselves
    return min(2 ** (attempt + 2), 120)


def open_url(url, timeout, retries=10):
    """urlopen with retries that ride out OSF rate limiting (HTTP 429)."""
    for attempt in range(retries + 1):
        try:
            return urllib.request.urlopen(_request(url), timeout=timeout)
        except OSError as exc:  # network errors, incl. HTTPError and timeouts
            if attempt == retries:
                raise
            wait = _wait(exc, attempt)
            print(f"  {exc}; retrying in {wait} s", file=sys.stderr)
            time.sleep(wait)


def get_json(url):
    time.sleep(REQUEST_DELAY)  # be polite to the OSF API
    with open_url(url, timeout=60) as resp:
        return json.load(resp)


def list_files(url):
    while url:
        page = get_json(url)
        for item in page["data"]:
            attrs = item["attributes"]
            if attrs["kind"] == "folder":
                yield from list_files(item["relationships"]["files"]["links"]["related"]["href"])
            else:
                yield attrs["materialized_path"], attrs["size"] or 0, item["links"]["download"]
        url = page["links"].get("next")


def wanted(path, args):
    name = os.path.basename(path)
    if name == ".DS_Store":
        return False
    if args.no_meg and path.endswith(RAW_MEG_EXTENSIONS):
        return False
    if path.startswith("/stimuli/"):
        return not args.no_stimuli and not (args.no_audio and path.endswith(".wav"))
    sub = re.search(r"sub-(\d+)", path)
    if sub and args.subjects and sub.group(1) not in args.subjects:
        return False
    ses = re.search(r"ses-(\d+)", path)
    if ses and args.sessions and ses.group(1) not in args.sessions:
        return False
    task = re.search(r"task-(\d+)", path)
    if task and args.tasks and task.group(1) not in args.tasks:
        return False
    return True


def download(url, dest, size, retries=4):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(retries + 1):
        try:
            with open_url(url, timeout=120) as resp, open(tmp, "wb") as fh:
                while chunk := resp.read(1 << 20):
                    fh.write(chunk)
            if size and tmp.stat().st_size != size:
                raise IOError(f"size mismatch for {dest}")
            tmp.replace(dest)
            return
        except Exception as exc:
            if attempt == retries:
                raise
            print(f"  retrying ({exc})", file=sys.stderr)
            time.sleep(2 ** (attempt + 2))


def node_listing(node, out, refresh):
    """File list of one OSF component, cached in <out>/.osf_listing/<node>.json."""
    cache = out / LISTING_DIR / f"{node}.json"
    if cache.exists() and not refresh:
        print(f"Using cached file list for OSF component {node}", file=sys.stderr)
        return json.loads(cache.read_text())
    print(f"Listing OSF component {node} ...", file=sys.stderr)
    files = list(list_files(API.format(node=node)))
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".json.part")
    tmp.write_text(json.dumps(files))
    tmp.replace(cache)
    return files


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"output directory (default: {DEFAULT_OUT})")
    p.add_argument("--subjects", nargs="+", help="two-digit subject ids, e.g. 01 02 (default: all 27)")
    p.add_argument("--sessions", nargs="+", choices=["0", "1"], help="session ids (default: both)")
    p.add_argument("--tasks", nargs="+", choices=["0", "1", "2", "3"], help="story/task ids (default: all 4)")
    p.add_argument("--no-meg", action="store_true", help="skip raw MEG (.con/.mrk), the bulk of the size")
    p.add_argument("--no-stimuli", action="store_true", help="skip the stimuli/ folder")
    p.add_argument("--no-audio", action="store_true", help="skip stimulus audio (.wav)")
    p.add_argument("--dry-run", action="store_true", help="list files and total size, download nothing")
    p.add_argument("--refresh-listing", action="store_true",
                   help=f"re-list OSF instead of using the cached lists in <out>/{LISTING_DIR}/")
    args = p.parse_args()
    if args.subjects:
        args.subjects = [s.zfill(2) for s in args.subjects]

    todo, total = [], 0
    for node in OSF_NODES:
        for path, size, url in node_listing(node, args.out, args.refresh_listing):
            if wanted(path, args):
                todo.append((path, size, url))
                total += size

    print(f"{len(todo)} files, {total / 1e9:.2f} GB selected", file=sys.stderr)
    if args.dry_run:
        for path, size, _ in todo:
            print(f"{size:>12}  {path}")
        return

    for i, (path, size, url) in enumerate(todo, 1):
        dest = args.out / path.lstrip("/")
        if dest.exists() and dest.stat().st_size == size:
            continue
        print(f"[{i}/{len(todo)}] {path} ({size / 1e6:.1f} MB)", file=sys.stderr)
        download(url, dest, size)
    print(f"Done. BIDS root: {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
