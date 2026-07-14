"""
Knowlarity SuperReceptionist /sr/calllog fetch (your time-seek pagination),
plus a helper to select a pilot sample (has recording + real talk time).

Credentials from env:
    export KNOWLARITY_AUTH_KEY="username:sr_api_key"
    export KNOWLARITY_API_KEY="application_access_key"
"""
import os
import logging

import requests
import pandas as pd
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import config

log = logging.getLogger("knowlarity")

URL = "https://kpi.knowlarity.com/Basic/v1/account/sr/calllog"
PAGE_LIMIT = 200            # API returns an EMPTY page at limit >= 500
REQUEST_TIMEOUT = 30
MAX_PAGES_GUARD = 10_000


def _headers() -> dict:
    return {
        "Authorization": os.environ["KNOWLARITY_AUTH_KEY"],
        "x-api-key": os.environ["KNOWLARITY_API_KEY"],
        "Content-Type": "application/json",
    }


def _make_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(total=4, backoff_factor=1.5,
                  status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=frozenset(["POST"]),
                  respect_retry_after_header=True)
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def fetch_all_calllogs(start_time: str, end_time: str, limit: int = PAGE_LIMIT,
                       session: requests.Session | None = None) -> pd.DataFrame:
    """All records in [start_time, end_time) via time-seek pagination (cursor is inert)."""
    session = session or _make_session()
    all_objects, seen = [], set()
    upper, pages = end_time, 0
    while True:
        payload = {"start_time__gt": start_time, "start_time__lt": upper, "limit": limit}
        resp = session.post(URL, headers=_headers(), json=payload, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        objs = resp.json().get("objects") or []
        new = [o for o in objs if o.get("call_uuid") not in seen]
        for o in new:
            seen.add(o.get("call_uuid"))
        all_objects.extend(new)
        pages += 1
        log.info("[%s..%s] page %d (upto %s): %d rows (%d new), total %d",
                 start_time, end_time, pages, upper, len(objs), len(new), len(all_objects))
        if not new:
            break
        oldest = min(o["start_time"] for o in objs)[:19]
        if oldest >= upper:
            log.warning("time boundary stalled at %s; stopping.", upper)
            break
        upper = oldest
        if len(objs) < limit or pages >= MAX_PAGES_GUARD:
            break
    return pd.DataFrame(all_objects)


def select_sample(df: pd.DataFrame, n: int = 50, min_talk_time: int | None = None,
                  seed: int = 7) -> pd.DataFrame:
    """
    Pilot sample: answered calls with a recording and real talk time.
    Random (seeded) for representativeness across the day.
    """
    min_talk_time = config.MIN_TALK_TIME if min_talk_time is None else min_talk_time
    if df.empty:
        return df
    rec = df["call_recording"].fillna("").astype(str)
    talk = pd.to_numeric(df.get("talk_time", 0), errors="coerce").fillna(0)
    keep = df[rec.str.startswith("http") & (talk >= min_talk_time)].copy()
    log.info("%d/%d calls have a recording and talk_time >= %ds", len(keep), len(df), min_talk_time)
    if len(keep) <= n:
        return keep.reset_index(drop=True)
    return keep.sample(n=n, random_state=seed).reset_index(drop=True)
