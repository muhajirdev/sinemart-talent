"""Instagram check: does the person on the form look like the person on their Instagram?

    CLOUDFLARE_API_TOKEN=... APIFY_TOKEN=... python -m sinemart.igcheck WORK_DIR --since 2026-12-06

2026-12-10 (Siska, casting: the form photo often looks very different from the
applicant's real posts, e.g. #911486 whose form photo and profile picture are a
polished photo of someone else). For every applicant with an Instagram handle
on the form who signed up on or after --since and isn't checked yet:

1. their profile's latest posts (Apify's Instagram profile scraper, ~$2.55 per
   1,000 profiles measured 2026-12-11),
2. up to 9 post photos (never the profile picture: #911486 reused the fake
   photo there), resized and saved to R2 casting/ig/img/<id>-<k>.jpg because
   Instagram's own links expire,
3. each photo's best face likeness to the form's close-up (ArcFace cosine,
   insightface buffalo_l; >= 0.40 same person, < 0.40 worth a look).

Results go to R2 casting/ig/<TAG>.json as {id: [status, best, [per-photo or null]]}
with status ok / noface / private / missing / empty. Only for applicants who gave
us their handle; the casting page shows it behind its password.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import time
import urllib.request
from pathlib import Path

import numpy as np

from .sctv import TAG, r2_get as _r2_get, r2_put

ACTOR = "apify~instagram-profile-scraper"
POSTS = 9
SIZE = 640


def r2_get(key: str) -> bytes:
    """r2_get, waiting out the API's throttle (code 971) instead of reading the error as the file."""
    for t in range(8):
        b = _r2_get(key)
        if not (b.startswith(b'{"success":false') and b'"code":971' in b):
            return b
        time.sleep(10 * (t + 1))
    return b


def _apify(path: str, body: dict | None = None):
    url = f"https://api.apify.com/v2/{path}{'&' if '?' in path else '?'}token={os.environ['APIFY_TOKEN']}"
    req = urllib.request.Request(url, json.dumps(body).encode() if body is not None else None,
                                 {"content-type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=120))


def scrape(handles: list[str]) -> dict[str, dict]:
    """Profiles by lower-case username (one actor run per 100 handles)."""
    out: dict[str, dict] = {}
    for k in range(0, len(handles), 100):
        part = handles[k:k + 100]
        run = _apify(f"acts/{ACTOR}/runs", {"usernames": part, "resultsLimit": POSTS})["data"]
        while run["status"] in ("READY", "RUNNING"):
            time.sleep(10)
            run = _apify(f"actor-runs/{run['id']}")["data"]
        print(f"apify {k + len(part)}/{len(handles)}: {run['status']} ${run.get('usageTotalUsd') or 0:.3f}", flush=True)
        for it in _apify(f"datasets/{run['defaultDatasetId']}/items?clean=1"):
            u = (it.get("username") or it.get("inputUrl") or "").lower().rstrip("/").rsplit("/", 1)[-1]
            if u:
                out[u] = it
    return out


def _get(url: str) -> bytes | None:
    for _ in range(3):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"user-agent": "Mozilla/5.0"}), timeout=60).read()
        except Exception:
            time.sleep(2)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=Path)
    ap.add_argument("--since", required=True, help="sign-up day YYYY-MM-DD (names file field 7)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", default="", help="comma list: check only these people, whatever their sign-up day")
    a = ap.parse_args()
    import cv2
    from insightface.app import FaceAnalysis

    a.work.mkdir(parents=True, exist_ok=True)
    names = json.loads(r2_get(f"casting/names/{TAG}.json"))
    if "success" in names:  # an R2 API error, not the file
        raise SystemExit(f"names file: {names}")
    done = json.loads(r2_get(f"casting/ig/{TAG}.json") or b"{}")
    if not isinstance(done, dict) or "success" in done:  # R2 answers a JSON error when the file isn't there yet
        done = {}
    todo = {int(i): v[2].strip().lstrip("@").lower() for i, v in names.items()
            if len(v) > 6 and (str(i) in a.ids.split(",") if a.ids else (v[6] or "") >= a.since) and v[2] and not v[2].startswith("http") and i not in done}
    ids = sorted(todo)[: a.limit or None]
    print(f"{len(ids)} applicants to check since {a.since}", flush=True)
    if not ids:
        return
    # Profiles are cached in WORK so a crash after the paid step never pays twice.
    cache = a.work / "profiles.json"
    prof = json.loads(cache.read_text()) if cache.exists() else {}
    need = sorted({todo[i] for i in ids} - prof.keys())
    if need:
        prof.update(scrape(need))
        cache.write_text(json.dumps(prof))

    fa = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"], allowed_modules=["detection", "recognition"])
    fa.prepare(ctx_id=-1, det_size=(640, 640))

    def faces(im, rotate=False):  # only form photos come in sideways; posts are upright (and rotating triples the time)
        f = fa.get(im)
        for r in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE) if rotate else ():
            if f:
                break
            f = fa.get(cv2.rotate(im, r))
        return [x for x in f if x.det_score > 0.6]

    def decode(b: bytes | None):
        return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR) if b else None

    def form_face(i: int):
        for key in (f"photos/{i}-close.jpg", f"crops/{i}-close.jpg", f"photos/{i}-body.jpg", f"crops/{i}-body.jpg"):
            im = decode(r2_get(key))
            if im is not None and (f := faces(im, rotate=True)):
                return max(f, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1])).normed_embedding
        return None

    def fetch(i: int):
        it = prof.get(todo[i])
        if not it or it.get("error"):
            return i, "missing", []
        if it.get("private"):
            return i, "private", []
        urls = [p.get("displayUrl") for p in (it.get("latestPosts") or [])[:POSTS] if p.get("displayUrl")]
        with cf.ThreadPoolExecutor(4) as ex:
            ims = [decode(b) for b in ex.map(_get, urls)]
        return i, "ok", [im for im in ims if im is not None]

    out: dict[str, list] = {}
    # Photos upload as they're made, and people are fetched a few at a time (2026-12-11: holding
    # every photo in memory for ~670 people got the run killed).
    up = cf.ThreadPoolExecutor(8)
    uploads = []
    def batches():  # Executor.map submits everything at once, so feed it 12 people at a time
        with cf.ThreadPoolExecutor(3) as ex:
            for k in range(0, len(ids), 12):
                yield from ex.map(fetch, ids[k:k + 12])

    for n, (i, status, ims) in enumerate(batches(), 1):
        if status != "ok":
            out[str(i)] = [status, None, []]
            continue
        if not ims:
            out[str(i)] = ["empty", None, []]
            continue
        e = form_face(i)
        per = []
        for k, im in enumerate(ims):
            s = [float(np.dot(e, f.normed_embedding)) for f in faces(im)] if e is not None else []
            per.append(round(max(s), 3) if s else None)
            h, w = im.shape[:2]
            sc = SIZE / max(h, w)
            small = cv2.resize(im, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA) if sc < 1 else im
            uploads.append(up.submit(r2_put, f"casting/ig/img/{i}-{k}.jpg", data=cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()))
        got = [p for p in per if p is not None]
        out[str(i)] = ["ok" if got else "noface", max(got) if got else None, per]
        if n % 50 == 0:
            print(f"faces {n}/{len(ids)}", flush=True)

    up.shutdown()
    ok = sum(u.result() for u in uploads)
    print(f"uploaded {ok}/{len(uploads)} photos", flush=True)
    # Re-read before writing so a parallel run isn't lost, then merge.
    cur = json.loads(r2_get(f"casting/ig/{TAG}.json") or b"{}")
    if not isinstance(cur, dict) or "success" in cur:
        cur = {}
    cur.update(out)
    r2_put(f"casting/ig/{TAG}.json", data=json.dumps(cur, separators=(",", ":")).encode(), ctype="application/json")
    st: dict[str, int] = {}
    for v in out.values():
        st[v[0]] = st.get(v[0], 0) + 1
    low = sum(1 for v in out.values() if v[0] == "ok" and v[1] < 0.40)
    print(f"done: {len(out)} checked {st}, {low} below 0.40", flush=True)


if __name__ == "__main__":
    main()
