"""Daily top-up of the SCTV Mencari Bintang form into the live app.

    CLOUDFLARE_API_TOKEN=... python -m sinemart.sctv SHEET_ID WORK_DIR --yunet yunet.onnx --seg seg.tflite

(The sheet id is the form's responses sheet; it isn't committed, see AGENTS.md.)

Only sign-ups not in D1 yet are touched, so a daily run takes minutes and
re-running is safe. For each new person: download the close-up and full-body
photos, crop faces (the normal gate first; whoever has no usable face gets a
second, looser pass, stage '<TAG>-relaxed'), embed with the ranker's model,
and load as a test batch (names for the casting page go to R2
casting/names/<TAG>.json on every run): applicants (test = 1, source = TAG), full_z with the
live centre and scale (R2 models/m6/full_norm.json), crops to R2. Whoever
still has no usable face goes on the casting page's "Foto tidak terbaca" list
(R2 casting/unreadable/<TAG>.json).

Ids are 910000 + response index (form sheet row = id - 910000 + 2): the form
only appends, so they stay put. Names, phones and emails never leave the
sheet. 2026-11-24: first load (2,063 of 2,141) was done by hand the same way.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import io
import json
import os
import re
import subprocess
import time
import unicodedata
from pathlib import Path

import numpy as np

TAG = "sctv-mencari-bintang-2026"
ID_BASE = 910_000
ACCOUNT = "67f961331110b81774851ee4f54349b9"  # same as worker/wrangler.toml
DB = "aaf71364-974f-4ce8-a59a-c4122b30d26c"
BUCKET = "sinemart-talent"
KEY = "m6"  # the ranker's model (clipl)
GENDER = {"perempuan": "f", "laki - laki": "m", "laki-laki": "m"}
# Looser gate for a second pass (2026-11-24: rescued 168 of 246; a few odd
# shots got through, so these are tagged '<TAG>-relaxed').
RELAXED = {"MIN_SCORE": 0.6, "MIN_IOD_PX": 18.0, "MIN_SHARPNESS": 6.0, "MAX_YAW": 0.45, "SECOND_FACE_RATIO": 0.95, "TAKE_BIGGEST": True, "TRY_ROTATIONS": True}
FILE_ID = re.compile(r"id=([\w-]{20,})")
API = f"https://api.cloudflare.com/client/v4/accounts/{ACCOUNT}"


def _token() -> str:
    return os.environ["CLOUDFLARE_API_TOKEN"]


def curl(args: list[str]) -> str:
    return subprocess.run(["curl", "-sS", *args], capture_output=True, text=True).stdout


def d1(sql: str) -> list[dict]:
    """One D1 query over the REST API, with backoff (it throttles bulk writes)."""
    for t in range(8):
        r = curl(["-H", f"Authorization: Bearer {_token()}", "-H", "Content-Type: application/json",
                  f"{API}/d1/database/{DB}/query", "-d", json.dumps({"sql": sql})])
        try:
            j = json.loads(r)
        except json.JSONDecodeError:
            j = {"success": False}
        if j.get("success"):
            return j["result"][0]["results"]
        time.sleep(5 * (t + 1))
    raise SystemExit(f"D1 failed: {r[:300]}")


def r2_put(key: str, path: Path | None = None, data: bytes | None = None, ctype: str = "image/jpeg") -> bool:
    body = ["--data-binary", f"@{path}"] if path else ["--data-binary", "@-"]
    for t in range(6):
        p = subprocess.run(["curl", "-sS", "-o", "/dev/null", "-w", "%{http_code}", "-X", "PUT",
                            "-H", f"Authorization: Bearer {_token()}", "-H", f"Content-Type: {ctype}", *body,
                            f"{API}/r2/buckets/{BUCKET}/objects/{key}"], input=data, capture_output=True)
        if p.stdout.decode() == "200":
            return True
        time.sleep(3 * (t + 1))
    return False


def r2_get(key: str) -> bytes:
    """The object's bytes, b"" if it doesn't exist. Waits out throttling (429 / code 971)
    and server errors; any other error reply raises instead of being read as the file."""
    for t in range(8):
        p = subprocess.run(["curl", "-sS", "-w", "\n%{http_code}", "-H", f"Authorization: Bearer {_token()}",
                            f"{API}/r2/buckets/{BUCKET}/objects/{key}"], capture_output=True)
        body, _, code = p.stdout.rpartition(b"\n")
        if code == b"200":
            return body
        if code == b"404":
            return b""
        if code == b"429" or code.startswith(b"5") or b'"code":971' in body or p.returncode:
            time.sleep(10 * (t + 1))
            continue
        break
    raise RuntimeError(f"R2 read of {key} failed: HTTP {code.decode() or '?'} {body[:300]!r}")


def read_form(sheet_id: str) -> tuple[list[str], list[list[str]]]:
    text = curl(["-L", f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv"])
    rows = list(csv.reader(io.StringIO(text)))
    return rows[0], rows[1:]


def columns(header: list[str]) -> dict[str, list[int]]:
    """Gender, close-up and full-body columns by their question text (the form
    renamed the close-up question once, so there are two close-up columns)."""
    low = [h.lower() for h in header]
    return {
        "gender": [i for i, h in enumerate(low) if h.startswith("jenis kelamin")],
        "close": [i for i, h in enumerate(low) if "close up" in h],
        "body": [i for i, h in enumerate(low) if h.startswith("foto full body")],
    }


def first_id(row: list[str], cols: list[int]) -> str | None:
    for i in cols:
        m = FILE_ID.search(row[i] if i < len(row) else "")
        if m:
            return m[1]
    return None


def download(fid: str, out: Path) -> bool:
    for url in (f"https://drive.google.com/uc?export=download&id={fid}",
                f"https://drive.google.com/thumbnail?id={fid}&sz=w4000"):
        s = curl(["-L", "--max-time", "120", "-o", str(out), "-w", "%{http_code} %{content_type}", url])
        if s.startswith("200 image"):
            return True
    out.unlink(missing_ok=True)
    return False


def load_photos(people: dict[int, list[tuple[str, Path]]], work: Path) -> int:
    """Whole photos for the casting viewer (2026-12-08, Muajir: "when clicked we
    should be able to see their foto lain nya"): close-up first, then full body,
    resized like sinemart.crop, to R2 photos/ and the photos table. Returns rows written."""
    import cv2

    from .crop import VIEW_MAX

    (work / "view").mkdir(parents=True, exist_ok=True)
    rows, files = [], []
    for aid, photos in sorted(people.items()):
        n = 0
        for kind, path in photos:
            img = cv2.imread(str(path))
            if img is None:
                continue
            s = VIEW_MAX / max(img.shape[:2])
            if s < 1:
                img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            out = work / "view" / f"{aid}-{kind}.jpg"
            cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            files.append(out)
            rows.append(f"({aid},{n},'{kind}','photos/{out.name}',0)")
            n += 1
    with cf.ThreadPoolExecutor(8) as ex:
        up = list(ex.map(lambda f: r2_put(f"photos/{f.name}", f), files))
    print(f"uploaded {sum(up)}/{len(files)} whole photos")
    # Only rows whose photo made it to R2, so the viewer never shows a broken image.
    rows = [r for r, ok in zip(rows, up) if ok]
    for k in range(0, len(rows), 100):
        d1("INSERT OR REPLACE INTO photos (applicant_id,n,kind,image_key,face_ok) VALUES " + ",".join(rows[k:k + 100]))
    return len(rows)


def crop(manifest: Path, root: Path, out: Path, yunet: str, seg: str | None, loose: bool) -> dict[int, list[str]]:
    """Run sinemart.crop; returns each person's rejection reasons (empty = usable)."""
    from . import crop as c

    saved = {k: getattr(c, k) for k in RELAXED}
    if loose:
        for k, v in RELAXED.items():
            setattr(c, k, v)
    try:
        c.main([str(manifest), str(root), str(out), "--yunet", yunet] + (["--seg", seg] if seg else []))
    finally:
        for k, v in saved.items():
            setattr(c, k, v)
    people: dict[int, list[str]] = {}
    for r in csv.DictReader(open(out / "quality.csv")):
        reasons = people.setdefault(int(r["applicant_id"]), [])
        reasons.append("" if r["ok"] == "1" else (r["reasons"].split() or ["no_face"])[0])
    return people


HANDLE = re.compile(r"[A-Za-z0-9._]{2,30}")
SKIP = {"p", "reel", "reels", "stories", "explore", "accounts", "share", "video", "t"}


def social(link: str, user: str, site: str) -> str:
    """One Instagram or TikTok account from the form: the handle (no @) when the
    link or the username field gives one, else a short-link URL (vt.tiktok.com),
    else "". Answers like "-", "tidak ada" or "private" give ""."""
    link = link.strip()
    m = re.match(r"(?:https?://)?(?:www\.|m\.)?" + site + r"\.com/@?([^/?#\s]+)", link, re.I)
    if m and m.group(1).lower() not in SKIP and HANDLE.fullmatch(m.group(1)):
        return m.group(1)
    for u in (user, link):  # some put the bare handle in the link field
        u = u.strip().lstrip("@").strip()
        if HANDLE.fullmatch(u) and re.search(r"[a-z]", u, re.I) and u.lower() not in {"tidak", "private", "ada", "iya", "ya", "iy", "belum", "dikunci", "baik", "udah", "tes", "none"}:
            return u
    if re.match(r"https?://(?:vt|vm)\." + site + r"\.com/\w+", link, re.I):
        return link.split()[0]
    return ""


def video(cell: str) -> str:
    """The intro video's Drive link from the form, or "" (one link; anything else is dropped)."""
    m = FILE_ID.search(cell)
    return f"https://drive.google.com/file/d/{m[1]}/view" if m else ""


def file_kind(link: str) -> str:
    """What the upload in the "video perkenalan" field really is: video, image, pdf or doc ("" if
    unknown). 2026-12-09 Muajir: "not all video is video, some is image, some is pdf" (only 34 of
    538 were videos). Read from the file's public Drive page, so no login is needed."""
    m = FILE_ID.search(link)
    if not m:
        return ""
    try:
        page = curl(["-sL", "-A", "Mozilla/5.0", f"https://drive.google.com/file/d/{m[1]}/view"])
    except Exception:  # noqa: BLE001
        return ""
    types = re.findall(r'"((?:video|image|application|audio|text)/[a-zA-Z0-9.+-]+)"', page)
    if not types:
        return ""
    t = max(set(types), key=types.count)
    return "video" if t.startswith("video/") else "image" if t.startswith("image/") else "pdf" if t.endswith("/pdf") else "doc"


def age(cell: str) -> str:
    """The form's free-text "Umur" ("20", "17 tahun", "20thn", "16-17") as a whole number, or ""."""
    m = re.search(r"\d+", cell)
    n = int(m[0]) if m else 0
    if 1950 <= n <= 2020:  # a birth year
        n = 2026 - n
    return str(n) if 10 <= n <= 70 else ""


def day(cell: str) -> str:
    """The form's Timestamp ("11/5/2026 20:11:26", month first) as YYYY-MM-DD, or ""."""
    m = re.match(r"\s*(\d{1,2})/(\d{1,2})/(\d{4})", cell)
    return f"{m[3]}-{int(m[1]):02d}-{int(m[2]):02d}" if m else ""


# 2026-12-09 Muajir: province filter on the casting page. The form's "Provinsi Asal" is free text
# ("jawabarat", "Jakarta Selatan", "Bekasi", "sumatra utara (medan)"), so map it to one of the 38
# provinces; fall back to "Kota Asal" when the province alone says nothing.
PROV = [
    ("Papua Barat Daya", r"papua ?barat ?daya|sorong"), ("Papua Selatan", r"papua ?selatan|merauke"),
    ("Papua Tengah", r"papua ?tengah|nabire|timika|mimika"), ("Papua Pegunungan", r"papua ?pegunungan|wamena|jayawijaya"),
    ("Papua Barat", r"papua ?barat|manokwari"), ("Papua", r"papua|jayapura"),
    ("Maluku Utara", r"maluku ?utara|malut|ternate|tidore"), ("Maluku", r"maluku|ambon"),
    ("Nusa Tenggara Barat", r"nusa ?tenggara ?barat|\bntb\b|mataram|lombok|sumbawa|bima"),
    ("Nusa Tenggara Timur", r"nusa ?tenggara ?timur|\bntt\b|\bnnt\b|ruteng|kupang|flores|sumba|maumere|ende"),
    ("Kalimantan Utara", r"kalimantan ?utara|kaltara|tarakan"), ("Kalimantan Timur", r"kalimantan ?timur|kaltim|samarinda|balikpapan|bontang"),
    ("Kalimantan Selatan", r"kalimantan ?selatan|kalsel|banjarmasin|banjarbaru"), ("Kalimantan Tengah", r"kalimantan ?tengah|kalteng|palangka"),
    ("Kalimantan Barat", r"kalimantan ?barat|kalbar|pontianak|singkawang"),
    ("Sulawesi Utara", r"sulawesi ?utara|sulut|minahasa|manado|bitung|tomohon"), ("Sulawesi Tenggara", r"sulawesi ?tenggara|sultra|kendari"),
    ("Sulawesi Selatan", r"sulawesi ?selatan|sulsel|makass?ar|gowa|pare ?pare|bone"), ("Sulawesi Tengah", r"sulawesi ?tengah|sulteng|palu"),
    ("Sulawesi Barat", r"sulawesi ?barat|sulbar|mamuju"), ("Gorontalo", r"gorontalo"),
    ("Kepulauan Bangka Belitung", r"bangka|belitung|babel|pangkal ?pinang"), ("Kepulauan Riau", r"kepulauan ?riau|kepri|batam|tanjung ?pinang|bintan"),
    ("Riau", r"riau|raiu|pe[ka]an ?baru|pakanbaru|dumai"), ("Sumatera Utara", r"sumatera ?utara|sumut|medan|sibolga|deli ?serdang|binjai|siantar"),
    ("Sumatera Barat", r"sumatera ?barat|sumbar|padang|bukit ?tinggi"), ("Sumatera Selatan", r"sumatera ?selatan|sumsel|palembang|prabumulih"),
    ("Aceh", r"aceh|nad\b|sabang|lhokseumawe"), ("Jambi", r"jambi"), ("Bengkulu", r"bengkulu"), ("Lampung", r"lampung"),
    ("DI Yogyakarta", r"yogya|jogja|\bdiy\b|\bd\.?i\.? ?y|sleman|bantul"), ("Bali", r"bali|denpasar"),
    ("Banten", r"banten|baten|tang+e?rang|serang|cilegon|pandeglang|lebak"),
    ("DKI Jakarta", r"jakarta|jakarata|\bdki\b|jkt"),
    ("Jawa Barat", r"jawa ?b?a?rat|jawab barat|jabar|bandung|bekasi|bogor|depok|cimahi|cirebon|garut|tasik|karawang|sukabumi|cianjur|kuningan|purwakarta|subang|indramayu|majalengka|sumedang|ciamis|banjar\b"),
    ("Jawa Tengah", r"jawa ?tengah|jateng|semarang|solo|surakarta|magelang|pekalongan|tegal|purwokerto|banyumas|kudus|klaten|cilacap|salatiga|brebes|blora|demak|jepara|pati|rembang|kebumen|purbalingga|wonosobo|boyolali|sragen|karanganyar|wonogiri|sukoharjo|batang|kendal|grobogan"),
    ("Jawa Timur", r"jawa ?timur|jatim|surabaya|malang|sidoarjo|kediri|madiun|jember|gresik|banyuwangi|mojokerto|pasuruan|probolinggo|blitar"),
]
RX = [(name, re.compile(rx)) for name, rx in PROV]
def province(prov: str, city: str = "") -> str:
    for text in (prov, city):
        t = unicodedata.normalize("NFKC", text).lower().replace("sumatra", "sumatera")
        t = " ".join(re.sub(r"[-_/.,()]", " ", t).split())
        for name, rx in RX:
            if rx.search(t):
                return name
    return ""


def city(cell: str) -> str:
    """Kota Asal, tidied ("KOTA BEKASI " -> "Kota Bekasi"), 40 chars max."""
    t = " ".join(unicodedata.normalize("NFKC", cell).split())[:40]
    return t.title() if t and not re.search(r"@|\d{3,}", t) else ""


def write_names(header: list[str], rows: list[list[str]]) -> bool:
    """Names for the casting page (R2 casting/names/<TAG>.json: id -> [full
    name, nickname, instagram, tiktok, intro video link, age, sign-up day,
    what that upload really is: video/image/pdf/doc, province, city, domisili province], whitespace collapsed, 80 chars max).
    Names and public social handles only: phones and emails never leave the
    sheet. 2026-11-25: Muajir asked for names; 2026-12-08 for IG/TikTok and the
    intro video (the form's own upload link, opens in Drive)."""
    low = [h.lower() for h in header]
    find = lambda pre: next(i for i, h in enumerate(low) if h.startswith(pre))  # noqa: E731
    full, nick = find("nama lengkap"), find("nama panggilan")
    ig_user, ig_link = find("nama pengguna (username) instagram"), find("tautan profil instagram")
    tt_user, tt_link = find("nama pengguna (username) tiktok"), find("tautan profil tiktok")
    vid = next((i for i, h in enumerate(low) if "video perkenalan" in h), None)
    umur = next((i for i, h in enumerate(low) if h.strip() == "umur"), None)  # 2026-12-09 Muajir: age range filter
    cell = lambda r, i: r[i] if i < len(r) else ""  # noqa: E731
    clean = lambda r, i: " ".join(cell(r, i).split())[:80]  # noqa: E731
    names = {
        str(ID_BASE + n): [clean(r, full), clean(r, nick),
                           social(cell(r, ig_link), cell(r, ig_user), "instagram"),
                           social(cell(r, tt_link), cell(r, tt_user), "tiktok"),
                           video(cell(r, vid) if vid is not None else ""),
                           age(cell(r, umur)) if umur is not None else "",
                           day(cell(r, 0))]  # 2026-12-09 Muajir: see applicants per day
        for n, r in enumerate(rows)
    }
    # 8th field: what the "video" upload really is. Reuse last run's answer; look up only new links.
    try:
        old = json.loads(r2_get(f"casting/names/{TAG}.json"))
    except Exception:  # noqa: BLE001
        old = {}
    todo = [k for k, v in names.items() if v[4] and not (old.get(k, [])[4:5] == [v[4]] and len(old.get(k, [])) > 7)]
    with cf.ThreadPoolExecutor(8) as ex:
        found = dict(zip(todo, ex.map(lambda k: file_kind(names[k][4]), todo)))
    for k, v in names.items():
        v.append(found[k] if k in found else (old[k][7] if v[4] else ""))
    # 9th and 10th fields (2026-12-09 Muajir: "kuota per region"): province (one of the 38) and city.
    prov, kota = find("provinsi asal"), find("kota asal")
    for n, r in enumerate(rows):
        names[str(ID_BASE + n)] += [province(cell(r, prov), cell(r, kota)), city(cell(r, kota))]
    # 11th field (2026-12-09 Muajir: count by asal OR domisili, with a switch): province read from
    # "Domisili" (free text, often a street address; only ~29% name a place we can read).
    dom = next((i for i, h in enumerate(low) if h.startswith("domisili")), None)
    for n, r in enumerate(rows):
        names[str(ID_BASE + n)].append(province(cell(r, dom)) if dom is not None else "")
    return r2_put(f"casting/names/{TAG}.json", data=json.dumps(names, ensure_ascii=False).encode(), ctype="application/json")


# Form answers for the casting viewer's detail card (2026-12-09, Muajir: "all
# detail mereka di detail card munculin juga"). Header prefix -> label. Never
# phones, emails or the consent box; "Domisili" only when it reads like a place
# (short, no digits), so street addresses stay in the sheet.
DETAILS = [
    ("timestamp", "Daftar"), ("umur", "Umur"), ("tinggi badan", "Tinggi / berat"),
    ("provinsi asal", "Provinsi"), ("kota asal", "Kota"), ("domisili", "Domisili"),
    ("deskripsikan pengalaman", "Pengalaman"), ("tautan profil media sosial lainnya", "Media sosial lain"),
]


def write_details(header: list[str], rows: list[list[str]]) -> bool:
    """R2 casting/details/<TAG>.json: id -> [[label, answer], ...]. 2026-12-09 Muajir ("make sure all
    these data show"): every field is listed, blank answers as "—". A Domisili that is a street address
    goes to the password-only contacts file instead (write_contacts)."""
    low = [h.lower().strip() for h in header]
    cols = [(i, label) for pre, label in DETAILS for i, h in enumerate(low[:1] if pre == "timestamp" else low) if h.startswith(pre)][:len(DETAILS)]
    out = {}
    for n, r in enumerate(rows):
        d = []
        for i, label in cols:
            v = " ".join((r[i] if i < len(r) else "").split())
            if not v or v in {"-", "."}:
                v = "—"
            elif label == "Domisili" and is_address(v):
                continue
            d.append([label, v[:1500] if label == "Pengalaman" else v[:200]])
        out[str(ID_BASE + n)] = d
    return r2_put(f"casting/details/{TAG}.json", data=json.dumps(out, ensure_ascii=False).encode(), ctype="application/json")


def is_address(v: str) -> bool:
    return len(v) > 40 or bool(re.search(r"\d", v))


def wa_number(cell: str) -> str:
    """A form phone ("0812-3456 7890", "+62 812...", "812...") as 62xxxxxxxxx for wa.me, or ""."""
    d = re.sub(r"\D", "", cell.split("/")[0])
    if d.startswith("0"):
        d = "62" + d[1:]
    elif d.startswith("8"):
        d = "62" + d
    return d if 10 <= len(d) <= 15 and d.startswith("62") else ""


def write_contacts(header: list[str], rows: list[list[str]]) -> bool:
    """R2 casting/contacts/<TAG>.json: id -> [phone as typed, wa number, email, domisili street address].
    2026-12-09 Muajir: "kontak email phone number render ... wa.me url etc as well", so the team can
    reach people from the casting page. Kept in its own file that only the password-protected casting
    page can read (the worker wants the CONTACTS_KEY header), never in names/details."""
    low = [h.lower() for h in header]
    phone = next((i for i, h in enumerate(low) if h.startswith("nomor handphone")), None)
    mails = [i for i, h in enumerate(low) if "email" in h]
    dom = next((i for i, h in enumerate(low) if h.startswith("domisili")), None)
    cell = lambda r, i: " ".join((r[i] if i is not None and i < len(r) else "").split())[:80]  # noqa: E731
    out = {}
    for n, r in enumerate(rows):
        ph = cell(r, phone)
        mail = next((cell(r, i) for i in mails if "@" in cell(r, i)), "")
        addr = " ".join((r[dom] if dom is not None and dom < len(r) else "").split())[:200]
        addr = addr if addr and is_address(addr) else ""
        if ph or mail or addr:
            out[str(ID_BASE + n)] = [ph, wa_number(ph), mail, addr]
    return r2_put(f"casting/contacts/{TAG}.json", data=json.dumps(out, ensure_ascii=False).encode(), ctype="application/json")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sheet_id")
    ap.add_argument("work")
    ap.add_argument("--yunet", required=True)
    ap.add_argument("--seg")
    ap.add_argument("--dry-run", action="store_true", help="crop and score, write nothing to the app")
    ap.add_argument("--retry-unreadable", action="store_true", help="try the unreadable list again (after a gate change)")
    ap.add_argument("--photos-only", action="store_true", help="backfill whole photos for people already in the app")
    a = ap.parse_args(argv)
    work = Path(a.work)
    (work / "photos").mkdir(parents=True, exist_ok=True)

    header, rows = read_form(a.sheet_id)
    col = columns(header)
    if a.photos_only:
        done = {r["applicant_id"] for r in d1(f"SELECT DISTINCT applicant_id FROM photos WHERE applicant_id >= {ID_BASE} AND applicant_id < {ID_BASE + 100_000}")}
        # 2026-12-10: unreadable people too, so the casting list can show their photo.
        unread_ids = [u["id"] for u in json.loads(r2_get(f"casting/unreadable/{TAG}.json") or b"[]")]
        todo = [i - ID_BASE for i in [r["id"] for r in d1(f"SELECT id FROM applicants WHERE source = '{TAG}'")] + unread_ids if i not in done]
        jobs = [(ID_BASE + i, kind, fid) for i in todo if i < len(rows) for kind in ("close", "body") if (fid := first_id(rows[i], col[kind]))]
        print(f"{len(todo)} people without whole photos, {len(jobs)} photos to fetch")
        with cf.ThreadPoolExecutor(12) as ex:
            got = list(ex.map(lambda j: (j, download(j[2], work / "photos" / f"{j[0]}-{j[1]}")), jobs))
        people: dict[int, list[tuple[str, Path]]] = {}
        for (aid, kind, _), ok in got:
            if ok:
                people.setdefault(aid, []).append((kind, work / "photos" / f"{aid}-{kind}"))
        print(f"done: {load_photos(people, work)} whole photos added")
        return
    have = {r["id"] for r in d1(f"SELECT id FROM applicants WHERE id >= {ID_BASE} AND id < {ID_BASE + 100_000}")}
    old_unread = json.loads(r2_get(f"casting/unreadable/{TAG}.json") or b"[]")
    if a.retry_unreadable:  # keep only those with nothing to retry (no photo, no gender)
        old_unread = [u for u in old_unread if u["reason"] in ("no_photo", "no_gender")]
    tried = {u["id"] for u in old_unread}
    new = [i for i in range(len(rows)) if ID_BASE + i not in have and ID_BASE + i not in tried]
    print(f"{len(rows)} sign-ups, {len(have)} in the app, {len(tried)} unreadable before, {len(new)} new")
    if not a.dry_run:
        print("names updated" if write_names(header, rows) else "names upload FAILED")
        print("details updated" if write_details(header, rows) else "details upload FAILED")
        print("contacts updated" if write_contacts(header, rows) else "contacts upload FAILED")
    if not new:
        return

    gender = {ID_BASE + i: GENDER.get(rows[i][col["gender"][0]].strip().lower(), "") for i in new}
    jobs = [(ID_BASE + i, kind, fid) for i in new for kind in ("close", "body") if (fid := first_id(rows[i], col[kind]))]
    with cf.ThreadPoolExecutor(12) as ex:
        got = list(ex.map(lambda j: (j, download(j[2], work / "photos" / f"{j[0]}-{j[1]}")), jobs))
    with open(work / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["applicant_id", "kind", "path", "size", "stage"])
        for (aid, kind, _), ok in got:
            if ok and gender[aid]:
                p = work / "photos" / f"{aid}-{kind}"
                w.writerow([aid, kind, p.relative_to(work).as_posix(), p.stat().st_size, TAG])

    strict = crop(work / "manifest.csv", work, work / "crops", a.yunet, a.seg, loose=False)
    ok = {aid for aid, rs in strict.items() if "" in rs}
    stage = {aid: TAG for aid in ok}
    retry = [r for r in csv.DictReader(open(work / "manifest.csv")) if int(r["applicant_id"]) not in ok]
    reasons = {aid: rs for aid, rs in strict.items()}
    if retry:
        with open(work / "manifest2.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(retry[0].keys()))
            w.writeheader()
            w.writerows(retry)
        loose = crop(work / "manifest2.csv", work, work / "crops2", a.yunet, a.seg, loose=True)
        for aid, rs in loose.items():
            reasons[aid] = rs
            if "" in rs:
                stage[aid] = f"{TAG}-relaxed"
        for p in (work / "crops2").glob("*.jpg"):  # one folder for embedding
            p.replace(work / "crops" / p.name)

    unread = []
    for aid in sorted(ID_BASE + i for i in new):
        if aid in stage:
            continue
        rs = [r for r in reasons.get(aid, []) if r]
        why = "no_gender" if not gender[aid] else ("no_photo" if aid not in reasons else (rs[-1] if rs else "no_face"))
        unread.append({"id": aid, "row": aid - ID_BASE + 2, "gender": gender[aid] or None, "reason": why})

    # Embed and score with the live ranker (no per-face correction: no battles).
    from .embed import embed_dir
    from .full import sql_rows, vectors

    loaded = 0
    if stage:
        ids, emb, _ = embed_dir(work / "crops", "clipl")
        keep = np.isin(ids, list(stage))
        ids, emb = ids[keep], emb[keep].astype(np.float64)
        norm = json.loads(r2_get(f"models/{KEY}/full_norm.json"))
        x = vectors(emb, norm)
        p = json.loads(d1("SELECT params_ranker FROM model WHERE id = 1")[0]["params_ranker"])
        raw = x @ np.asarray(p["w"])
        print(f"scored {len(ids)}: {sum(stage[int(i)] == TAG for i in ids)} normal, {sum(stage[int(i)] != TAG for i in ids)} relaxed")
        if a.dry_run:
            print(f"dry run: {len(unread)} unreadable; nothing written")
            return
        crops = [c for c in (work / "crops").glob("9*.jpg") if int(c.stem.split("-")[0]) in stage]
        with cf.ThreadPoolExecutor(6) as ex:
            up = sum(ex.map(lambda c: r2_put(f"crops/{c.name}", c), crops))
        print(f"uploaded {up}/{len(crops)} crops")
        vals = []
        for i, s in zip(ids, raw):
            i = int(i)
            key = f"crops/{i}-close.jpg" if (work / "crops" / f"{i}-close.jpg").exists() else f"crops/{i}-body.jpg"
            vals.append(f"({i},'{key}','{stage[i]}','{gender[i]}','form','{TAG}',1,'line',{s:.5f},datetime('now'))")
        for k in range(0, len(vals), 100):
            d1("INSERT OR REPLACE INTO applicants (id,image_key,stage,gender,gender_src,source,test,model,score,updated_at) VALUES "
               + ",".join(vals[k:k + 100]))
        lines = sql_rows(KEY, ids, x)
        for k in range(0, len(lines), 15):
            d1("\n".join(lines[k:k + 15]))
        loaded = len(ids)
    elif a.dry_run:
        print(f"dry run: {len(unread)} unreadable; nothing written")
        return
    # Whole photos for the casting viewer; unreadable people too (2026-12-10): the list shows them.
    people: dict[int, list[tuple[str, Path]]] = {}
    for (aid, kind, _), ok in got:
        if ok:
            people.setdefault(aid, []).append((kind, work / "photos" / f"{aid}-{kind}"))
    load_photos(people, work)
    if unread or a.retry_unreadable:
        r2_put(f"casting/unreadable/{TAG}.json", data=json.dumps(old_unread + unread).encode(), ctype="application/json")
    print(f"done: {loaded} added to the app, {len(unread)} unreadable")


if __name__ == "__main__":
    main()
