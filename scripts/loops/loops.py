"""Animazioni in loop per le immagini salvate dal web (claude/video-loop.md, 17 novembre 2026).

Per ogni salvataggio `kind = 'video'` con un file diretto (oggi quasi sempre cdn.cosmos.so/<id>.mp4) e senza animazione:
  1. scarica il file (al massimo 8 MB, il limite dello spazio clips);
  2. controlla con ffprobe che sia davvero un video, ≤ 15 s, con il lato lungo ≥ 480 px (sotto si vedrebbe sgranato);
  3. lo riscrive SENZA ricomprimerlo (-c copy): toglie solo l'audio e sposta l'indice all'inizio per la riproduzione
     immediata. La qualità resta quella del file d'origine;
  4. ricava tre fotogrammi (25/50/75 %) in un'immagine sola per il filtro dei contenuti, e una copertina dal fotogramma
     a metà (non dal primo: molte animazioni partono nere) quando è più grande di quella salvata;
  5. carica i file in clips/<utente>/ e chiama attach_loop: la riga torna "queued" finché il filtro non ha visto i
     tre fotogrammi.
Quando un file non va (troppo lungo, troppo piccolo, non diretto…) lo annota in loop_note e non riprova.

Uso: SUPABASE_URL=… SUPABASE_SECRET_KEY=… python -u scripts/loops/loops.py [--limit 40] [--dry-run]
Solo libreria standard di Python, più ffmpeg e ffprobe.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

URL = os.environ.get("SUPABASE_URL", "").rstrip("/")
KEY = os.environ.get("SUPABASE_SECRET_KEY", "")
PUBLIC = "https://ifpbuhjfbhomblyeezcu.supabase.co/storage/v1/object/public/clips/"
MAX_BYTES = 8 * 1024 * 1024
MAX_SECONDS = 15.0
MIN_SECONDS = 0.5  # sotto, il "video" è un fotogramma solo (17 novembre: un mp4 di Cosmos da 0,1 s)
MIN_LONG_SIDE = 480
THUMB_LONG_SIDE = 1200
UA = "Sintesy/1.0 (+https://sintesy.co; hello@sintesy.co) loop-fetcher"
BUDGET_S = float(os.environ.get("LOOPS_BUDGET_S", "600"))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def api(method: str, path: str, body=None, headers=None, raw: bytes | None = None, timeout=60):
    h = {"apikey": KEY, "Authorization": f"Bearer {KEY}"}
    if body is not None:
        h["Content-Type"] = "application/json"
        raw = json.dumps(body).encode()
    h.update(headers or {})
    req = urllib.request.Request(f"{URL}{path}", data=raw, method=method, headers=h)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read()
        return json.loads(data) if data and r.headers.get("content-type", "").startswith("application/json") else data


def todo(limit: int) -> list[dict]:
    q = urllib.parse.urlencode({
        "origin": "eq.community", "kind": "eq.video", "loop_path": "is.null", "loop_note": "is.null",
        "select": "id,image_large_url,added_by,original_w,original_h,status", "order": "imported_at", "limit": str(limit),
    })
    return api("GET", f"/rest/v1/images?{q}")


class Skip(Exception):
    """Il file non diventa un'animazione: il motivo va in loop_note e il job non riprova."""


class Later(Exception):
    """Errore passeggero (rete, 5xx): si riprova al prossimo giro."""


def download(src: str, dest: str) -> str:
    req = urllib.request.Request(src, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
            n = 0
            while chunk := r.read(256 * 1024):
                n += len(chunk)
                if n > MAX_BYTES:
                    raise Skip("too_big")
                f.write(chunk)
            return r.headers.get("content-type", "")
    except urllib.error.HTTPError as e:
        if 400 <= e.code < 500:
            raise Skip(f"unreachable_{e.code}")
        raise Later(f"http {e.code}")
    except (urllib.error.URLError, TimeoutError) as e:
        raise Later(str(e)[:80])


def probe(path: str) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path],
                         capture_output=True, text=True, timeout=60)
    if out.returncode != 0:
        raise Skip("not_video")
    info = json.loads(out.stdout or "{}")
    video = [s for s in info.get("streams", []) if s.get("codec_type") == "video"]
    if not video:
        raise Skip("not_video")
    v = video[0]
    fmt = info.get("format", {})
    names = fmt.get("format_name", "")
    container = "gif" if "gif" in names else "webm" if ("webm" in names or "matroska" in names) else "mp4" if ("mp4" in names or "mov" in names) else None
    if not container:
        raise Skip("unsupported_format")
    try:
        # la durata della traccia video, non del file: l'animazione è senza audio, e l'audio può durare di più
        seconds = float(v.get("duration") or fmt.get("duration") or 0)
        start = max(0.0, float(v.get("start_time") or 0))  # traccia video che parte più tardi del file
    except ValueError:
        seconds, start = 0.0, 0.0
    if seconds <= 0:
        raise Skip("no_duration")
    if seconds > MAX_SECONDS:
        raise Skip("too_long")
    if seconds < MIN_SECONDS:  # un fotogramma o poco più: è un'immagine ferma, basta la copertina
        raise Skip("too_short")
    w, h = int(v.get("width") or 0), int(v.get("height") or 0)
    rot = 0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = abs(int(sd["rotation"]))
    if (v.get("tags") or {}).get("rotate"):
        rot = abs(int(v["tags"]["rotate"]))
    if rot in (90, 270):
        w, h = h, w
    if max(w, h) < MIN_LONG_SIDE:
        raise Skip("too_small")
    if container == "webm" and v.get("codec_name") not in ("vp8", "vp9", "av1"):
        raise Skip("unsupported_codec")
    if container == "mp4" and v.get("codec_name") not in ("h264", "hevc", "av1", "vp9"):
        raise Skip("unsupported_codec")
    return {"container": container, "seconds": round(seconds, 2), "start": start, "w": w, "h": h}


def ffmpeg(*args: str):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip()[:200])


def grab(src: str, t: float, vf: str, out: str, *extra: str):
    """Un fotogramma al secondo t. La ricerca veloce (-ss prima di -i) a volte non restituisce nulla, senza errore:
    succede con i video la cui traccia parte più tardi del file (17 novembre, un video di Cosmos). Allora si decodifica
    fino a t (-ss dopo -i), e come ultima possibilità si prende il primo fotogramma."""
    for args in (["-ss", f"{t:.3f}", "-i", src], ["-i", src, "-ss", f"{t:.3f}"], ["-i", src]):
        try:
            ffmpeg(*args, "-frames:v", "1", "-vf", vf, *extra, out)
        except RuntimeError:
            continue
        if os.path.exists(out) and os.path.getsize(out) > 0:
            return
    raise RuntimeError(f"no frame at {t:.2f}s")


def prepare(src: str, meta: dict, work: str) -> dict:
    """Animazione senza audio e senza ricompressione, foglio dei tre fotogrammi, copertina dal fotogramma a metà."""
    c = meta["container"]
    if c == "gif":
        loop = src  # una GIF non ha audio e non va toccata
    else:
        loop = os.path.join(work, f"loop.{c}")
        extra = ["-movflags", "+faststart"] if c == "mp4" else []
        try:
            ffmpeg("-i", src, "-map", "0:v:0", "-c", "copy", "-an", *extra, loop)
            if os.path.getsize(loop) == 0:
                raise RuntimeError("empty")
        except Exception as e:  # noqa: BLE001 — il file d'origine va comunque bene
            log("   remux failed, keeping original:", str(e)[:120])
            loop = src
    frames = []
    for i, frac in enumerate((0.25, 0.5, 0.75)):
        f = os.path.join(work, f"f{i}.png")
        grab(src, meta.get("start", 0) + meta["seconds"] * frac, "scale=-2:512", f)
        frames.append(f)
    sheet = os.path.join(work, "sheet.webp")
    ffmpeg("-i", frames[0], "-i", frames[1], "-i", frames[2], "-filter_complex", "hstack=inputs=3", "-quality", "82", sheet)
    long_side = max(meta["w"], meta["h"])
    scale = min(1.0, THUMB_LONG_SIDE / long_side)
    tw, th = round(meta["w"] * scale / 2) * 2, round(meta["h"] * scale / 2) * 2
    thumb = os.path.join(work, "thumb.webp")
    grab(src, meta.get("start", 0) + meta["seconds"] * 0.5, f"scale={tw}:{th}:flags=lanczos", thumb, "-quality", "86")
    return {"loop": loop, "sheet": sheet, "thumb": thumb, "thumb_w": tw, "thumb_h": th}


MIME = {"mp4": "video/mp4", "webm": "video/webm", "gif": "image/gif", "webp": "image/webp"}


def upload(folder: str, path: str, ext: str) -> str:
    name = f"{folder}/{uuid.uuid4()}.{ext}"
    with open(path, "rb") as f:
        api("POST", f"/storage/v1/object/clips/{name}", raw=f.read(),
            headers={"Content-Type": MIME[ext], "x-upsert": "false", "cache-control": "max-age=31536000"}, timeout=120)
    return name


def attach(payload: dict) -> str:
    return api("POST", "/rest/v1/rpc/attach_loop", body={"p": payload})


def run(limit: int, dry: bool) -> int:
    t0 = time.time()
    rows = todo(limit)
    log(f"{len(rows)} video saves without a loop")
    done = 0
    for r in rows:
        if time.time() - t0 > BUDGET_S:
            log("time budget reached, the rest next run")
            break
        src = r.get("image_large_url") or ""
        log(r["id"], src[:90])
        work = tempfile.mkdtemp(prefix="loop-")
        try:
            if not src.startswith(("http://", "https://")) or src.startswith(PUBLIC):
                raise Skip("not_direct")  # salvato solo come copertina (video a pezzi, blob:)
            raw = os.path.join(work, "source")
            download(src, raw)
            meta = probe(raw)
            files = prepare(raw, meta, work)
            log(f"   {meta['container']} {meta['w']}x{meta['h']} {meta['seconds']}s, {os.path.getsize(files['loop']) // 1024} KB")
            if dry:
                continue
            folder = r.get("added_by") or "web"
            loop_name = upload(folder, files["loop"], meta["container"])
            sheet_name = upload(folder, files["sheet"], "webp")
            better = files["thumb_w"] * files["thumb_h"] > (r.get("original_w") or 0) * (r.get("original_h") or 0)
            thumb_name = upload(folder, files["thumb"], "webp") if better else None
            res = attach({
                "id": r["id"], "loop_path": loop_name, "loop_bytes": os.path.getsize(files["loop"]),
                "loop_seconds": meta["seconds"], "loop_w": meta["w"], "loop_h": meta["h"], "review_sheet": sheet_name,
                "thumb_path": thumb_name, "thumb_w": files["thumb_w"] if better else None, "thumb_h": files["thumb_h"] if better else None,
            })
            log("  ", res)
            done += 1
        except Skip as s:
            log("   skip:", s)
            if not dry:
                attach({"id": r["id"], "loop_note": str(s)})
        except Later as e:
            log("   later:", e)
        except Exception as e:  # noqa: BLE001 — un file difettoso non ferma gli altri
            log("   error:", str(e)[:160])
            if not dry:
                attach({"id": r["id"], "loop_note": "failed"})
        finally:
            shutil.rmtree(work, ignore_errors=True)
    log(f"attached {done}")
    return done


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not URL or not KEY:
        sys.exit("SUPABASE_URL and SUPABASE_SECRET_KEY are required")
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            sys.exit(f"{tool} not found")
    run(a.limit, a.dry_run)
