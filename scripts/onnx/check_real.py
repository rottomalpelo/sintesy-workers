"""Prova del modello della ricerca per immagine su immagini vere dell'archivio (4 dic 2026).

export.py controlla la parità con PyTorch su immagini sintetiche. Qui si guarda quello che conta per il sito:
  1. parità con le impronte già nel database (calcolate da embed.py): stesso modello, stessa miniatura;
  2. se una foto caricata da un utente ritrova la sua scheda anche quando è ritagliata, ricompressa, rimpicciolita
     o presa da uno screenshot con un bordo;
  3. dove mettere la soglia di "Found it": la somiglianza con la propria scheda contro quella con la scheda
     diversa più vicina, su un campione di distrattori dell'archivio.
Non scrive nulla nel database. Risultato in dist/check-real.json e nel riassunto del workflow.

Uso: SUPABASE_URL=… SUPABASE_SECRET_KEY=… python -u scripts/onnx/check_real.py [modello.onnx]
"""
import io
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import onnxruntime as ort
import requests
from PIL import Image, ImageOps

URL = os.environ["SUPABASE_URL"].rstrip("/")
KEY = os.environ["SUPABASE_SECRET_KEY"]
HEAD = {"apikey": KEY, "Authorization": f"Bearer {KEY}"}
UA = {"User-Agent": "Sintesy/1.0 (+https://sintesy.co; hello@sintesy.co) image-search-check"}
MODEL = sys.argv[1] if len(sys.argv) > 1 else "dist/clip-image.onnx"
N_SAMPLE = int(os.environ.get("CHECK_SAMPLE", "400"))
N_DISTRACT = int(os.environ.get("CHECK_DISTRACTORS", "30000"))
THUMB = 336  # come embed.py
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
# fonti senza limiti stretti di richieste (AIC rifiuta chi chiede in fretta; Commons risponde 429)
SOURCES = ["getty", "nga", "smk", "rijks", "mia", "metc", "europeana", "nypl", "loc", "cleveland", "waltc", "lacmac", "slqc", "fortc", "docu"]
rnd = random.Random(4)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def vec(s):
    return np.array(json.loads(s), dtype=np.float32) if isinstance(s, str) else np.array(s, dtype=np.float32)


def rest(params: dict, timeout=120):
    for attempt in range(3):
        r = requests.get(f"{URL}/rest/v1/images", params=params, headers=HEAD, timeout=timeout)
        if r.ok:
            return r.json()
        log("rest", r.status_code, r.text[:120])
        time.sleep(3 * (attempt + 1))
    return []


# ---- campione e distrattori ----------------------------------------------------------------------------
def sample_rows() -> list[dict]:
    rows = []
    per = max(1, N_SAMPLE // len(SOURCES) + 4)
    for src in SOURCES:
        got = rest({"select": "id,source,image_url,embedding", "source": f"eq.{src}", "embedding": "not.is.null",
                    "status": "neq.hidden", "origin": "eq.archive", "order": "id", "limit": str(per * 6),
                    "id": f"gt.{src}{rnd.choice('0123456789abcdef')}"}, timeout=60)
        rnd.shuffle(got)
        rows += got[:per]
        log(f"sample {src}: {len(got[:per])}")
    rnd.shuffle(rows)
    return rows[: N_SAMPLE]


def distractors(exclude: set) -> tuple[list[str], np.ndarray]:
    ids, vs = [], []
    starts = [f"{s}{rnd.randint(0, 9)}" for s in SOURCES] + [f"{s}-{rnd.randint(1, 9)}" for s in ("commons", "si", "europeana")]
    per = max(1000, N_DISTRACT // len(starts))
    for st in starts:
        after = st
        n = 0
        while n < per:
            got = rest({"select": "id,embedding", "embedding": "not.is.null", "origin": "eq.archive", "order": "id",
                        "id": f"gt.{after}", "limit": "1000"})
            if not got:
                break
            for g in got:
                if g["id"] not in exclude:
                    ids.append(g["id"])
                    vs.append(vec(g["embedding"]))
            n += len(got)
            after = got[-1]["id"]
        log(f"distractors from {st}: {n}")
        if len(ids) >= N_DISTRACT:
            break
    m = np.stack(vs).astype(np.float32)
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    return ids, m


# ---- miniature (stesse regole di embed.py) ---------------------------------------------------------------
def small(src: str) -> str:
    m = re.match(r"^(https://media\.getty\.edu/iiif/image/[0-9a-f-]+)/full/[^/]+/0/default\.jpg$", src)
    if m:
        return f"{m.group(1)}/full/{THUMB},/0/default.jpg"
    m = re.match(r"^(https://api\.nga\.gov/iiif/[0-9a-f-]+)/full/[^/]+/0/default\.jpg$", src)
    if m:
        return f"{m.group(1)}/full/!{THUMB},{THUMB}/0/default.jpg"
    m = re.match(r"^https://1\.api\.artsmia\.org/(?:800/)?(\d+)\.jpg$", src)
    if m:
        return f"https://1.api.artsmia.org/{m.group(1)}.jpg"
    m = re.match(r"^https://(?:thumb|upload)\.wikimedia\.org/wikipedia/commons/thumb/(.+)/\d+px-([^?]+)", src)
    if m:
        return f"https://upload.wikimedia.org/wikipedia/commons/thumb/{m.group(1)}/{THUMB}px-{m.group(2)}"
    return src


def fetch(row):
    for url in dict.fromkeys([small(row["image_url"]), row["image_url"]]):
        try:
            r = requests.get(url, headers=UA, timeout=40)
            if r.status_code == 429:
                time.sleep(5)
                r = requests.get(url, headers=UA, timeout=40)
            r.raise_for_status()
            im = Image.open(io.BytesIO(r.content))
            im.seek(0)
            return row, im.convert("RGB")
        except Exception:  # noqa: BLE001
            continue
    return row, None


# ---- preprocess come quello della funzione del sito (lato corto 224, ritaglio centrale, normalizzazione) -----
def tensor(im: Image.Image, method=Image.BICUBIC) -> np.ndarray:
    w, h = im.size
    s = 224 / min(w, h)
    im = im.resize((max(224, round(w * s)), max(224, round(h * s))), method)
    w, h = im.size
    l, t = (w - 224) // 2, (h - 224) // 2
    a = np.asarray(im.crop((l, t, l + 224, t + 224)), dtype=np.float32) / 255.0
    return ((a - MEAN) / STD).transpose(2, 0, 1)


def variants(im: Image.Image) -> dict:
    thumb = im.copy()
    thumb.thumbnail((THUMB, THUMB))  # la stessa miniatura da cui è nata l'impronta dell'archivio
    w, h = im.size
    out = {"same": tensor(thumb), "browser_bilinear": tensor(thumb, Image.BILINEAR)}
    c = im.crop((int(w * 0.1), int(h * 0.1), int(w * 0.9), int(h * 0.9)))
    out["crop_80"] = tensor(c)
    b = io.BytesIO()
    thumb.save(b, "JPEG", quality=45)
    out["jpeg_q45"] = tensor(Image.open(b).convert("RGB"))
    tiny = im.copy()
    tiny.thumbnail((160, 160))
    out["small_160"] = tensor(tiny)
    shot = ImageOps.expand(thumb, border=max(8, thumb.size[0] // 10), fill=(255, 255, 255))
    out["screenshot_border"] = tensor(shot)
    out["mirrored"] = tensor(ImageOps.mirror(thumb))
    return out


def pct(a, q):
    return round(float(np.percentile(np.array(a), q)), 4) if len(a) else None


def main():
    sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
    rows = sample_rows()
    log(f"sample {len(rows)}")
    with ThreadPoolExecutor(8) as ex:
        fetched = [(r, im) for r, im in ex.map(fetch, rows) if im is not None]
    log(f"downloaded {len(fetched)}")
    own = np.stack([vec(r["embedding"]) for r, _ in fetched]).astype(np.float32)
    own /= np.linalg.norm(own, axis=1, keepdims=True)
    d_ids, dist = distractors({r["id"] for r, _ in fetched})
    log(f"distractors {len(d_ids)}")
    bank = np.concatenate([own, dist])  # indice i in [0, len(fetched)) = scheda giusta

    res = {}
    names = None
    for i, (r, im) in enumerate(fetched):
        vs = variants(im)
        names = list(vs)
        x = np.stack(list(vs.values())).astype(np.float32)
        q = sess.run(None, {"pixels": x})[0]
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        sims = q @ bank.T
        for k, name in enumerate(names):
            s = sims[k]
            mine = float(s[i])
            s2 = s.copy()
            s2[i] = -1
            other = float(s2.max())
            rank = int((s > mine).sum()) + 1
            e = res.setdefault(name, {"own": [], "best_other": [], "rank": []})
            e["own"].append(mine)
            e["best_other"].append(other)
            e["rank"].append(rank)
        if i % 50 == 0:
            log(f"{i}/{len(fetched)}")

    report = {"model": MODEL, "images": len(fetched), "distractors": len(d_ids), "variants": {}}
    for name, e in res.items():
        rk = np.array(e["rank"])
        report["variants"][name] = {
            "own_cos_p5": pct(e["own"], 5), "own_cos_median": pct(e["own"], 50),
            "best_other_p50": pct(e["best_other"], 50), "best_other_p99": pct(e["best_other"], 99),
            "top1": round(float((rk == 1).mean()), 3), "top10": round(float((rk <= 10).mean()), 3),
        }
    # soglia di "Found it": sopra il 99° percentile della scheda diversa più vicina (variante "same"), e quante
    # foto vere la superano per ogni variante
    edge = pct(res["same"]["best_other"], 99)
    report["found_it_threshold"] = edge
    for name, e in res.items():
        report["variants"][name]["above_threshold"] = round(float((np.array(e["own"]) > edge).mean()), 3)
    os.makedirs("dist", exist_ok=True)
    json.dump(report, open("dist/check-real.json", "w"), indent=2)
    print(json.dumps(report, indent=2))
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            f.write(f"### Image search check: {len(fetched)} archive images, {len(d_ids)} distractors\n\n")
            f.write(f"Found-it threshold (p99 of nearest other image): **{edge}**\n\n")
            f.write("| variant | own cos p5 | own cos median | nearest other p50 | p99 | top-1 | top-10 | above threshold |\n|---|---|---|---|---|---|---|---|\n")
            for name, v in report["variants"].items():
                f.write(f"| {name} | {v['own_cos_p5']} | {v['own_cos_median']} | {v['best_other_p50']} | {v['best_other_p99']} | {v['top1']} | {v['top10']} | {v['above_threshold']} |\n")


if __name__ == "__main__":
    main()
