"""Impronte CLIP, tag e punteggio estetico per tutto l'archivio Sintesy.

Gira su GitHub Actions (.github/workflows/embed.yml), un job per fonte, in parallelo.
Per ogni immagine senza impronta: scarica una miniatura piccola dall'archivio, calcola con OpenCLIP
l'embedding (512 dimensioni), i tag più vicini per gruppo (scripts/embed/tags.json) e il punteggio
estetico del filtro v3 (scripts/embed/aesthetic.json), poi scrive nel database a lotti con la
funzione set_embeddings (chiave segreta di Supabase, mai nel codice).

Riprendibile: legge solo le righe con embedding nullo, quindi si può fermare e far ripartire.
Un'immagine che non si scarica viene segnata con embed_model = 'failed:<motivo>' e saltata la volta dopo
(si può azzerare a mano per riprovare).
"""

import contextlib
import io
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
import torch
from PIL import Image

HERE = Path(__file__).parent
URL = os.environ["SUPABASE_URL"].rstrip("/")
KEY = os.environ["SUPABASE_SECRET_KEY"]
if not KEY.startswith("sb_secret_") and not KEY.startswith("eyJ"):
    sys.exit("SUPABASE_SECRET_KEY must be the secret key, not the publishable one")
HEAD = {"apikey": KEY, "Authorization": f"Bearer {KEY}"}
UA = {"User-Agent": "Sintesy/1.0 (+https://sintesy.co; hello@sintesy.co) image-embeddings"}

SOURCE = os.environ.get("SINTESY_SOURCE")  # es. "getty"; vuoto = tutte; "works" = opere degli autori
WORKS = SOURCE == "works"
LIMIT = int(os.environ.get("SINTESY_EMBED_LIMIT", "0") or 0)  # 0 = tutte
BUDGET_S = int(os.environ.get("SINTESY_EMBED_BUDGET_S", str(5 * 3600 + 30 * 60)))  # il job di Actions dura al massimo 6 ore
PAGE = 400
BATCH = 48
THUMB = 336  # lato massimo scaricato: CLIP lavora a 224, il resto è spreco di banda
TEMP = 50.0  # temperatura del punteggio estetico (filtro v3)
# AIC chiede esplicitamente un'immagine alla volta, con ~1 s di pausa, alla misura 843 (l'unica in cache):
# a 12 fili e a 336 px ha risposto 403 a tutte le 12.000 richieste del 10 novembre.
THREADS = {"commons": 3, "aic": 1}.get(SOURCE, 12)
PAUSE = {"aic": 1.0}.get(SOURCE, 0.0)
# Secondi minimi tra due richieste allo stesso server, qualunque sia la fonte (metc, commons, docu… stanno su Wikimedia).
# loc.gov dichiara 150 immagini al minuto e blocca per un'ora chi le supera: qui 120. Wikimedia: circa 85 al minuto
# per job, con 2 job in parallelo restiamo sotto 200.
HOST_GAP = {"tile.loc.gov": 0.5, "upload.wikimedia.org": 0.7, "thumb.wikimedia.org": 0.7}
if SOURCE == "aic":
    UA = {**UA, "AIC-User-Agent": UA["User-Agent"]}
# Interruttore: se una pagina intera fallisce con lo stesso errore (blocco, 403, 429), il job si ferma
# invece di segnare migliaia di immagini come fallite.
TRIP = 40
# Attesa massima accettata da un 429: oltre, l'immagine resta in coda per il giro successivo.
MAX_WAIT = 120

TAGS = json.loads((HERE / "tags.json").read_text())
AES = json.loads((HERE / "aesthetic.json").read_text())
GROUPS = {k: v for k, v in TAGS.items() if not k.startswith("_")}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---- lettura dal database -------------------------------------------------------------------------------
COLS = "id,source,image_url"


def next_page(after: str) -> list[dict]:
    if WORKS:
        # opere degli autori (anche in attesa di revisione: il parere sull'accordo con la tela serve prima di approvare)
        params = {"select": "id,storage_path", "embedding": "is.null", "embed_model": "is.null", "order": "id", "limit": str(PAGE)}
        if after:
            params["id"] = f"gt.{after}"
        r = requests.get(f"{URL}/rest/v1/works", params=params, headers=HEAD, timeout=60)
        r.raise_for_status()
        return [{"id": x["id"], "source": "works", "image_url": f"{URL}/storage/v1/object/works/{x['storage_path']}"} for x in r.json()]
    # embed_model nullo esclude le immagini già tentate e fallite
    params = {"select": COLS, "embedding": "is.null", "embed_model": "is.null", "order": "id", "limit": str(PAGE), "id": f"gt.{after}"}
    if SOURCE:
        params["source"] = f"eq.{SOURCE}"
    for attempt in range(5):
        try:
            r = requests.get(f"{URL}/rest/v1/images", params=params, headers=HEAD, timeout=60)
        except requests.RequestException as e:  # rete lenta o database occupato: si riprova
            log(f"read error {type(e).__name__}; retry {attempt + 1}")
            time.sleep(10 * (attempt + 1))
            continue
        if r.status_code < 300:
            return r.json()
        log(f"read {r.status_code}: {r.text[:160]}; retry {attempt + 1}")
        time.sleep(5 * (attempt + 1))
    raise RuntimeError("cannot read images")


def write(rows: list[dict]):
    for attempt in range(8):
        try:
            r = requests.post(f"{URL}/rest/v1/rpc/{'set_work_embeddings' if WORKS else 'set_embeddings'}", json={"rows": rows}, headers={**HEAD, "Content-Type": "application/json"}, timeout=120)
        except requests.RequestException as e:  # la scrittura può essere arrivata: rifarla è innocuo (stessi valori)
            log(f"write error {type(e).__name__}; retry {attempt + 1}")
            time.sleep(20 * (attempt + 1))
            continue
        if r.status_code < 300:
            return int(r.text or 0)
        log(f"write {r.status_code}: {r.text[:160]}; retry {attempt + 1}")
        time.sleep(20 * (attempt + 1))  # di solito è un blocco momentaneo della tabella: si aspetta di più
    raise RuntimeError("cannot write embeddings")


# ---- miniature piccole direttamente dagli archivi (stesse regole di lib/img.ts) -------------------------
import re
from urllib.parse import urlsplit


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
    m = re.match(r"^(https://www\.artic\.edu/iiif/2/[0-9a-f-]+)/full/[^/]+/0/default\.jpg$", src)
    if m:
        return f"{m.group(1)}/full/843,/0/default.jpg"  # misura in cache di AIC; le altre vengono rifiutate
    m = re.match(r"^https://(?:thumb|upload)\.wikimedia\.org/wikipedia/commons/thumb/(.+)/\d+px-([^?]+)", src)
    if m:
        return f"https://upload.wikimedia.org/wikipedia/commons/thumb/{m.group(1)}/330px-{m.group(2)}"  # 330 è una misura standard di Wikimedia; le altre vengono limitate
    return src


_slot: dict[str, float] = {}
_lock = threading.Lock()
# La regola per i robot di Wikimedia chiede una connessione alla volta (wikitech.wikimedia.org/wiki/Robot_policy).
_single = {h: threading.Lock() for h in ("upload.wikimedia.org", "thumb.wikimedia.org")}
_told: set[str] = set()


def get(url: str, headers: dict):
    """requests.get con il ritmo del server; al primo 429 di ogni server scrive nel log il motivo che dà."""
    host = urlsplit(url).netloc
    with _single.get(host) or contextlib.nullcontext():
        wait_turn(url)
        r = requests.get(url, headers=headers, timeout=60)
    if r.status_code == 429 and host not in _told:
        _told.add(host)
        log(f"429 from {host}, retry-after={r.headers.get('Retry-After')}: {r.text[-400:]!r}")
    return r


def wait_turn(url: str):
    """Distanzia le richieste allo stesso server, anche tra fili diversi."""
    host = urlsplit(url).netloc
    gap = HOST_GAP.get(host)
    if not gap:
        return
    with _lock:
        at = max(time.monotonic(), _slot.get(host, 0.0))
        _slot[host] = at + gap
    time.sleep(max(0.0, at - time.monotonic()))


def fetch(row: dict):
    """(riga, immagine, errore). Errore "429" = troppe richieste: non è un fallimento, si riprova un altro giorno."""
    if PAUSE:
        time.sleep(PAUSE)
    url = small(row["image_url"])
    # i file degli autori stanno nel bucket privato: si leggono con la chiave segreta
    headers = {**UA, **HEAD} if row.get("source") == "works" else UA
    original, waits = url == row["image_url"], 0
    while True:
        try:
            r = get(url, headers)
            if r.status_code == 429:
                after = r.headers.get("Retry-After", "")
                pause = int(after) if after.isdigit() else 10 * (waits + 1)
                if waits >= 2 or pause > MAX_WAIT:
                    return row, None, "429"
                waits += 1
                time.sleep(pause)
                continue
            r.raise_for_status()
            im = Image.open(io.BytesIO(r.content))
            im.seek(0)
            im = im.convert("RGB")
            im.thumbnail((THUMB, THUMB))
            return row, im, None
        except Exception as e:  # noqa: BLE001 - una miniatura mancante non ferma il lavoro
            if not original:
                url, original = row["image_url"], True  # la misura piccola non c'è: si prova l'originale
                continue
            return row, None, f"{type(e).__name__}: {str(e)[:80]}"


# ---- modello ---------------------------------------------------------------------------------------------
def load_model():
    import open_clip
    # Un solo modello: impronte di modelli diversi non sono confrontabili tra loro, quindi niente ripiego.
    name, pre = "ViT-B-16", "datacomp_xl_s13b_b90k"
    model, _, preprocess = open_clip.create_model_and_transforms(name, pretrained=pre)
    tok = open_clip.get_tokenizer(name)
    model.eval()
    log(f"model {name}/{pre}")
    return f"openclip:{name}/{pre}", model, preprocess, tok


def main():
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    t0 = time.time()
    model_name, model, preprocess, tok = load_model()
    with torch.no_grad():
        texts = {g: model.encode_text(tok(p)).float() for g, p in GROUPS.items()}
        for g in texts:
            texts[g] /= texts[g].norm(dim=-1, keepdim=True)
        fit, avoid = AES["fit"], AES["avoid"]
        aes_t = model.encode_text(tok(fit + avoid)).float()
        aes_t /= aes_t.norm(dim=-1, keepdim=True)

    done = failed = throttled = 0
    after = ""
    while True:
        if time.time() - t0 > BUDGET_S:
            log("time budget reached, stopping cleanly")
            break
        rows = next_page(after)
        if not rows:
            break
        after = rows[-1]["id"]
        rows = [r for r in rows if r.get("image_url")]
        with ThreadPoolExecutor(THREADS) as ex:
            got = list(ex.map(fetch, rows))
        ok = [(r, im) for r, im, e in got if im is not None]
        bad = [(r, e) for r, im, e in got if im is None and e != "429"]  # i 429 restano in coda
        slowed = sum(e == "429" for _, _, e in got)
        throttled += slowed
        if not ok and len(bad) >= TRIP:
            first = bad[0][1]
            if sum(e[:40] == first[:40] for _, e in bad) >= TRIP:
                log(f"whole page failed with '{first}': the source is blocking us, stopping without marking failures")
                sys.exit(2)
        out = []
        with torch.no_grad():
            for i in range(0, len(ok), BATCH):
                chunk = ok[i:i + BATCH]
                x = torch.stack([preprocess(im) for _, im in chunk])
                f = model.encode_image(x).float()
                f /= f.norm(dim=-1, keepdim=True)
                # tag: i 3 più vicini per gruppo
                tags_all = {}
                for g, t in texts.items():
                    s = (f @ t.T).numpy()
                    tags_all[g] = s
                a = (f @ aes_t.T).numpy() * TEMP
                p = np.exp(a - a.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
                aesthetic = 1.0 - p[:, len(fit):].sum(1)
                emb = f.numpy().astype(np.float16)
                for k, (r, _) in enumerate(chunk):
                    tags = {}
                    for g, s in tags_all.items():
                        top = np.argsort(-s[k])[:3]
                        tags[g] = [[GROUPS[g][j].removeprefix("a ").removeprefix("an "), round(float(s[k][j]), 3)] for j in top]
                    out.append({"id": r["id"], "embedding": "[" + ",".join(f"{v:.4f}" for v in emb[k].astype(np.float32)) + "]",
                                "model": model_name, "tags": tags, "aesthetic": round(float(aesthetic[k]), 4)})
        for r, e in bad:
            out.append({"id": r["id"], "embedding": None, "model": f"failed:{e}"[:120], "tags": None, "aesthetic": None})
        # lotti piccoli: con 6 job in parallelo una scrittura da 100–200 righe superava gli 8 s concessi da PostgREST
        for i in range(0, len(out), 50):
            write(out[i:i + 50])
        done += len(ok); failed += len(bad)
        el = time.time() - t0
        log(f"{SOURCE or 'all'}: {done} done, {failed} failed, {throttled} left for later (429), {done / max(el, 1):.1f} img/s, last id {after}")
        if slowed >= TRIP:  # il server ci sta frenando: ci si ferma, il resto si fa al prossimo giro
            print(f"::warning::{SOURCE or 'all'}: stopped by rate limit, {slowed} images of the last page left in the queue", flush=True)
            if not done:
                sys.exit(2)  # nemmeno un'immagine: deve risultare come errore
            break
        if LIMIT and done >= LIMIT:
            break
    log(f"finished: {done} embedded, {failed} failed, {round(time.time() - t0)} s")


if __name__ == "__main__":
    main()
