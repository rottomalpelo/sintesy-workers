"""Vocabolario visivo per la ricerca di Sintesy (13 novembre 2026).

Gira su GitHub Actions (.github/workflows/vocab.yml). Calcola con lo stesso modello OpenCLIP delle immagini
(ViT-B-16, datacomp) l'impronta di parole e frasi e la scrive in public.search_terms. Tre provenienze:
  - list:     scripts/vocab/terms.txt, scelte a mano (materiali, luce, composizione, stili, atmosfere…);
  - archive:  le parole frequenti delle schede (funzione search_vocab_candidates);
  - searched: le parole cercate sul sito che non avevano un'impronta (tabella search_misses).
Solo le parole nuove: quelle già calcolate con lo stesso modello si saltano. Nessuna immagine si scarica.
"""

import os
import re
import sys
from pathlib import Path

import requests
import torch

HERE = Path(__file__).parent
URL = os.environ["SUPABASE_URL"].rstrip("/")
KEY = os.environ["SUPABASE_SECRET_KEY"]
if not KEY.startswith("sb_secret_") and not KEY.startswith("eyJ"):
    sys.exit("SUPABASE_SECRET_KEY must be the secret key, not the publishable one")
HEAD = {"apikey": KEY, "Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}
# più modi di dire la stessa cosa: l'impronta media è più stabile di una frase sola
TEMPLATES = ["{}", "a photo of {}.", "an image of {}.", "a close-up of {}.", "an artwork showing {}."]
ACCENTS = str.maketrans("àáâäãåèéêëìíîïòóôöõùúûüçñ", "aaaaaaeeeeiiiiooooouuuucn")


def norm(t: str) -> str:
    # come private.norm_q nel database, così le parole si ritrovano
    t = t.lower().translate(ACCENTS)
    t = re.sub(r"[^a-z0-9#' &-]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def get(path: str, params: dict | None = None):
    r = requests.get(f"{URL}/rest/v1/{path}", headers=HEAD, params=params, timeout=120)
    if r.status_code >= 300:
        sys.exit(f"GET {path} {r.status_code}: {r.text[:300]}")
    return r.json()


def rpc(name: str, body: dict):
    r = requests.post(f"{URL}/rest/v1/rpc/{name}", headers=HEAD, json=body, timeout=180)
    if r.status_code >= 300:
        sys.exit(f"rpc {name} {r.status_code}: {r.text[:300]}")
    return r.json()


def main():
    import open_clip
    name, pre = "ViT-B-16", "datacomp_xl_s13b_b90k"
    model_name = f"openclip:{name}/{pre}"

    wanted: dict[str, str] = {}   # parola -> provenienza
    meaning: dict[str, str] = {}  # parola -> testo da codificare (diverso solo per i sinonimi)
    for line in (HERE / "terms.txt").read_text().splitlines():
        t = norm(line)
        if t and not line.lstrip().startswith("#") and 2 <= len(t) <= 80:
            wanted.setdefault(t, "list")
    # sinonimi in altre lingue: la parola straniera riceve l'impronta del termine inglese
    for line in (HERE / "synonyms.tsv").read_text().splitlines():
        if line.lstrip().startswith("#") or "\t" not in line:
            continue
        word, en = (x.strip() for x in line.split("\t", 1))
        t = norm(word)
        if 2 <= len(t) <= 80 and en and t not in meaning and t not in wanted:
            wanted[t] = "list"
            meaning[t] = en
    for row in rpc("search_vocab_candidates", {"min_count": 25, "max_terms": 8000}):
        t = norm(row["term"])
        if 3 <= len(t) <= 24:
            wanted.setdefault(t, "archive")
    misses = get("search_misses", {"select": "term", "order": "hits.desc", "limit": "5000"})
    for row in misses:
        t = norm(row["term"])
        if 2 <= len(t) <= 80:
            wanted.setdefault(t, "searched")

    have, after = set(), ""
    while True:
        page = get("search_terms", {"select": "term", "model": f"eq.{model_name}", "order": "term", "limit": "1000",
                                    **({"term": f"gt.{after}"} if after else {})})
        have.update(r["term"] for r in page)
        if len(page) < 1000:
            break
        after = page[-1]["term"]
    todo = [t for t in wanted if t not in have]
    print(f"{len(wanted)} terms wanted, {len(have)} already encoded, {len(todo)} to encode", flush=True)

    if todo:
        model, _, _ = open_clip.create_model_and_transforms(name, pretrained=pre)
        model.eval()
        tok = open_clip.get_tokenizer(name)
        for i in range(0, len(todo), 64):
            chunk = todo[i:i + 64]
            texts = [tpl.format(meaning.get(t, t)) for t in chunk for tpl in TEMPLATES]
            with torch.no_grad():
                f = model.encode_text(tok(texts)).float()
            f /= f.norm(dim=-1, keepdim=True)
            f = f.view(len(chunk), len(TEMPLATES), -1).mean(1)
            f /= f.norm(dim=-1, keepdim=True)
            rows = [{"term": t, "embedding": "[" + ",".join(f"{v:.5f}" for v in e.tolist()) + "]",
                     "model": model_name, "origin": wanted[t]} for t, e in zip(chunk, f)]
            r = requests.post(f"{URL}/rest/v1/search_terms?on_conflict=term", json=rows,
                              headers={**HEAD, "Prefer": "resolution=merge-duplicates,return=minimal"}, timeout=120)
            if r.status_code >= 300:
                sys.exit(f"write terms {r.status_code}: {r.text[:300]}")
            if (i // 64) % 20 == 0:
                print(f"… {i + len(chunk)} / {len(todo)}", flush=True)

    # le parole cercate ora hanno un'impronta: escono dalla lista d'attesa
    done = [norm(r["term"]) for r in misses]
    for i in range(0, len(done), 200):
        part = ",".join('"' + t.replace('"', '') + '"' for t in done[i:i + 200])
        requests.delete(f"{URL}/rest/v1/search_misses?term=in.({part})", headers=HEAD, timeout=60)
    print(f"done: {len(todo)} encoded, {len(done)} searched terms cleared", flush=True)


if __name__ == "__main__":
    main()
