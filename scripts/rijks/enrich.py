"""Autori e descrizioni del Rijksmuseum per le schede di Sintesy (1 dic 2026, approvato da Diego).

Per ogni immagine del Rijksmuseum legge la scheda pubblica Linked Art (https://id.rijksmuseum.nl/<numero>, CC0, senza
chiave) e completa i nostri dati:
  - autore: SOLO dove da noi manca o è "anonymous"; si usa la dicitura del museo ("attributed to …", "circle of …",
    "… (possibly)"), senza le note "(mentioned on object)" e "(signed by artist)";
  - descrizione: SOLO dove da noi manca, e solo se il museo ne ha una in inglese (almeno 80 caratteri).
I titoli non si toccano: dove il museo ha un titolo inglese lo abbiamo già (prova su 40 schede).

Lento di proposito, per non pesare sul museo e sul nostro database: poche richieste alla volta.
Variabili: LIMIT (0 = tutte), DRY=1 per solo contare e mostrare esempi senza scrivere.
"""
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

URL = os.environ["SUPABASE_URL"].rstrip("/")
KEY = os.environ["SUPABASE_SECRET_KEY"]
HEAD = {"apikey": KEY, "Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}
LIMIT = int(os.environ.get("LIMIT") or 0)
DRY = os.environ.get("DRY") == "1"
EN = "300388277"
UA = {"Accept": "application/ld+json", "User-Agent": "Sintesy/1.0 (+https://sintesy.co; hello@sintesy.co)"}
s = requests.Session()


def tail(x):
    return str(x).rstrip("/").split("/")[-1]


def langs(o):
    return [tail(l.get("id", "")) for l in o.get("language") or []]


def classes(o):
    return [tail(c.get("id", "")) for c in o.get("classified_as") or []]


def texts(o, acc=None):
    acc = [] if acc is None else acc
    if isinstance(o, dict):
        if o.get("type") == "LinguisticObject" and isinstance(o.get("content"), str):
            acc.append(o)
        for v in o.values():
            texts(v, acc)
    elif isinstance(o, list):
        for v in o:
            texts(v, acc)
    return acc


def english(t):
    s_ = f" {t.lower()} "
    en = len(re.findall(r" (the|of|and|is|with|in|a|his|her) ", s_))
    nl = len(re.findall(r" (de|het|een|van|en|met|zijn|op) ", s_))
    return en >= 3 and en > nl


NOTE = re.compile(r"\s*\((mentioned on object|signed by artist|vermeld op object|gesigneerd)\)", re.I)


def extract(j):
    prod = texts(j.get("produced_by") or {})
    names = [t["content"] for t in prod if "300435417" in classes(t) and EN in langs(t)]
    if not names:  # "printmaker: Heinrich Aldegrever, Germany" -> "Heinrich Aldegrever"
        names = [re.sub(r",\s*[^,]*$", "", re.sub(r"^[^:]*:\s*", "", t["content"]))
                 for t in prod if "300435416" in classes(t) and EN in langs(t)]
    seen, artist = set(), []
    for n in names:
        n = NOTE.sub("", n).strip(" ,")
        if n and not re.search(r"anonym|unknown", n, re.I) and n.lower() not in seen:
            seen.add(n.lower())
            artist.append(n)
    cands = [t["content"] for t in texts(j.get("subject_of") or []) if "300048722" in classes(t)]
    cands += [t["content"] for t in j.get("referred_to_by") or [] if "300435452" in classes(t) and EN in langs(t)]
    desc = next((c for c in (re.sub(r"<[^>]+>", "", c).strip() for c in cands) if len(c) >= 80 and english(c)), None)
    return ", ".join(artist) or None, desc


def rows():
    out, last = [], ""
    while True:
        r = s.get(f"{URL}/rest/v1/images", headers=HEAD, timeout=120, params={
            "select": "id,artist,description", "source": "eq.rijks", "status": "in.(pending,approved)",
            "or": "(artist.is.null,artist.eq.anonymous,artist.eq.Anonymous,description.is.null)",
            "id": f"gt.{last}", "order": "id", "limit": "1000"})
        if r.status_code >= 300:
            sys.exit(f"lettura {r.status_code}: {r.text[:300]}")
        page = r.json()
        if not page:
            return out
        out += page
        last = page[-1]["id"]
        if LIMIT and len(out) >= LIMIT:
            return out[:LIMIT]


def fetch(row):
    num = row["id"].split("-", 1)[1]
    for attempt in range(4):
        try:
            r = s.get(f"https://id.rijksmuseum.nl/{num}", headers=UA, timeout=60)
            if r.status_code == 404:
                return row, None
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(5 * (attempt + 1))
                continue
            r.raise_for_status()
            return row, extract(r.json())
        except Exception as e:  # rete o JSON: si riprova, poi si salta
            err = e
            time.sleep(3 * (attempt + 1))
    print(f"saltata {row['id']}: {err}")
    return row, None


def main():
    todo = rows()
    print(f"da controllare: {len(todo)} schede del Rijksmuseum (DRY={DRY})")
    stats = {"lette": 0, "autore": 0, "descrizione": 0, "scritte": 0, "errori": 0}
    examples = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, (row, got) in enumerate(pool.map(fetch, todo), 1):
            if got is None:
                stats["errori"] += 1
                continue
            stats["lette"] += 1
            artist, desc = got
            patch = {}
            if artist and (row["artist"] is None or row["artist"].strip().lower() == "anonymous"):
                patch["artist"] = artist[:300]
                stats["autore"] += 1
            if desc and not row["description"]:
                patch["description"] = desc[:4000]
                stats["descrizione"] += 1
            if patch and len(examples) < 25:
                examples.append({"id": row["id"], **{k: v[:120] for k, v in patch.items()}})
            if patch and not DRY:
                r = s.patch(f"{URL}/rest/v1/images", headers={**HEAD, "Prefer": "return=minimal"},
                            params={"id": f"eq.{row['id']}"}, data=json.dumps(patch), timeout=60)
                if r.status_code >= 300:
                    print(f"scrittura {row['id']} {r.status_code}: {r.text[:200]}")
                else:
                    stats["scritte"] += 1
                time.sleep(0.1)  # il database scrive anche l'indice delle impronte: piano
            if i % 500 == 0:
                print(i, stats, flush=True)
    print("fine", stats)
    print(json.dumps(examples, ensure_ascii=False, indent=1))
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            f.write(f"## Rijksmuseum\n\n`{json.dumps(stats)}`\n\n```json\n{json.dumps(examples, ensure_ascii=False, indent=1)}\n```\n")


if __name__ == "__main__":
    main()
