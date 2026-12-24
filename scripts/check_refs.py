"""Check the references in the family cards: does each DOI exist, and is it the work that is cited?

    python scripts/check_refs.py A B      (no argument: every class)

The DOI's registered first author, year and title are compared with the citation text. Results are cached in
docs/references_checked.json, so only new or changed references are looked up. One request at a time.
"""
import json, re, sys, time, unicodedata, urllib.error, urllib.parse, urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "docs" / "references_checked"          # one file per class, so parallel runs do not collide


def norm(s):
    s = unicodedata.normalize("NFKD", re.sub("<[^>]+>", "", s or "").replace("ł", "l").replace("ø", "o").replace("ß", "ss"))
    return re.sub(r"[^a-z0-9]+", " ", s.encode("ascii", "ignore").decode().lower()).strip()


def fetch(doi):
    """Registered metadata through doi.org content negotiation (Crossref, DataCite and others)."""
    req = urllib.request.Request("https://doi.org/" + urllib.parse.quote(doi), headers={"Accept": "application/vnd.citationstyles.csl+json", "User-Agent": "reference-check/1.0"})
    for _ in range(4):
        time.sleep(1.2)
        try:
            return json.load(urllib.request.urlopen(req, timeout=40))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return {"missing": True}
            time.sleep(min(int(e.headers.get("Retry-After") or 30), 120))
        except Exception:
            time.sleep(5)
    return None


def compare(cite, d, registered=None):
    if d is None:
        return "lookup failed"
    if d.get("missing"):
        return "DOI does not exist"
    c, out = norm(cite), []
    title = d.get("title") or ""
    words = [w for w in norm(title if isinstance(title, str) else title[0]).split() if len(w) > 3]
    if words and sum(w in c for w in words) / len(words) < .7:
        out.append(f"title is '{title}'")
    a = d.get("author") or []
    fam = norm(a[0].get("family") or a[0].get("literal") or "") if a else ""
    if fam and fam not in c and fam.split()[-1] not in c:
        out.append(f"first author is {fam}")
    years = {str(p[0][0]) for k in ("issued", "published-print", "published-online", "published") if (p := (d.get(k) or {}).get("date-parts")) and p[0] and p[0][0]}
    if years and str(registered) not in years and not any(y in cite for y in years):
        out.append(f"year is {sorted(years)}")
    return "; ".join(out) or "ok"


bad = 0
CACHE.mkdir(exist_ok=True)
for f in sorted((ROOT / "docs" / "cards").glob("*.yaml")):
    if sys.argv[1:] and f.stem not in sys.argv[1:]:
        continue
    cf = CACHE / f"{f.stem}.json"
    seen = json.loads(cf.read_text()) if cf.exists() else {}
    new = {}
    for key, card in (yaml.safe_load(f.read_text()) or {}).items():
        for r in card.get("references", []):
            if "doi" not in r:
                res = f"no DOI: {r.get('isbn') or r.get('no_doi') or 'NO REASON GIVEN'}"
            else:
                k = f"{r['doi']}|{r['cite']}"
                res = seen.get(k)
                if res != "ok":
                    res = compare(r["cite"], fetch(r["doi"]), r.get("doi_year"))
                new[k] = res
                cf.write_text(json.dumps({**seen, **new}, indent=1, ensure_ascii=False))
            if res != "ok":
                bad += not res.startswith("no DOI: ") or "NO REASON" in res
                print(f"{f.stem}.{key}: {res}\n    {r['cite'][:140]}")
    cf.write_text(json.dumps(new, indent=1, ensure_ascii=False))
    print(f"{f.stem}: {len(new)} DOIs, {sum(v == 'ok' for v in new.values())} ok")
sys.exit(bool(bad))
