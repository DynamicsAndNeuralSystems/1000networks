"""Look up each planned family's reference on Crossref (then DataCite for arXiv) and compare author, year and title.

    python scripts/find_refs.py docs/plan_families.psv docs/plan_references.csv
"""
import csv, json, re, sys, time, unicodedata, urllib.error, urllib.parse, urllib.request
from pathlib import Path
from difflib import SequenceMatcher

def norm(s):
    s = unicodedata.normalize("NFKD", re.sub("<[^>]+>", "", s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()

def get(url):
    """One request at a time, at most one a second; on 429 wait as long as the server asks (default 60 s)."""
    for k in range(5):
        time.sleep(1.2)
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "reference-check/1.0"}), timeout=40))
        except urllib.error.HTTPError as e:
            wait = int(e.headers.get("Retry-After") or 60) if e.code == 429 else 5
            print("HTTP", e.code, "waiting", wait, flush=True)
            time.sleep(min(wait, 300))
        except Exception:
            time.sleep(5)
    return None

def lookup(r):
    if not r["author"]: return {}
    q = urllib.parse.urlencode({"query.bibliographic": f"{r['reftitle']} {r['author']} {r['year']}", "rows": 6,
                                "select": "DOI,title,subtitle,author,issued,container-title,published-print,type"})
    d = get("https://api.crossref.org/works?" + q)
    best = None
    for it in (d or {}).get("message", {}).get("items", []):
        t = (it.get("title") or [""])[0]; full = t + " " + " ".join(it.get("subtitle") or [])
        s = max(SequenceMatcher(None, norm(x), norm(r["reftitle"])).ratio() for x in (t, full))
        fams = [norm(a.get("family", "")) for a in it.get("author", [])]
        au = any(norm(r["author"]) in f or (f and f in norm(r["author"])) for f in fams)
        yrs = [it[k]["date-parts"][0][0] for k in ("issued", "published-print") if it.get(k) and it[k]["date-parts"][0][0]]
        y = int(r["year"]) in yrs
        sc = s + .3 * au + .2 * y
        if best is None or sc > best["score"]:
            best = dict(score=round(sc, 2), title_match=round(s, 2), author_ok=au, year_ok=y, doi=it["DOI"], found_title=t[:120],
                        found_authors="; ".join(a.get("family", "") for a in it.get("author", []))[:100], found_year=yrs[:1] and yrs[0],
                        journal=(it.get("container-title") or [""])[0])
    return best or {}

rows = list(csv.DictReader(open(sys.argv[1]), delimiter="|", quoting=csv.QUOTE_NONE))
cache = Path(sys.argv[2]).with_suffix(".cache.json")     # so an interrupted run resumes
seen = json.loads(cache.read_text()) if cache.exists() else {}
res = []
for r in rows:
    k = f"{r['author']}|{r['year']}|{r['reftitle']}"
    if not seen.get(k):
        seen[k] = lookup(r)
        cache.write_text(json.dumps(seen))
    res.append(seen[k])
cols = ["family", "author", "year", "reftitle", "score", "title_match", "author_ok", "year_ok", "doi", "found_title", "found_authors", "found_year", "journal"]
with open(sys.argv[2], "w", newline="") as f:
    w = csv.DictWriter(f, cols); w.writeheader()
    for r, b in zip(rows, res):
        w.writerow({"family": f"{r['cls']}.{r['key']}", "author": r["author"], "year": r["year"], "reftitle": r["reftitle"], **b})
bad = [(f"{r['cls']}.{r['key']}", r["author"], r["year"], b.get("found_title"), b.get("found_authors"), b.get("found_year"), b.get("title_match")) for r, b in zip(rows, res) if not (b and b["title_match"] > .9 and b["author_ok"] and b["year_ok"])]
print(len(rows), "families;", len(rows) - len(bad), "references confirmed")
for x in bad: print(x)
