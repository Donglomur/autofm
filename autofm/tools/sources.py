"""FIND SOURCES: from a NEED to the models that were built for it, with the evidence why.

A need (what the machine must compute, in the domain's own words) is almost never written in a model's name, so
searching model names returns nothing and falls back to whatever is most downloaded. This tool goes the way a
researcher would:
  1. the LITERATURE: which methods solved this need (OpenAlex and arXiv), and the method names they introduce;
  2. those names and the need's own words on HUGGING FACE: repository names and the full text of model cards;
  3. the same on GITHUB, where much of science releases its checkpoints;
then returns candidates ranked by EVIDENCE that they were built for the need (papers, citations, released weights),
never by downloads. With donor_kind (the kind of model a training-pressure argument names, possibly from another
field), the search and the relevance test use the donor kind's words instead of the need's.

Contamination fails CLOSED: every returned candidate's name, description and card (Hugging Face) or README (GitHub)
is checked for the benchmark's names (its aliases and task names; underscores, hyphens and spaces interchangeable).
A candidate that mentions them is "flagged"; one whose card/README could not be read is "unchecked" -- never
presented as clean. Network failures are retried (HTTP 429 and 5xx, honouring Retry-After) and every source reports
its calls, failures and errors, so an outage is never silent.
"""
from __future__ import annotations

import html
import json
import math
import re
import subprocess
import time
import urllib.parse
import urllib.request
from collections import defaultdict

UA = {"User-Agent": "autofm-research-harness/1.0"}
NOW_YEAR = time.localtime().tm_year
STOP = set("""a an the of for and or in on with from to by using via toward towards based deep learning neural network
networks model models method methods prediction predicting predict accurate improved novel new approach framework
analysis data large scale sequence sequences transformer transformers language
we our is are this that its into at as be can study learning-based identification detection classification""".split())


class _Sources:
    """Per-source accounting: calls, failures and the first errors of each source."""

    def __init__(self):
        self.stats: dict[str, dict] = defaultdict(lambda: {"calls": 0, "failed": 0, "errors": []})

    def ok(self, source: str) -> None:
        self.stats[source]["calls"] += 1

    def fail(self, source: str, err) -> str:
        st = self.stats[source]
        st["calls"] += 1
        st["failed"] += 1
        msg = f"{type(err).__name__}: {str(err)[:200]}" if isinstance(err, BaseException) else str(err)[:240]
        if len(st["errors"]) < 3:
            st["errors"].append(msg)
        return msg

    def report(self) -> dict:
        return {k: dict(v) for k, v in self.stats.items()}


LOG = _Sources()
RETRIES, BACKOFF = 3, 2.0


def _get(url: str, timeout: int = 25) -> str:
    """GET with retries on HTTP 429 and 5xx (Retry-After honoured, else exponential backoff); raises on failure."""
    import urllib.error
    last = None
    for attempt in range(RETRIES + 1):
        req = urllib.request.Request(url, headers=UA)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            last = e
            if e.code != 429 and e.code < 500:
                raise
            ra = (e.headers or {}).get("Retry-After") if hasattr(e, "headers") else None
            wait = float(ra) if ra and str(ra).replace(".", "", 1).isdigit() else BACKOFF * 2 ** attempt
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = e
            wait = BACKOFF * 2 ** attempt
        if attempt < RETRIES:
            time.sleep(min(wait, 30.0))
    raise last


def _papers(phrase: str, n: int) -> list[dict]:
    out = []
    try:
        q = urllib.parse.quote(phrase)
        sel = "&select=title,publication_year,cited_by_count,doi,id,abstract_inverted_index"
        d = json.loads(_get(f"https://api.openalex.org/works?search={q}&per-page={n}" + sel))
        # the same search restricted to the last two years: relevance ranking alone favours established, older work
        recent = json.loads(_get(f"https://api.openalex.org/works?search={q}&per-page={n}"
                                 f"&filter=from_publication_date:{NOW_YEAR - 2}-01-01" + sel))
        d["results"] = d.get("results", []) + recent.get("results", [])
        LOG.ok("openalex")
        for w in d.get("results", []):
            if w.get("title"):
                inv = w.get("abstract_inverted_index") or {}
                pos = sorted((i, word) for word, idx in inv.items() for i in idx)
                out.append({"title": w["title"], "year": w.get("publication_year"), "cites": w.get("cited_by_count") or 0,
                            "url": w.get("doi") or w.get("id"), "source": "openalex",
                            "abstract": " ".join(word for _, word in pos)[:3000]})
    except Exception as e:
        out.append({"error": f"openalex: {LOG.fail('openalex', e)}"})
    try:
        words = "+AND+".join(f"all:{urllib.parse.quote(w)}" for w in phrase.split()[:6])
        xml = _get(f"https://export.arxiv.org/api/query?search_query={words}&max_results={max(3, n // 2)}")
        LOG.ok("arxiv")
        for m in re.finditer(r"<entry>.*?<id>(.*?)</id>.*?<published>(\d{4}).*?<title>(.*?)</title>.*?<summary>(.*?)</summary>",
                             xml, re.S):
            out.append({"title": html.unescape(" ".join(m.group(3).split())), "year": int(m.group(2)), "cites": None,
                        "url": m.group(1), "source": "arxiv", "abstract": html.unescape(" ".join(m.group(4).split()))[:3000]})
    except Exception as e:
        out.append({"error": f"arxiv: {LOG.fail('arxiv', e)}"})
    return out


INTRO = re.compile(r"(?:called|named|termed|dubbed|we (?:present|introduce|propose|develop|describe|report)"
                   r"|We (?:present|introduce|propose|develop|describe|report))\s+(?:a |an |the )?(?:new |novel )?"
                   r"([A-Z][A-Za-z0-9\-]{2,}|[a-z]+[A-Z][A-Za-z0-9\-]*)")


def _names(title: str, abstract: str = "") -> list[str]:
    """Method names a paper introduces: the title's part before a colon, CamelCase / alphanumeric / acronym tokens
    in the title, and names the abstract introduces ("we present X", "called X")."""
    names = []
    head = title.split(":")[0].strip()
    if ":" in title and 1 <= len(head.split()) <= 3:
        names.append(head)
    for t in re.findall(r"[A-Za-z][A-Za-z0-9\-]+", title):
        if t.lower() in STOP or len(t) < 4:
            continue
        if re.search(r"[a-z][A-Z]|[A-Z]{2,}[a-z]|[A-Za-z]\d|\d[A-Za-z]", t) or (t.isupper() and 3 <= len(t) <= 10):
            names.append(t)
    for m in re.finditer(r"\b([A-Z][A-Za-z]{1,12})[ -](\d{1,2}(?:\.\d)?)\b", title):   # versioned names: Evo 2
        if m.group(1).lower() not in STOP:
            names.append(f"{m.group(1)} {m.group(2)}")
    for m in INTRO.finditer(abstract or ""):
        if m.group(1).lower() not in STOP:
            names.append(m.group(1))
    return list(dict.fromkeys(names))


def _stems(phrases: list[str]) -> list[str]:
    words = [w for ph in phrases for w in re.findall(r"[a-z]+", ph.lower()) if w not in STOP and len(w) > 3]
    count = defaultdict(int)
    for w in words:
        count[w[:5]] += 1
    return [s for s, _ in sorted(count.items(), key=lambda kv: -kv[1])][:4]


def _hf_names(query: str, n: int = 8) -> list[dict]:
    try:
        d = json.loads(_get(f"https://huggingface.co/api/models?search={urllib.parse.quote(query)}&limit={n}"
                            "&sort=downloads"))
        LOG.ok("huggingface_search")
        return [{"repo": m["id"], "downloads": m.get("downloads"), "released": (m.get("createdAt") or "")[:10]} for m in d]
    except Exception as e:
        LOG.fail("huggingface_search", e)
        return []


def _hf_newest(query: str, n: int = 8) -> list[dict]:
    """The newest models whose names match the query (sorted by creation date)."""
    try:
        d = json.loads(_get(f"https://huggingface.co/api/models?search={urllib.parse.quote(query)}&limit={n}"
                            "&sort=createdAt&direction=-1"))
        LOG.ok("huggingface_newest")
        return [{"repo": m["id"], "released": (m.get("createdAt") or "")[:10]} for m in d]
    except Exception as e:
        LOG.fail("huggingface_newest", e)
        return []


def _hf_released(repo: str) -> str:
    try:
        out = (json.loads(_get(f"https://huggingface.co/api/models/{repo}", timeout=15)).get("createdAt") or "")[:10]
        LOG.ok("huggingface_info")
        return out
    except Exception as e:
        LOG.fail("huggingface_info", e)
        return ""


def _hf_fulltext(query: str, n: int = 25) -> list[str]:
    try:
        page = _get(f"https://huggingface.co/search/full-text?q={urllib.parse.quote(query)}&type=model")
        LOG.ok("huggingface_fulltext")
    except Exception as e:
        LOG.fail("huggingface_fulltext", e)
        return []
    repos = re.findall(r'href="/([A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+)"', page)
    skip = ("docs/", "spaces/", "datasets/", "models/", "papers/", "blog/", "search/", "settings/", "login/", "join/")
    return list(dict.fromkeys(r for r in repos if not r.startswith(skip)))[:n]


_GH_LAST = [0.0]


def _gh(query: str, n: int = 6) -> list[dict]:
    """GitHub repository search through the gh CLI (authenticated: 30 searches per minute). Rate-limit answers are
    retried with backoff; every failure is recorded."""
    for attempt in range(RETRIES + 1):
        wait = 2.1 - (time.time() - _GH_LAST[0])
        if wait > 0:
            time.sleep(wait)
        _GH_LAST[0] = time.time()
        try:
            r = subprocess.run(["gh", "api", "-X", "GET", "search/repositories", "-f",
                                f"q={query} in:name,description", "-f", "sort=stars", "-f", f"per_page={n}"],
                               capture_output=True, text=True, timeout=30)
        except FileNotFoundError:
            LOG.fail("github", "gh CLI not available")
            return []
        except Exception as e:
            LOG.fail("github", e)
            return []
        try:
            d = json.loads(r.stdout) if r.stdout.strip() else {}
        except json.JSONDecodeError:
            d = {}
        msg = (d.get("message") if isinstance(d, dict) else None) or (r.stderr.strip()[:200] if r.returncode else "")
        if r.returncode == 0 and isinstance(d, dict) and "items" in d:
            LOG.ok("github")
            return [{"repo": it["full_name"], "stars": it["stargazers_count"],
                     "released": (it.get("created_at") or "")[:10], "description": (it.get("description") or "")[:160]}
                    for it in d.get("items", [])]
        if "rate limit" in (msg or "").lower() and attempt < RETRIES:
            time.sleep(min(BACKOFF * 2 ** (attempt + 2), 60.0))
            continue
        LOG.fail("github", msg or f"gh exited {r.returncode}")
        return []
    return []


def _card(repo: str) -> str:
    """A Hugging Face model card's text; raises when it cannot be read (the caller marks the candidate unchecked)."""
    try:
        out = _get(f"https://huggingface.co/{repo}/raw/main/README.md", timeout=15)[:20000]
    except Exception as e:
        LOG.fail("huggingface_cards", e)
        raise
    LOG.ok("huggingface_cards")
    return out


def _readme(repo: str) -> str:
    """A GitHub repository's README (default branch); raises when none can be read."""
    import urllib.error
    last = None
    for name in ("README.md", "README.rst", "readme.md", "README"):
        try:
            out = _get(f"https://raw.githubusercontent.com/{repo}/HEAD/{name}", timeout=15)[:20000]
            LOG.ok("github_readmes")
            return out
        except urllib.error.HTTPError as e:
            last = e
            if e.code != 404:
                break
        except Exception as e:
            last = e
            break
    LOG.fail("github_readmes", last or "no README")
    raise last if isinstance(last, BaseException) else FileNotFoundError("no README")


def bench_patterns(terms: list[str]) -> list[re.Pattern]:
    """Whole-word, case-insensitive patterns for a benchmark's names; '_', '-' and ' ' are interchangeable."""
    out = []
    for t in dict.fromkeys(str(x).strip() for x in terms or [] if str(x).strip()):
        parts = [re.escape(p) for p in re.split(r"[\s_\-]+", t) if p]
        if parts:
            out.append(re.compile(r"(?<![a-z0-9])" + r"[\s_\-]?".join(parts) + r"(?![a-z0-9])", re.I))
    return out


def contamination(texts: list[str], pats: list[re.Pattern]) -> list[str]:
    """The benchmark names a candidate's texts mention."""
    hits = []
    for p in pats:
        if any(p.search(t or "") for t in texts):
            hits.append(p.pattern)
    return hits


def find_sources(need: str, phrasings: list[str] | None = None, benchmark_terms: list[str] | None = None,
                 max_candidates: int = 15, donor_kind: str | None = None) -> dict:
    """need: the capability in plain words. phrasings: 2-5 other ways a paper or model card would say it (the task
    name, the signal, the biological or physical process). benchmark_terms: names of the benchmark being evaluated
    (its aliases, dataset and task names) so candidates possibly trained on its labels are flagged. donor_kind: the
    kind of model the training-pressure argument names (e.g. a speech model trained to separate speakers): when
    given, it (with the phrasings) drives the search and the relevance test instead of the need."""
    global LOG
    LOG = _Sources()
    lead = donor_kind.strip() if donor_kind and donor_kind.strip() else need
    phrases = list(dict.fromkeys([lead] + list(phrasings or [])))[:6]
    pats = bench_patterns(benchmark_terms or [])
    papers, errors = [], []
    for ph in phrases:
        for p in _papers(ph, 12):
            (errors if "error" in p else papers).append(p)
    seen = set()
    papers = [p for p in papers if not (p["title"].lower() in seen or seen.add(p["title"].lower()))]
    # method names introduced by the literature, weighted by citations
    name_ev: dict[str, list[dict]] = defaultdict(list)
    for p in papers:
        for nm in _names(p["title"], p.get("abstract", "")):
            name_ev[nm].append(p)
    def weight(ev):
        # citations PER YEAR since publication (total citations favour old work by construction), plus a boost
        # for the last two years
        out = 0.0
        for p in ev:
            age = max(1, NOW_YEAR - (p.get("year") or NOW_YEAR) + 1)
            out += 1 + math.log1p((p["cites"] or 0) / age) + (1.0 if age <= 2 else 0.5 if age == 3 else 0.0)
        return out
    names = sorted(name_ev, key=lambda k: -weight(name_ev[k]))[:16]

    # candidates are ARTIFACTS (a Hugging Face model or a code repository), found through the literature's method
    # names and through the need's own words; each is kept only if it is about the need
    stems = _stems(phrases)
    arts: dict[str, dict] = {}

    def art(key, where):
        return arts.setdefault(key.lower(), {"artifact": key, "where": where, "found_by": [], "papers": [], "stars": None,
                                             "description": "", "relevant": False, "flags": [], "score": 0.0,
                                             "released": ""})

    queries = [(nm, f'"{nm}"') for nm in names] + [(ph, ph) for ph in phrases[:4]]
    for label, q in queries:
        for h in _hf_names(label, 5):
            a = art(h["repo"], "huggingface")
            a["found_by"].append(label)
            a["released"] = a["released"] or h.get("released", "")
        for g in _gh(q if label in phrases else f'{q} {stems[0]}' if stems else q, 5):
            a = art(g["repo"], "github")
            a["found_by"].append(label)
            a["stars"], a["description"] = g["stars"], g["description"]
            a["released"] = a["released"] or g.get("released", "")
    for ph in phrases[:4]:
        for repo in _hf_fulltext(ph):
            art(repo, "huggingface")["found_by"].append(f"card text: {ph}")
    for nm in names[:10]:                         # newest releases of the methods the literature names
        for h in _hf_newest(nm, 4):
            a = art(h["repo"], "huggingface")
            a["found_by"].append(f"newest: {nm}")
            a["released"] = a["released"] or h["released"]
    lit = {nm.lower(): name_ev[nm] for nm in names}
    for a in arts.values():
        text = (a["artifact"] + " " + a["description"]).lower()
        a["card_error"] = None
        if a["where"] == "huggingface":
            try:
                a["card"] = _card(a["artifact"])
            except Exception as e:
                a["card"], a["card_error"] = "", f"{type(e).__name__}: {str(e)[:120]}"
            text += " " + a["card"].lower()[:20000]
        if a["where"] == "huggingface" and not a["released"]:
            a["released"] = _hf_released(a["artifact"])
        hits = sum(st in text for st in stems)
        # a literature name links to an artifact only as a whole token of the MODEL's own name (not its owner), so
        # "GENA" does not match "genai-archive"; spaces in versioned names may be absent ("Evo 2" ~ "evo2")
        mname = a["artifact"].split("/")[-1].lower()
        def links(nm):
            k = re.escape(nm.lower()).replace("\\ ", "[ _\\-]?")
            return len(nm) >= 3 and re.search(rf"(^|[^a-z0-9]){k}([^a-z]|$)", mname) is not None
        linked = [nm for nm in lit if links(nm)]
        # about the need: linked to a paper that solved it, or at least two of the need's words in its card/description
        a["relevant"] = (bool(linked) and hits >= 1) or hits >= 2
        for nm in linked:
            a["papers"] += [{"title": p["title"], "year": p["year"], "cites": p["cites"], "url": p["url"]} for p in lit[nm][:3]]
        yr = int(a["released"][:4]) if a["released"][:4].isdigit() else None
        recent = 1.5 if yr and NOW_YEAR - yr <= 1 else 0.75 if yr and NOW_YEAR - yr == 2 else 0.0
        a["score"] = (hits + sum(weight(lit[nm]) for nm in linked) + 0.3 * math.log1p(a["stars"] or 0)
                      + 0.5 * len(set(a["found_by"])) + recent)
        a["linked"] = sorted(linked, key=lambda nm: -weight(lit[nm]))
    # contamination, fail closed: names, descriptions and the card (HF) or README (GitHub) of every relevant candidate
    counts = {"flagged": 0, "unchecked": 0, "clean": 0}
    for a in arts.values():
        if not a["relevant"]:
            continue
        texts = [a["artifact"], a["description"]]
        if a["where"] == "github":
            try:
                texts.append(_readme(a["artifact"]))
            except Exception as e:
                a["card_error"] = f"{type(e).__name__}: {str(e)[:120]}"
        else:
            texts.append(a.get("card", ""))
        hits = contamination(texts, pats)
        if hits:
            a["contamination"] = "flagged"
            a["flags"].append(f"mentions the benchmark ({', '.join(hits)}): may be trained on its labels")
        elif a["card_error"] or (a["where"] == "huggingface" and not a.get("card")):
            a["contamination"] = "unchecked"
            a["flags"].append("contamination unchecked: its " + ("card" if a["where"] == "huggingface" else "README")
                              + f" could not be read ({a['card_error'] or 'empty'}); do not use it until its training "
                              "data is shown disjoint")
        else:
            a["contamination"] = "clean"
        counts[a["contamination"]] += 1
    # one candidate per model FAMILY (sizes, species, re-uploads and ports of one method are one candidate): the
    # method name it is linked to in the literature, else the first distinctive token of its model name
    def family(a):
        if a.get("linked"):
            return a["linked"][0].lower()
        toks = [t for t in re.split(r"[-_.]", a["artifact"].split("/")[-1].lower()) if t]
        good = [t for t in toks if t not in STOP and not re.fullmatch(r"v?\d+(\.\d+)?[kmbt]?|tiny|small|base|large|"
                                                                      r"medium|mini|xl|xxl|hf|ft|finetuned", t)]
        return (good or toks or [a["artifact"].lower()])[0]
    fams: dict[str, dict] = {}
    for a in sorted((a for a in arts.values() if a["relevant"]), key=lambda a: -a["score"]):
        fam = family(a)
        f = fams.setdefault(fam, {"family": fam, "score": a["score"], "artifacts": [], "papers": [], "flags": [],
                                  "found_by": [], "contamination": "clean"})
        f["artifacts"].append({"artifact": a["artifact"], "where": a["where"], "stars": a["stars"],
                               "released": a["released"], "description": a["description"][:120],
                               "contamination": a["contamination"]})
        rank = {"clean": 0, "unchecked": 1, "flagged": 2}
        if rank[a["contamination"]] > rank[f["contamination"]]:
            f["contamination"] = a["contamination"]
        f["latest_release"] = max(f.get("latest_release", ""), a["released"] or "")
        f["papers"] += [p for p in a["papers"] if p not in f["papers"]]
        f["flags"] += [f"{a['artifact']}: {x}" for x in a["flags"]]
        f["found_by"] += a["found_by"]
    ranked = sorted(fams.values(), key=lambda f: -(f["score"] + 0.2 * (len(f["artifacts"]) - 1)))[:max_candidates]
    for f in ranked:
        f["score"] = round(f["score"] + 0.2 * (len(f["artifacts"]) - 1), 2)
        f["artifacts"] = f["artifacts"][:6]
        f["papers"] = f["papers"][:3]
        f["found_by"] = list(dict.fromkeys(f["found_by"]))[:4]
    return {"need": need, "donor_kind": donor_kind or None, "searched_for": phrases, "candidates": ranked,
            "papers": [{k: v for k, v in p.items() if k != "abstract"} for p in sorted(papers, key=lambda p: -(p["cites"] or 0))[:25]],
            "errors": errors + [f"{src}: {e}" for src, st in LOG.report().items() if src not in ("openalex", "arxiv")
                                for e in st["errors"]],
            "sources": LOG.report(), "contamination": {**counts, "benchmark_terms": list(benchmark_terms or [])},
            "how_to_use": "Candidates are downloadable artifacts (Hugging Face models, code repositories), ranked by "
                          "evidence they were BUILT for the need (cards and descriptions about it, the papers that "
                          "introduced them, citations PER YEAR, stars) with a boost for releases of the last two "
                          "years, never by downloads. Prefer the strongest RECENT family that fits the need. For a GitHub repository, check its "
                          "README for released weights. Read the top papers' methods, check "
                          "each candidate's weights exist and what they were trained on (flags), then measure the "
                          "shortlist with `screen` / `verify_cut`. A flagged candidate may carry the benchmark's "
                          "answers, and an unchecked one could not be cleared: use neither unless its training data is "
                          "shown to be disjoint. 'sources' counts each source's calls and failures: a failed source "
                          "means the list is incomplete."}
