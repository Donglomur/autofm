"""FIND: search the world's models for one that may hold a computation, and inspect it before downloading.

Model hubs index models by keywords and tasks, not by the computations inside them, so the scientist should search
with several phrasings (the task the donor was trained on, the signal type, the mechanism) and then confirm with
SEE tools. Everything here except download_model reads metadata only. Every function takes Hugging Face HUB ids
("org/name"), never local paths: a model card is fetched from the hub, so a file on this computer can never be read
through it (hub_id() enforces this).
"""
from __future__ import annotations

import json
import re
from collections import defaultdict

from huggingface_hub import HfApi, ModelCard, get_safetensors_metadata, hf_hub_download, snapshot_download

API = HfApi()


def hub_id(repo_id: str) -> str:
    """repo_id if it is a valid Hugging Face hub id ("org/name" or "name") and NOT a local path; else ValueError."""
    import os
    from pathlib import Path
    from huggingface_hub.utils import HFValidationError, validate_repo_id
    rid = str(repo_id or "").strip()
    if not rid or rid.startswith(("/", "~", ".")) or "\\" in rid or rid.count("/") > 1:
        raise ValueError(f"{repo_id!r} is not a hub id: give 'org/name' (local files are not read by FIND tools)")
    if os.path.exists(rid) or os.path.exists(os.path.expanduser(rid)) or \
            (os.environ.get("AUTOFM_WS") and (Path(os.environ["AUTOFM_WS"]) / rid).exists()):
        raise ValueError(f"{repo_id!r} names a local file or folder; FIND tools read hub ids only")
    try:
        validate_repo_id(rid)
    except HFValidationError as e:
        raise ValueError(f"{repo_id!r} is not a valid hub id: {e}") from None
    return rid


def _variants(query: str) -> list[str]:
    q = query.strip().lower()
    words = [w for w in re.split(r"[^a-z0-9]+", q) if len(w) > 2]
    out = [q, "-".join(words), "_".join(words), "".join(words)] + words
    return list(dict.fromkeys(v for v in out if v))


def search_models(query: str, pipeline_tag: str | None = None, library: str | None = None, limit: int = 20,
                  sort: str = "downloads") -> list[dict]:
    """Search the Hugging Face Hub. The hub matches words in repository names, so this searches the whole phrase,
    each word and joined variants, and merges the results by downloads. Add pipeline_tag (e.g.
    'audio-classification', 'image-classification', 'feature-extraction', 'fill-mask') or library to narrow it.
    Each result says which search terms matched it."""
    limit = max(1, min(int(limit), 100))
    found: dict[str, dict] = {}
    for v in (_variants(query) if query else [None]):
        kw = {"search": v, "limit": limit, "sort": sort}
        if pipeline_tag:
            kw["pipeline_tag"] = pipeline_tag
        if library:
            kw["library"] = library
        try:
            it = API.list_models(**kw, expand=["downloads", "likes", "pipeline_tag", "library_name", "tags", "lastModified"])
        except TypeError:
            it = API.list_models(**kw)
        for m in it:
            rec = found.setdefault(m.id, {
                "id": m.id, "downloads": getattr(m, "downloads", None) or 0, "likes": getattr(m, "likes", None),
                "task": getattr(m, "pipeline_tag", None), "library": getattr(m, "library_name", None),
                "tags": [t for t in (getattr(m, "tags", None) or []) if not t.startswith(("region:", "endpoints"))][:12],
                "last_modified": str(getattr(m, "last_modified", "") or "")[:10], "matched": []})
            if v:
                rec["matched"].append(v)
    ranked = sorted(found.values(), key=lambda r: (-len(r["matched"]), -(r["downloads"] or 0)))
    return ranked[:limit]


def model_card(repo_id: str, max_chars: int = 6000, revision: str | None = None) -> dict:
    """The model card of a HUB model: what it was trained on, how, its architecture notes, license and intended
    inputs. Hub ids only: the card's README.md is downloaded from the hub (ModelCard.load would read a local file
    with the same name, which is how a session could read any file on this computer)."""
    rid = hub_id(repo_id)
    max_chars = max(1, min(int(max_chars), 50000))
    readme = hf_hub_download(rid, "README.md", revision=revision or None, repo_type="model")
    with open(readme, encoding="utf-8", errors="replace") as f:
        card = ModelCard(f.read(), ignore_metadata_errors=True)
    data = card.data.to_dict() if card.data else {}
    return {"id": rid, "metadata": {k: data[k] for k in list(data)[:25]}, "text": card.text[:max_chars],
            "truncated": len(card.text) > max_chars}


def _group(name: str, depth: int) -> str:
    parts = name.split(".")
    parts = [("#" if p.isdigit() else p) for p in parts[:-1]]
    return ".".join(parts[:depth]) or "(root)"


def model_structure(repo_id: str, revision: str | None = None, depth: int = 3) -> dict:
    """Architecture without downloading weights: config fields, parameter count, tensors grouped by module path
    (repeated layers collapsed as '#'), and the files in the repo with sizes."""
    repo_id = hub_id(repo_id)
    info = API.model_info(repo_id, revision=revision, files_metadata=True)
    files = [{"file": s.rfilename, "mb": round((s.size or 0) / 2**20, 1)} for s in (info.siblings or [])]
    out = {"id": repo_id, "sha": info.sha, "files": files[:60], "total_gb": round(sum(f["mb"] for f in files) / 1024, 2)}
    try:
        with open(hf_hub_download(repo_id, "config.json", revision=revision)) as f:
            cfg = json.load(f)
        out["config"] = {k: v for k, v in cfg.items() if isinstance(v, (int, float, str, bool)) or k == "architectures"}
    except Exception as e:
        out["config"] = f"no config.json ({type(e).__name__})"
    try:
        meta = get_safetensors_metadata(repo_id, revision=revision)
        groups, layers, total = defaultdict(int), set(), 0
        examples = {}
        for fm in meta.files_metadata.values():
            for name, t in fm.tensors.items():
                n = 1
                for d in t.shape:
                    n *= d
                total += n
                g = _group(name, depth)
                groups[g] += n
                examples.setdefault(g, f"{name} {t.dtype} {list(t.shape)}")
                m = re.search(r"\.(\d+)\.", name)
                if m:
                    layers.add(int(m.group(1)))
        out["parameters"] = total
        out["repeated_blocks"] = (max(layers) + 1) if layers else 0
        out["modules"] = [{"path": g, "params": n, "example_tensor": examples[g]}
                          for g, n in sorted(groups.items(), key=lambda x: -x[1])[:60]]
    except Exception as e:
        out["modules"] = f"no safetensors metadata ({type(e).__name__}); weights may be .bin/.pth: see files"
    return out


def download_model(repo_id: str, revision: str | None = None, allow_patterns: list[str] | None = None,
                   max_gb: float = 20.0) -> dict:
    """Download a model snapshot into the local cache. Refuses downloads above max_gb (raise it deliberately).
    Use allow_patterns (e.g. ['*.json', '*.safetensors']) to skip duplicate weight formats."""
    repo_id = hub_id(repo_id)
    info = API.model_info(repo_id, revision=revision, files_metadata=True)
    import fnmatch
    sel = [s for s in (info.siblings or [])
           if not allow_patterns or any(fnmatch.fnmatch(s.rfilename, p) for p in allow_patterns)]
    gb = sum((s.size or 0) for s in sel) / 2**30
    if gb > max_gb:
        return {"refused": f"{gb:.1f} GB exceeds max_gb={max_gb}; narrow allow_patterns or raise max_gb"}
    path = snapshot_download(repo_id, revision=revision or info.sha, allow_patterns=allow_patterns)
    return {"id": repo_id, "revision": info.sha, "path": path, "gb": round(gb, 3), "files": len(sel)}
