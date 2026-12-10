"""The lab's scientific state, persisted as one JSON file plus an append-only event log.

Borrowed structure (read from the source code):
- Nodes form an experiment tree with ancestry and visit counts (ERA futs.py, aira-dojo journal.py, DGM archive).
  Every experiment is kept, failures included: weak results are stepping stones (DGM keeps all compiled children).
- The champion is the node the model currently IS; promotion advances it, nothing else does (autoresearch: keep
  advances the branch, discard resets it).
- Hypotheses and observations follow SHELDON state.py: a hypothesis is pending / tested / shelved / refuted, a
  refinement is a new sibling with `parent` set (never an edit), and an observation carries a verdict per hypothesis
  it bears on.
- Lessons are typed, so "it crashed" is never stored as "it does not work".

Rounds: `round` is the number of the round that runs next (or is running). A round opens with `open_round()` (a
fresh round id, `rid`) and closes with `close_round()`, which logs `round_end` FOR THAT ROUND (of_round, rid) before
the counter moves on, on every path (judged, nothing selected, a failed design phase, an interruption). Every event
logged while a round is open carries its rid.

Persistence: `save()` takes a file lock and refuses to overwrite a state.json written by someone else after this
copy was loaded (a version counter), so a stale copy (a CLI command started hours ago) can never erase the live lab.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

PENDING, TESTED, SHELVED, REFUTED = "pending", "tested", "shelved", "refuted"
LIVE = (PENDING, TESTED)
RELATIONS = ("supports", "refutes", "neutral")
LESSON_KINDS = ("part_transfers", "part_inert", "part_harmful", "cut_wrong", "connection_failed", "wiring",
                "measurement_invalid", "implementation_bug", "other")
POOL_KEEP_CLOSED = 300          # closed pool entries kept in state.json (open ones are never dropped)


class StaleState(RuntimeError):
    """state.json changed on disk after this copy was loaded: saving would erase someone else's work."""


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:6]}"


def _build(cls, d: dict):
    """A dataclass from a stored dict, ignoring fields this version does not know (state written by another
    version must not crash the lab on restart)."""
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in d.items() if k in names})


@dataclass
class Node:
    id: str
    parent: str | None
    hypothesis: str | None
    dir: str | None                      # experiment folder in the workspace
    move: dict = field(default_factory=dict)     # {"kind": improve|replace|add|insert|remove|rewire, "parts", "what"}
    diff: dict = field(default_factory=dict)     # what the judge found changed vs the parent machine
    summary: str = ""
    prediction: dict = field(default_factory=dict)
    lock: str = ""
    outcome: str | None = None           # judge's typed outcome
    score: float | None = None           # panel mean of the real machine on the judge rows
    scores: dict = field(default_factory=dict)
    credit: dict = field(default_factory=dict)  # new parts vs fakes in place: gain, SE, credited
    vs_champion: dict = field(default_factory=dict)
    visits: int = 0
    artifact_hash: str = ""              # hash of the snapshot the judge actually evaluated (verified before reuse)
    parts: dict = field(default_factory=dict)    # provenance per part touched: {name: {origin, donor, how}}
    round: int = 0
    is_champion: bool = False
    t: float = field(default_factory=time.time)
    champion_at_build: str | None = None # the champion the move was planned against: its verdict compares with it
    verdict_id: str = ""                 # one id for score, scores, credit and vs_champion: they come from one run
    vs_current: dict = field(default_factory=dict)  # a rejudge only: the move vs the champion at rejudge time
    origin: str = "scientist"            # "scientist" | "harness" (a combination the harness put in the pool)


@dataclass
class Hypothesis:
    """A claim about the WORLD (the data and what produces it) and about what the machine lacks, not about plumbing.
    statement: the mechanism. explains: which observed failures (the diagnosis) it accounts for. predicts: which
    inputs fail now and what a fix would change. test: the protocol (controls, cuts, junctions) -- kept apart."""
    id: str
    statement: str
    rationale: str = ""
    parent: str = ""
    status: str = PENDING
    born: int = 0
    touched: int = 0
    reason: str = ""
    nodes: list = field(default_factory=list)
    explains: str = ""
    predicts: str = ""
    test: str = ""
    new_evidence: str = ""
    confidence: float | None = None      # the scientist's stated belief (0..1), revised each round from the evidence
    confidence_why: str = ""


@dataclass
class Observation:
    id: str
    content: str
    round: int = 0
    verdicts: dict = field(default_factory=dict)   # hypothesis id -> {"relation", "why"}


@dataclass
class Lesson:
    id: str
    kind: str
    text: str
    node: str | None = None
    round: int = 0


class Lab:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path, self.log = self.root / "state.json", self.root / "events.jsonl"
        self.nodes: dict[str, Node] = {}
        self.hypotheses: dict[str, Hypothesis] = {}
        self.observations: dict[str, Observation] = {}
        self.lessons: list[Lesson] = []
        self.champion: str | None = None
        self.round = 0
        self.rid: str | None = None          # id of the round in progress (None between rounds)
        self.version = 0                     # bumped by every save; a save over a newer file is refused
        self.best_by_round: list[float] = []
        # EXPLORATION state: what is not yet explained -- unexplained observations, diagnosed gaps, contradictions --
        # {id: {"id", "kind", "text", "source", "status": "open"|"closed", "round", "closed_by", "key"}}
        self.open_items: dict[str, dict] = {}
        # candidate moves drafted but not selected: the exploration reserve later rounds draw from
        self.pool: list[dict] = []
        # sessions running right now (builds, extractions): a restart resumes them instead of orphaning their work
        self.inflight: list[dict] = []
        # one lock for everything several threads of the lab touch (saving, verdicts, sessions in flight)
        self.lock = threading.RLock()
        if self.path.exists():
            d = json.loads(self.path.read_text())
            self.nodes = {k: _build(Node, v) for k, v in d["nodes"].items()}
            self.hypotheses = {k: _build(Hypothesis, v) for k, v in d["hypotheses"].items()}
            self.observations = {k: _build(Observation, v) for k, v in d["observations"].items()}
            self.lessons = [_build(Lesson, v) for v in d["lessons"]]
            self.champion, self.round = d["champion"], d["round"]
            self.rid, self.version = d.get("rid"), int(d.get("version", 0))
            self.best_by_round = d.get("best_by_round", [])
            self.open_items, self.pool = d.get("open_items", {}), d.get("pool", [])
            self.inflight = d.get("inflight", [])

    # ---- persistence ----
    def _pool_kept(self) -> list[dict]:
        """Every open pool entry is kept; of the closed ones (selected, superseded, retired) the newest few."""
        closed = [i for i, c in enumerate(self.pool) if c.get("status") != "pool"]
        drop = set(closed[:-POOL_KEEP_CLOSED]) if len(closed) > POOL_KEEP_CLOSED else set()
        return [c for i, c in enumerate(self.pool) if i not in drop]

    def save(self) -> None:
        with self.lock:
            self._save()

    def _save(self) -> None:
        d = {"nodes": {k: asdict(v) for k, v in self.nodes.items()},
             "hypotheses": {k: asdict(v) for k, v in self.hypotheses.items()},
             "observations": {k: asdict(v) for k, v in self.observations.items()},
             "lessons": [asdict(v) for v in self.lessons], "champion": self.champion, "round": self.round,
             "rid": self.rid, "best_by_round": self.best_by_round, "open_items": self.open_items,
             "pool": self._pool_kept(), "inflight": list(self.inflight)}
        with open(self.root / "state.lock", "a+") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                on_disk = 0
                if self.path.exists():
                    try:
                        on_disk = int(json.loads(self.path.read_text()).get("version", 0))
                    except (ValueError, OSError):
                        on_disk = 0
                if on_disk > self.version:
                    raise StaleState(f"{self.path} is at version {on_disk}, this copy was loaded at {self.version}: "
                                     "refusing to overwrite newer lab state")
                d["version"] = self.version + 1
                tmp = self.path.with_suffix(f".tmp{os.getpid()}")
                tmp.write_text(json.dumps(d, indent=1))
                os.replace(tmp, self.path)
                self.version += 1
            finally:
                fcntl.flock(lk, fcntl.LOCK_UN)

    _event_lock = threading.Lock()

    def event(self, kind: str, **body) -> None:
        rec = {"t": time.time(), "round": self.round, "kind": kind}
        if self.rid and "rid" not in body:
            rec["rid"] = self.rid
        rec.update(body)
        with Lab._event_lock, self.log.open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")

    # ---- rounds ----
    def open_round(self, **body) -> str:
        """Start round `self.round`: a fresh round id; logs round_start (with of_round, rid and `body`)."""
        self.rid = uuid.uuid4().hex
        self.event("round_start", of_round=self.round, **body)
        return self.rid

    def close_round(self, status: str, **body) -> None:
        """End the round in progress: round_end is logged FOR this round (of_round, rid), then the counter moves on
        and the state is saved. Every way a round can end goes through here."""
        r = self.round
        if self.champion in self.nodes:
            self.best_by_round.append(self.nodes[self.champion].score)
        self.event("round_end", of_round=r, status=status, **body)
        self.round, self.rid = r + 1, None
        self.save()

    # ---- nodes ----
    def add_root(self, score: float, scores: dict) -> Node:
        n = Node(id="root", parent=None, hypothesis=None, dir="root", summary="seed machine",
                 outcome="seed", score=score, scores=scores, is_champion=True)
        self.nodes["root"], self.champion = n, "root"
        self.event("root", score=score)
        return n

    def add_node(self, parent: str, hypothesis: str | None, dir: str, prediction: dict, lock: str,
                 move: dict | None = None, origin: str = "scientist") -> Node:
        n = Node(id=_id("n"), parent=parent, hypothesis=hypothesis, dir=dir, prediction=prediction, lock=lock,
                 round=self.round, move=move or {}, champion_at_build=self.champion, origin=origin)
        self.nodes[n.id] = n
        p = parent
        while p is not None:              # back-propagate the visit to every ancestor (ERA futs.py)
            self.nodes[p].visits += 1
            p = self.nodes[p].parent
        if hypothesis in self.hypotheses:
            self.hypotheses[hypothesis].nodes.append(n.id)
        return n

    def scored(self) -> list[Node]:
        return [n for n in self.nodes.values() if n.score is not None and n.outcome not in ("crashed", "invalid")]

    def lineage(self, node_id: str | None = None) -> list[str]:
        """node_id (default: the champion) and its ancestors up to the root, newest first."""
        out, nid = [], node_id or self.champion
        while nid is not None and nid in self.nodes and nid not in out:
            out.append(nid)
            nid = self.nodes[nid].parent
        return out

    def promote(self, node_id: str) -> None:
        """Only a move the judge accepted against the CURRENT champion can become the champion (its own verdict, or,
        for a move judged against an older champion, its comparison with the current one)."""
        n = self.nodes[node_id]
        vc = n.vs_current or {}
        against_now = n.champion_at_build in (None, self.champion) or (vc.get("accept") and vc.get("against") == self.champion)
        if n.outcome not in ("accepted", "simplified") or not against_now:
            raise ValueError(f"node {node_id} ({n.outcome}) has no accepted verdict against the champion {self.champion}")
        if self.champion:
            self.nodes[self.champion].is_champion = False
        self.nodes[node_id].is_champion = True
        self.champion = node_id
        self.event("promote", node=node_id, score=self.nodes[node_id].score)

    # ---- hypotheses and observations (SHELDON) ----
    def add_hypothesis(self, statement: str, rationale: str = "", parent: str = "", **fields_) -> Hypothesis:
        keep = {k: str(v) for k, v in fields_.items() if k in ("explains", "predicts", "test", "new_evidence") and v}
        h = Hypothesis(id=_id("h"), statement=str(statement), rationale=str(rationale), parent=parent,
                       born=self.round, touched=self.round, **keep)
        self.hypotheses[h.id] = h
        return h

    def set_status(self, hid: str, status: str, reason: str = "") -> None:
        """An explicit status change by the scientist (refute, shelve, revive)."""
        h = self.hypotheses[hid]
        h.status, h.reason, h.touched = status, str(reason), self.round

    def mark_tested(self, hid: str) -> None:
        """A judged move bore on this hypothesis: PENDING becomes TESTED. A refuted or shelved hypothesis keeps its
        status and its reason (a later move built on it does not revive it)."""
        h = self.hypotheses.get(hid)
        if h is None:
            return
        h.touched = self.round
        if h.status == PENDING:
            h.status = TESTED

    def add_observation(self, content: str, verdicts: dict) -> Observation:
        clean = {k: v for k, v in (verdicts or {}).items()
                 if k in self.hypotheses and isinstance(v, dict) and v.get("relation") in RELATIONS}
        o = Observation(id=_id("o"), content=str(content), round=self.round, verdicts=clean)
        self.observations[o.id] = o
        return o

    def add_open_item(self, kind: str, text: str, source: str = "", key: str | None = None) -> dict | None:
        """An unexplained observation, a diagnosed gap or a contradiction worth explaining. Deduplicated by `key`
        against EVERY item, open or closed (a closed item is re-opened only when the evidence behind it changes,
        which changes the key), and by text against the open items."""
        if key is not None and any(it.get("key") == key for it in self.open_items.values()):
            return None
        norm = " ".join(str(text).lower().split())[:200]
        for it in self.open_items.values():
            if it["status"] == "open" and " ".join(it["text"].lower().split())[:200] == norm:
                return None
        it = {"id": _id("q"), "kind": str(kind), "text": str(text)[:600], "source": str(source), "status": "open",
              "round": self.round, "closed_by": "", "key": key}
        self.open_items[it["id"]] = it
        return it

    def close_open_item(self, qid: str, by: str) -> bool:
        if qid in self.open_items:
            self.open_items[qid].update(status="closed", closed_by=str(by)[:300], closed_round=self.round)
            return True
        return False

    def add_lesson(self, kind: str, text: str, node: str | None = None) -> None:
        self.lessons.append(Lesson(id=_id("l"), kind=kind if kind in LESSON_KINDS else "other", text=str(text),
                                   node=node, round=self.round))

    def stagnating(self, rounds: int = 2) -> bool:
        b = [x for x in self.best_by_round if x is not None]
        return len(b) > rounds and max(b[-rounds:]) <= max(b[:-rounds])

    # ---- sessions in flight ----
    def start_session(self, kind: str, **body) -> dict:
        rec = {"sid": uuid.uuid4().hex[:10], "kind": kind, "round": self.round, "rid": self.rid, "t": time.time(),
               **body}
        with self.lock:
            self.inflight.append(rec)
            self._save()
        return rec

    def end_session(self, sid: str) -> None:
        with self.lock:
            self.inflight = [s for s in self.inflight if s.get("sid") != sid]
            self._save()
