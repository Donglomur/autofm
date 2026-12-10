# autoFM design

What the scientist is told is in [autofm/SCIENTIST.md](autofm/SCIENTIST.md); each module's docstring states its
own contract. This page is the map.

## The loop is the scientific method

```
Observe ──► Question ──► Hypothesize ──► Predict ──► Experiment ──► Analyze ──► Conclude
   ▲         (diagnose:   (claims about   (locked      (extract and   (the judge:   (promote; record
   │          the need)    the world)      forecasts)   merge)         fakes,        verdicts, beliefs,
   │                                                                   breadth)      lessons)
   └──────────── falsification tests, open items, the pool of drafted candidates ◄──────────┘
```

## Any domain

A domain is any benchmark, onboarded by the scientist (`autofm onboard --domain <name> --brief "..."`): it writes the
adapter `tasks/<name>/task.py` (contract in `autofm/tasks.py`: tasks, load, load_sealed, metric, KIND, PANEL) and a
format-2 seed machine; the harness seals the test split under `~/.autofm/sealed` and keeps the judge's held-out rows
under `~/.autofm/heldout`, both unreadable to every agent. Nothing else in the harness is domain-specific.

## The machine (`autofm/machine.py`, format 2)

One model, a single shared stream: a reader turns raw examples into the stream, blocks read and write it back
(borrowed pieces through junctions and connectors, optionally on a lane of a wider stream), and a head (a recipe)
predicts every task. Weights are borrowed (equal to a declared donor checkpoint), edited (closed-form deltas) or
written (closed-form recipes the judge re-derives in every arm). Nothing is trained. The machine changes one judged
MOVE at a time: improve, replace, add, insert, remove, rewire.

## A round (`autofm/loop.py`)

| Phase | Who | What |
|---|---|---|
| pin | harness | the round runs on a pristine copy of the harness at the live HEAD (`autofm/pinning.py`); changes wait for the next round |
| understand (once) | scientist | the domain from its sources: `understanding.md` |
| draft | scientist | beliefs, observations, lessons, hypotheses, open items; a pool of extract and merge candidates with locked forecasts |
| select | scientist, separate session | falsify, screen, compare pairwise; at least one experiment runs (a second ask, then the top comparison winner) |
| extract and merge | scientist, parallel sessions | find, localize, cut, verify, register parts; build each merge move in a copy of its parent |
| judge | referee | each merge as soon as its build ends; one debug session for a crash |
| settle | harness | promote the best accepted move; accepted moves left out return to the pool as combination candidates |
| after the round | harness | canary and held-out-copy scans, per-row reports sealed, large arrays removed |

Around the rounds: an assay broker thread serves the scientist's bench measurements (the tool server cannot read
held-out rows), interrupted sessions are resumed, and a free-disk floor and workspace quotas stop sessions before the
disk fills.

## One measurement, three sizes (`autofm/judge.py`, rows in `autofm/tasks.py`)

| Size | Rows | Arms | Used for |
|---|---|---|---|
| assay | PANEL tasks, dev half A | candidate, its new knowledge faked, champion | the scientist's bench, through the lab's broker |
| judge | PANEL tasks, dev half B (never seen by assays) | machine, its new knowledge faked two ways, champion | deciding a move |
| milestone | every task, all dev rows, plus the sealed test | the champion | every 3 promotions and at the end of a run; a check, not a gate |

A move is accepted if the panel mean beats the champion it was planned against by more than 2 SE, the gain survives
dropping the most-improved task, no task drops by more than 3 SE, and the knowledge it brings beats fakes by more
than 2 SE (a move that only re-derives recipes brings none and is decided on gain, breadth and harm). A removal is
accepted if no worse and nothing breaks.

## Custody and sealing

| Protection | Where |
|---|---|
| Agents read nothing under `~/.autofm` (Codex permission profile for shells, seatbelt profile for the tool server), proven by a canary before every run | `autofm/scientist.py`, `autofm/sandbox.py` |
| Judge workers run candidate code sandboxed and never see the labels of the rows they predict | `autofm/judge.py`, `autofm/judge_worker.py` |
| A move's machine is frozen (no links, hashed, read-only, re-verified at every reuse) before it is judged | `autofm/custody.py` |
| Judge logs and per-row reports live in `~/.autofm/results/<domain>`; the lab folder holds aggregates only | `autofm/custody.py` |
| Machines and the workspace are scanned for copies of held-out inputs; readable copies elsewhere are denied to the scientist | `autofm/custody.py`, `autofm/loop.py` |
| The no-training scan covers build scripts and the Python every build session executed | `autofm/custody.py`, `autofm/judge.py` |
| The referee's lab side (snapshot, judge inputs, promotion) is outside the harness engineers' editable files | `autofm/evolve.py` EDITABLE |

## Where each mechanism comes from (read in the source code, Dec 8 2026)

| Mechanism | Source | Where here |
|---|---|---|
| Champion = the thing you advance; keep advances, discard resets | karpathy/autoresearch `program.md` | `state.Lab.promote`, children copy the parent's frozen machine |
| Every experiment is a node with ancestry; visits back-propagate; parent choice by flat PUCT over rank-normalized scores | google-research/era `implementation/futs.py` | `state.Lab.add_node`, `select.py` (validated nodes only) |
| Keep every result, failures included; staged evaluation (small before full) | jennyzzt/dgm `DGM_outer.py` | all nodes kept; assay before judge before milestone |
| Hypotheses pending / tested / shelved / refuted; refinement = sibling with parent; observations with per-hypothesis verdicts; stagnation rule | stanford-oval/sheldon `methods/sheldon/state.py`, `loop.py` | `state.py`, `view()` |
| Debug operator for crashed nodes | facebookresearch/aira-dojo journal + operators | one debug session per crashed node |
| Sequential falsification with e-values | Huang et al. 2025; Vovk and Wang 2021 | `falsify.py` |
| Bind the verdict to the exact evaluated artifact | code study of aira-dojo / MLEvolve | `custody.snapshot`, `Node.artifact_hash` |

## Harness evolution (`autofm/evolve.py`)

Harness engineers (separate agent sessions) improve the editable files from the lab's raw logs; an auditor reviews
each change; engineers cannot change any file the judge imports; changes are kept or reverted on the lab rounds that
ran on them. Rounds are paired by their id (`rid`), each with its own `round_end`.

## Not built yet (stated, not hidden)

- The swap test for "the scientist got better" (frozen early vs late scientist on fresh tasks, same budget).
- Readouts beyond classification and regression (per-position labels, generation, retrieval).
- Remote compute.
- A public benchmark's held-out labels are on the internet: sealing by path and scanning for copies cannot stop a
  part that carries them in another form. Headline claims need a held-out split that is not public.
