"""Which node to build on next.

Flat PUCT over the nodes a move may build on, as in Google Research ERA `implementation/futs.py` (Apache-2.0):
rank-normalize the scores, add an exploration bonus c * (1/N) * sqrt(total visits) / (1 + node visits), pick the
max. Visits are back-propagated to ancestors when a child is added (state.Lab.add_node), so a branch that has been
expanded a lot loses priority and good-but-unexplored nodes get their turn. The champion is always offered first.

Only validated nodes are offered: the champion, moves the judge accepted, simplifications, and the seed. An
uncredited, harmful, specialist or no-gain node's changes never beat the fakes or the champion, and a child built on
it would carry them into a promotion without facing that test.
"""
from __future__ import annotations

import math

from .state import Lab, Node

ELIGIBLE = ("accepted", "simplified", "seed")


def eligible(lab: Lab) -> list[Node]:
    return [n for n in lab.scored() if n.id == lab.champion or n.outcome in ELIGIBLE]


def puct(lab: Lab, c_puct: float = 1.0) -> list[tuple[float, Node]]:
    nodes = eligible(lab)
    if not nodes:
        return []
    ranked = sorted(nodes, key=lambda n: n.score)
    rank = {n.id: (i / (len(ranked) - 1) if len(ranked) > 1 else 0.5) for i, n in enumerate(ranked)}
    total = sum(n.visits for n in nodes)
    prior = 1 / len(nodes)
    return sorted(((rank[n.id] + c_puct * prior * math.sqrt(total) / (1 + n.visits), n) for n in nodes),
                  key=lambda x: -x[0])


def suggest_parents(lab: Lab, k: int = 3) -> list[Node]:
    """The champion plus the top PUCT nodes among the eligible ones, deduplicated: the scientist chooses among them
    and says why."""
    out = [lab.nodes[lab.champion]] if lab.champion in lab.nodes else []
    for _, n in puct(lab):
        if n.id not in {m.id for m in out}:
            out.append(n)
        if len(out) >= k:
            break
    return out
