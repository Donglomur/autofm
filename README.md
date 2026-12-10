# autoFM

**An Agentic Harness for Building Foundation Models from Pretrained Parts**

autoFM is a research harness in which an AI scientist assembles new foundation models. It does not train them
from scratch. The model is a machine: an explicit blueprint of parts wired as a graph, starting from a seed. Each
round the scientist studies where the machine fails on the tasks of its benchmark, forms a hypothesis,
and makes one deliberate move anywhere in the graph (improve, replace, add, insert, remove or rewire a part), taking
parts (layers, neuron communities, circuits) from pretrained models of any field, connecting them, editing them,
writing what is missing. An independent judge keeps a move only if the machine gets better on the benchmark's
panel, no task breaks, and the new parts beat fake weights in their place. Any benchmark can be onboarded.

The bet: trained models are compressed knowledge of one shared reality, so the computation a new domain needs has
often already been learned somewhere else, filed under the wrong field.

- How it works: [DESIGN.md](DESIGN.md)
- The scientist's charter (what the agent is told): [autofm/SCIENTIST.md](autofm/SCIENTIST.md)

## Use

autoFM ships no benchmarks. You bring your own: the scientist onboards it into `tasks/<name>/` on your machine
(an adapter, a seed machine), and the harness seals its held-out and test splits under `~/.autofm/` where no agent
can read them.

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e .
.venv/bin/python -m autofm onboard --domain <name> --brief "<the benchmark, and where to get it>"
.venv/bin/python -m autofm verify --domain <name>                  # the harness's checks on the new domain
.venv/bin/python -m autofm run --domain <name> --rounds 3          # the scientist's research rounds
.venv/bin/python -m autofm status --domain <name>                  # the machine and the state of the science
.venv/bin/python -m autofm milestone --domain <name>               # the champion on every task and the sealed test
.venv/bin/python -m autofm evolve --domains <name> --hours 8       # harness engineers improve the harness alongside
```

Other commands: `domains` (list onboarded domains), `check --domain <name> --machine <dir>` (validate and time a
machine), `assay` (the scientist's quick measurement), `issues` (what the scientist reported about its tools),
`cycle` (lab rounds in every domain, then one harness-evolution cycle).

The scientist is Codex (`gpt-6-astra`, ultra reasoning) through the Codex CLI and your ChatGPT login.

Requirements: macOS (the judge's sandbox and memory guard use macOS system calls), Python 3.12, and the Codex CLI.

## Glossary

| Term | Meaning |
|---|---|
| domain | one benchmark, plugged in through an adapter in `tasks/<domain>/task.py` |
| machine | the model being built: a folder with a blueprint and its parts |
| part | one piece of the machine: a reader, a block or a head |
| reader | the part that turns raw examples into the stream |
| stream | the shared vectors every part reads and writes; its width is fixed per machine |
| lane | a slice of a wider stream reserved for one part's output |
| block | a part between reader and head, often a piece cut from a pretrained model |
| head | the part that turns the stream into each task's prediction |
| donor | a pretrained model a part's weights come from, pinned to a revision |
| borrowed / edited / written | weights equal to a donor's / a donor's plus closed-form changes / computed in closed form |
| recipe | a closed-form rule that computes a part's weights from training rows; the judge reruns it in every test |
| junction, connector | closed-form maps that carry the stream into a donor piece's own space and back |
| move | one change to the machine: improve, replace, add, insert, remove or rewire a part |
| champion | the best machine so far; every move is judged against it |
| fakes | the same machine with a move's new weights replaced by random or shuffled ones; a move must beat them |
| panel | the subset of tasks used to judge moves |
| assay | a quick measurement the scientist can request while building |
| judge | the referee's decision on a move, on rows the scientist never sees |
| milestone | the champion scored on every task and on the sealed test |
| sealed | data no agent can read: the test split and the judge's held-out rows |
| scientist | the AI agent that forms hypotheses and builds moves |
| engineers, auditor | agents that improve the harness itself, and a reviewer of their changes |
