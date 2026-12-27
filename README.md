# Polynomial-space verification of epistemic gossip protocols with arbitrary goals

[Paper (PDF)](paper/main.pdf)

Zenodo: [doi:10.5281/zenodo.24734867](https://doi.org/10.5281/zenodo.24734867) (all versions).

Yitzchak Shmalo

In an epistemic gossip protocol, agents who each start with one secret make private calls in which the two callers
exchange everything they know, and each agent decides whether to call by consulting its own knowledge. Apt and
Wojtczak asked for the complexity of deciding whether every terminal run of a given protocol satisfies a given
epistemic formula (Problem 9 of "Open problems in a logic of gossips", TARK 2019). We prove that in the private call
model, with knowledge evaluated over all call histories, this problem is PSPACE-complete when the agents, the protocol
and the formula are part of the input. Hardness holds already for the protocol with no rules and for formulas that use
the knowledge of two agents. The upper bound uses a form of the three-call contraction of van Ditmarsch, van der Hoek
and Kuijer that never deletes a call of the agent whose knowledge is evaluated. The lower bound encodes quantified
Boolean formulas, with two observers choosing the values of the variables in turn.

Contents

- `paper/main.tex`, `paper/main.pdf`: the paper.
- `code/explore.py`: an exact evaluator of the epistemic language by finite automata, with no bound on the length of
  histories, and the small-case checks of the section on computer checks (contraction, pruning, the extension lemma,
  quantified formulas with one and two variables, the size of the translation). It writes `code/checks.json`.
- `code/audit.py`: recomputes the reachable situations with sets and compares the normalized execution graph with an
  execution graph built from the exact automata on seven protocols. It imports `explore.py` and writes
  `code/audit.json`.

The scripts need Python 3 and nothing else. Run them from the `code` folder: `python explore.py`, then
`python audit.py`. These checks are not part of any proof.
