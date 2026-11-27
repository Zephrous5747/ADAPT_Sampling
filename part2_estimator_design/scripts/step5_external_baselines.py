#!/usr/bin/env python3
"""Step 5: the external baselines run the way Part II's own methods run.

Fixed state, sampled measurement outcomes, variances estimated from the shots (no
exact variance in any row except ``M1 static``, which is handed the exact gap and the
exact variances as in Part I).  Configurations:

* ``M1 static``: one allocation for the whole pool at radius ``gap / 2``, one draw;
* ``M1 seq``: shared groups, uniform precision for every gradient, shrinking radius,
  elimination switched off (``LearnedM3(elimination="off")``): the sequential,
  non-oracle form of all-gradient estimation, with II-0's rule and estimated radii;
* ``M2 ...``: independent best-arm identification (:class:`baselines.IndependentBAI`):
  ``marginal`` is Successive Elimination on ``|g|`` as in Huang and Izmaylov's
  formulation, ``pairwise``/``safe`` are the rules of II-0 on independent estimates;
* ``Ikh ...``: the shot-reuse baseline of Ikhtiarudin et al. (:mod:`reuse`): all-gradient
  estimation (no elimination) in which every Pauli measured by the energy contexts of the
  last VQE evaluation is read from them, those shots being free; ``FC`` or ``QWC`` groups.
  ``... no reuse`` rows are the same grouping without the free data;
* ``II-0 + reuse`` and ``II-A data + reuse``: Part II's methods given the same free data
  (on the same library, so II-A may split coefficients between energy and parent contexts).

The rows named ``... bound start`` use the a-priori starting radius, i.e. no exact
quantity enters the run.  II-0 and II-A rows to compare with are written by
``step4_learned_designs.py`` (``II-0 estimated``, ``II-A data``, ``II-0 safe, bound
start``, ``II-A data, safe``) into the same trial directories.

Example::

    OMP_NUM_THREADS=1 python scripts/step5_external_baselines.py --cases H4_square_eq_side1p0_CISD \\
        --trials 200 --workers 12
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import part1_bridge  # noqa: E402,F401
from baselines import IndependentBAI, IndependentConfig, IndependentContexts, StaticM1  # noqa: E402
from design import DesignSet, build_fragment_problems  # noqa: E402
from learning import LearnedM3, LearningConfig  # noqa: E402
from merge_trials import merge_case  # noqa: E402
from online import summarise  # noqa: E402
from outputs import run_record, write_json  # noqa: E402
from parallel import (  # noqa: E402
    Checkpoint,
    completed_trials,
    parse_shard,
    run_trials,
    trial_path,
    write_trials,
)
from contexts import block_commuting_groups, build_context_library, contiguous_blocks  # noqa: E402
from noise import NoisyMoments  # noqa: E402
from pivot import describe as describe_pivot  # noqa: E402
from pivot import apply_merged_home, merged_fragment_problems, pivot_fragment_problems, pivot_library  # noqa: E402
from reuse import ReuseLibrary, ReuseSpec, hamiltonian_terms, reuse_fragment_problems  # noqa: E402
from sampler import OracleMoments  # noqa: E402
from states import hartree_fock_state  # noqa: E402  (Part I)
from step4_learned_designs import setup  # noqa: E402


Reuse = ReuseSpec

# Noisy measurement circuits (``--gate-error``, ``--readout-error``): a depolarising error after every CZ and readout flips.
NOISE = {"two_qubit": 0.0, "readout": 0.0}


def moments_for(library, state):
    """Oracle moments of the (possibly noisy) measurement circuits of a library."""
    if NOISE["two_qubit"] or NOISE["readout"]:
        return NoisyMoments(library, state, NOISE["two_qubit"], NOISE["readout"])
    return OracleMoments(library, state)


@dataclasses.dataclass(frozen=True)
class PivotSpec:
    """A method on the pivot contexts of Anastasiou et al. (:mod:`pivot`): ``(Hamiltonian term, class)``.

    ``learning`` is ``"static"`` (M1 static: one allocation, one draw) or a :class:`LearningConfig`
    (sequential M1 with elimination off, or shared elimination), run with every gradient read from
    the pivot contexts its Paulis came from.  ``classes``: ``"auto"`` (the ``2N`` anchored classes
    of the qubit-type pools, first-fit for UCCSD) or ``"firstfit"`` (commuting classes of the pool
    strings by first-fit insertion, which needs fewer classes than the anchored ones).
    """

    learning: object
    classes: str = "auto"
    assign: str = "split"  # "split": the published scheme; "merged": one pivot context per product (stronger)


@dataclasses.dataclass(frozen=True)
class BlockSpec:
    """A method on block-wise commuting contexts (:func:`contexts.block_commuting_groups`).

    ``size`` qubits per block: 1 is qubit-wise commutation (product measurements, no entangling
    gates), 2 and 4 cap the CZ gates of every circuit at ``n/2`` and ``3n/2`` by construction, and
    ``n`` is Part I's fully commuting grouping.  ``learning`` as in :class:`PivotSpec`.
    """

    learning: object
    size: int


@dataclasses.dataclass(frozen=True)
class StaticSpec:
    """M1 static with a chosen confidence factor (``"selection"``: the less conservative z of :func:`part1_bridge.confidence_z`)."""

    confidence: str = "bonferroni"


M1_SEQ = LearningConfig(level="II-0", prior="none", nu=0.0, elimination="off")
II_0 = LearningConfig(level="II-0", prior="none", nu=0.0)
II_A = LearningConfig(prior="none", nu=0.0)
# The sign-aware family: the pairwise rule's plug-in signs can eliminate the best arm while a gradient is near zero (Sec. Q3), and the
# free data of the reuse rows made that happen in 7.5% of LiH trials; these rows use the rule that is safe on the good event.
II_0_SAFE = LearningConfig(level="II-0", prior="none", nu=0.0, rule="safe", radius_min_shots=50)
II_A_SAFE = LearningConfig(prior="none", nu=0.0, rule="safe", radius_min_shots=50)
M1_SEQ_SAFE = LearningConfig(level="II-0", prior="none", nu=0.0, rule="safe", radius_min_shots=50, elimination="off")

CONFIGS = {
    # Part II's own methods, so that a run on another pool (``<case>@<pool>``) is self-contained.
    "II-0 estimated": II_0,
    "II-A data": II_A,
    "M1 static": "static",
    "M1 seq": M1_SEQ,
    "M1 seq, safe, bound start": LearningConfig(level="II-0", prior="none", nu=0.0, rule="safe", start="bound",
                                                radius_min_shots=50, elimination="off"),
    "M2 marginal": IndependentConfig(rule="marginal", start="oracle"),
    "M2 pairwise": IndependentConfig(rule="pairwise", start="oracle"),
    "M2 safe": IndependentConfig(rule="safe", start="oracle"),
    "M2 safe, bound start": IndependentConfig(rule="safe", start="bound"),
    "M2 marginal, bound start": IndependentConfig(rule="marginal", start="bound"),
    # Huang and Izmaylov's fragmentation: qubit-wise commuting groups of each commutator (sorted insertion)
    "M2 QWC marginal": IndependentConfig(rule="marginal", start="oracle", grouping="qwc"),
    "M2 QWC pairwise": IndependentConfig(rule="pairwise", start="oracle", grouping="qwc"),
    "M2 QWC safe": IndependentConfig(rule="safe", start="oracle", grouping="qwc"),
    "Ikh reuse, FC": Reuse(M1_SEQ, "fc"),
    "Ikh reuse, QWC": Reuse(M1_SEQ, "qwc"),
    "Ikh no reuse, QWC": Reuse(M1_SEQ, "qwc", free_data=False),
    "II-0 + reuse, FC": Reuse(II_0, "fc"),
    "II-A data + reuse, FC": Reuse(II_A, "fc"),
    # sign-aware family (oracle start)
    "II-A data, safe": II_A_SAFE,
    "M1 seq, safe": M1_SEQ_SAFE,
    "Ikh reuse, FC, safe": Reuse(M1_SEQ_SAFE, "fc"),
    "II-0 safe + reuse, FC": Reuse(II_0_SAFE, "fc"),
    "II-A data, safe + reuse, FC": Reuse(II_A_SAFE, "fc"),
    # II-A starting from the home design, free data available as extra coordinates (the splitting decides)
    "II-A data + reuse (home), FC": Reuse(II_A, "fc", True, "home"),
    "II-A data, safe + reuse (home), FC": Reuse(II_A_SAFE, "fc", True, "home"),
    "II-A data, safe, FC library, no data": Reuse(II_A_SAFE, "fc", False, "home"),
    # pivot-based grouping (Anastasiou et al.), every gradient read from the contexts of its own pivots
    "Pivot M1 static": PivotSpec("static"),
    "Pivot M1 seq": PivotSpec(M1_SEQ),
    "Pivot II-0": PivotSpec(II_0),
    "Pivot II-A": PivotSpec(II_A),  # the learned splitting on the published pivot contexts (the home design is the published one)
    "Pivot M1 seq, safe": PivotSpec(M1_SEQ_SAFE),
    "Pivot II-0, safe": PivotSpec(II_0_SAFE),
    "Pivot II-A, safe": PivotSpec(II_A_SAFE),
    "Pivot M1 static, first-fit classes": PivotSpec("static", "firstfit"),
    "Pivot M1 seq, first-fit classes": PivotSpec(M1_SEQ, "firstfit"),
    # each product read from one pivot context (greedy set cover): stronger than the published scheme
    "Pivot merged M1 static": PivotSpec("static", "auto", "merged"),
    "Pivot merged M1 seq": PivotSpec(M1_SEQ, "auto", "merged"),
    "Pivot merged II-0": PivotSpec(II_0, "auto", "merged"),
    # the learned splitting restricted to the pivot contexts: our estimators on the baseline's own circuits
    "Pivot merged II-A": PivotSpec(II_A, "auto", "merged"),
    "Pivot merged II-A, safe": PivotSpec(II_A_SAFE, "auto", "merged"),
    "Pivot merged II-0, safe": PivotSpec(II_0_SAFE, "auto", "merged"),
    "Pivot merged M1 static, first-fit classes": PivotSpec("static", "firstfit", "merged"),
    "Pivot merged M1 seq, first-fit classes": PivotSpec(M1_SEQ, "firstfit", "merged"),
}
# block-wise commuting contexts: the shots-against-circuit-depth frontier (size 1: QWC, no entangling gates)
for _size in (1, 2, 4):
    CONFIGS.update({
        f"M1 static, blocks={_size}": BlockSpec("static", _size),
        f"M1 seq, blocks={_size}": BlockSpec(M1_SEQ, _size),
        f"II-0, blocks={_size}": BlockSpec(II_0, _size),
        f"II-A data, blocks={_size}": BlockSpec(II_A, _size),
        f"M1 seq, safe, blocks={_size}": BlockSpec(M1_SEQ_SAFE, _size),
        f"II-0, safe, blocks={_size}": BlockSpec(II_0_SAFE, _size),
        f"II-A data, safe, blocks={_size}": BlockSpec(II_A_SAFE, _size),
    })
# the radius rule: every method with the less conservative confidence factor z = z_{delta/2} / sqrt(2) of Part I, to see whether
# any ranking depends on the Bonferroni convention (the costs fall by about (z_B / z_sel)^2, 3-5x, and so does the share of correct selections)
SEL = "selection"
CONFIGS.update({
    "M1 static, selection z": StaticSpec(SEL),
    "M1 seq, selection z": dataclasses.replace(M1_SEQ, confidence=SEL),
    "II-0, selection z": dataclasses.replace(II_0, confidence=SEL),
    "II-A data, selection z": dataclasses.replace(II_A, confidence=SEL),
    "M1 seq, safe, selection z": dataclasses.replace(M1_SEQ_SAFE, confidence=SEL),
    "II-0, safe, selection z": dataclasses.replace(II_0_SAFE, confidence=SEL),
    "II-A data, safe, selection z": dataclasses.replace(II_A_SAFE, confidence=SEL),
    "M2 pairwise, selection z": IndependentConfig(rule="pairwise", start="oracle", confidence=SEL),
    "M2 marginal, selection z": IndependentConfig(rule="marginal", start="oracle", confidence=SEL),
    "M2 safe, selection z": IndependentConfig(rule="safe", start="oracle", confidence=SEL),
})
# The headline rows without any oracle input (referee points on the oracle start and on the rule): the sign-aware family
# with the a priori starting radius (the bound on max|g|), its anytime version (a union bound over the rounds, so that the
# guarantee covers the whole run), and the thresholds that were fixed without a test (shots below which a fold's covariance
# is replaced by the bound k I, and the growth of the shots between refits).
II_0_SAFE_B = dataclasses.replace(II_0_SAFE, start="bound")
II_A_SAFE_B = dataclasses.replace(II_A_SAFE, start="bound")
M1_SEQ_SAFE_B = dataclasses.replace(M1_SEQ_SAFE, start="bound")
REFEREE = {
    "II-A data, safe, bound start": II_A_SAFE_B,
    "II-0, safe, bound start": II_0_SAFE_B,  # same method as step 4's "II-0 safe, bound start" (used for the rho sweeps)
    "Ikh reuse, FC, safe, bound start": Reuse(M1_SEQ_SAFE_B, "fc"),
    "II-0 safe + reuse, FC, bound start": Reuse(II_0_SAFE_B, "fc"),
    "II-A data, safe + reuse, FC, bound start": Reuse(II_A_SAFE_B, "fc"),
    "II-0, safe, bound start, anytime": dataclasses.replace(II_0_SAFE_B, anytime=True),
    "II-A data, safe, bound start, anytime": dataclasses.replace(II_A_SAFE_B, anytime=True),
    "M1 seq, safe, bound start, anytime": dataclasses.replace(M1_SEQ_SAFE_B, anytime=True),
    "M2 safe, bound start, anytime": IndependentConfig(rule="safe", start="bound", anytime=True),
}
for _n in (20, 100, 200):
    REFEREE[f"II-0, safe, bound start, min shots={_n}"] = dataclasses.replace(II_0_SAFE_B, radius_min_shots=_n, min_fold_shots=_n)
    REFEREE[f"II-A data, safe, bound start, min shots={_n}"] = dataclasses.replace(II_A_SAFE_B, radius_min_shots=_n, min_fold_shots=_n)
for _g in (1.25, 2.0, 3.0):
    REFEREE[f"II-A data, safe, bound start, refit factor={_g:g}"] = dataclasses.replace(II_A_SAFE_B, refit_growth=_g)
# Why do the intervals miss on the late, small-gap states?  Higher minimum shots (a small-sample variance bound) and the diagnostic
# fields miss_* of the trial files (src/learning.py, LearningConfig.diagnose): the standardised error against the true sd of the estimator,
# the ratio of estimated to true sd, the shots in the thinnest context, zero-sd intervals.
for _n in (50, 100, 200, 400, 1000):
    REFEREE[f"II-A data, safe, bound start, min shots={_n}, diagnose"] = dataclasses.replace(
        II_A_SAFE_B, radius_min_shots=_n, min_fold_shots=_n, diagnose=True)
for _n in (50, 200, 1000):
    REFEREE[f"II-0, safe, bound start, min shots={_n}, diagnose"] = dataclasses.replace(
        II_0_SAFE_B, radius_min_shots=_n, min_fold_shots=_n, diagnose=True)
    REFEREE[f"II-A data, safe, bound start, anytime, min shots={_n}, diagnose"] = dataclasses.replace(
        II_A_SAFE_B, radius_min_shots=_n, min_fold_shots=_n, anytime=True, diagnose=True)
    REFEREE[f"II-0, safe, bound start, anytime, min shots={_n}, diagnose"] = dataclasses.replace(
        II_0_SAFE_B, radius_min_shots=_n, min_fold_shots=_n, anytime=True, diagnose=True)
# The headline in one safe setting (2026-10-19): II-0 with the same raised minimum as II-A, so the comparison at n_min = 400 is matched.
REFEREE["II-0, safe, bound start, min shots=400, diagnose"] = dataclasses.replace(
    II_0_SAFE_B, radius_min_shots=400, min_fold_shots=400, diagnose=True)
# ... and the published baselines under the same rule (their default threshold is also 50 shots: LearningConfig.radius_min_shots,
# IndependentConfig.min_shots below which the Popoviciu bound replaces the sample sd).
_M1_SEQ_400 = dataclasses.replace(M1_SEQ_SAFE_B, radius_min_shots=400, min_fold_shots=400)
REFEREE["M1 seq, safe, bound start, min shots=400"] = _M1_SEQ_400
REFEREE["M2 safe, bound start, min shots=400"] = IndependentConfig(rule="safe", start="bound", min_shots=400)
REFEREE["M2 marginal, bound start, min shots=400"] = IndependentConfig(rule="marginal", start="bound", min_shots=400)
REFEREE["Ikh reuse, FC, safe, bound start, min shots=400"] = Reuse(_M1_SEQ_400, "fc")
# Critique round (2026-10-27): (Q14) cross-fitting ablation at the headline minimum, (Q15) the radius shrink factor gamma, (II-A with reuse at 400 shots).
_II_A_400 = dataclasses.replace(II_A_SAFE_B, radius_min_shots=400, min_fold_shots=400)
REFEREE["II-A data, safe, bound start, min shots=400, no crossfit"] = dataclasses.replace(_II_A_400, crossfit=False)
REFEREE["II-A data, safe, bound start, min shots=400, diagnose, no crossfit"] = dataclasses.replace(_II_A_400, crossfit=False, diagnose=True)
for _g in (0.8, 0.95):
    REFEREE[f"II-A data, safe, bound start, min shots=400, gamma={_g:g}"] = dataclasses.replace(_II_A_400, shrink=_g)
    REFEREE[f"II-0, safe, bound start, min shots=400, gamma={_g:g}"] = dataclasses.replace(
        II_0_SAFE_B, radius_min_shots=400, min_fold_shots=400, shrink=_g)
    REFEREE[f"M2 safe, bound start, min shots=400, gamma={_g:g}"] = IndependentConfig(rule="safe", start="bound", min_shots=400, shrink=_g)
REFEREE["II-A data, safe + reuse, FC, bound start, min shots=400"] = Reuse(_II_A_400, "fc")
REFEREE["II-0 safe + reuse, FC, bound start, min shots=400"] = Reuse(dataclasses.replace(II_0_SAFE_B, radius_min_shots=400, min_fold_shots=400), "fc")
# Critique round 2 (2026-10-28): (Q6) the first radius scaled up from the a priori bound; (Q7) the same runs as the headline, a new label so that the columns
# circuit_batches and contexts_max_round (contexts that receive shots in a round) are written to fresh files.
for _s in (2, 5, 20):
    REFEREE[f"II-A data, safe, bound start, min shots=400, R0 x{_s}"] = dataclasses.replace(_II_A_400, start_scale=float(_s))
    REFEREE[f"II-0, safe, bound start, min shots=400, R0 x{_s}"] = dataclasses.replace(II_0_SAFE_B, radius_min_shots=400, min_fold_shots=400, start_scale=float(_s))
    REFEREE[f"M2 safe, bound start, min shots=400, R0 x{_s}"] = IndependentConfig(rule="safe", start="bound", min_shots=400, start_scale=float(_s))
REFEREE["II-A data, safe, bound start, min shots=400, circuits"] = _II_A_400
REFEREE["II-0, safe, bound start, min shots=400, circuits"] = dataclasses.replace(II_0_SAFE_B, radius_min_shots=400, min_fold_shots=400)
REFEREE["M1 seq, safe, bound start, min shots=400, circuits"] = _M1_SEQ_400
REFEREE["M2 safe, bound start, min shots=400, circuits"] = IndependentConfig(rule="safe", start="bound", min_shots=400)
CONFIGS.update(REFEREE)

# Classical priors for the design (note "Classical priors for measurement design in ADAPT-VQE", Sec. 7.1).  The classical state is the
# sparse approximation of the ansatz (K = m + 1 determinants, src/classical_prior.py) mixed with the maximally mixed state (eps), or, as
# comparators, the HF determinant or the true state.  The prior enters as pseudo-outcomes of strength tau (``nu``) on the raw moments
# (LearningConfig.prior_update="moments"); min_fold_shots = 0 lets a context enter a design before it holds shots.  Two variants:
#   CPD  (design only, the note's rule): the radii and the planning of the shots see the measured data alone, so the prior only changes
#        the coefficients.  Sign-aware family, a priori start, minimum 400 shots: the headline setting of the draft, to be compared with
#        its II-0 / II-A rows at min shots=400.  The allocation-only arm (ii) of the note cannot exist here: planning must see what the
#        radii see (learning.py), so a prior that steered only the shots would starve the contexts it calls quiet.
#   CPB  (design and radii): the radii and the planning see the design covariance, the prior updated by the data, as in the draft's covariance
#        shrinkage; sign-aware family, a priori start, the default minimum of 50 shots.  Not a certified interval (the note says so), so
#        the share of correct selections is part of the result.  Arms (ii) to (iv) of the note; compare with the draft's II-0 / II-A at 50.
_CPD = dict(rule="safe", start="bound", radius_min_shots=400, min_fold_shots=0, diagnose=True, prior_update="moments", prior_radii="data")
_CPB = dict(rule="safe", start="bound", radius_min_shots=50, min_fold_shots=0, diagnose=True, prior_update="moments", prior_radii="design")
INF = float("inf")


def _cp(family, level, prior, nu, eps):
    return LearningConfig(level=level, prior=prior, nu=nu, prior_eps=eps, **family)


CLASSICAL_PRIOR = {
    "CPD split, sparse static": _cp(_CPD, "II-A", "sparse", INF, 0.1),
    "CPD split, sparse tau=100": _cp(_CPD, "II-A", "sparse", 100.0, 0.1),
    "CPD split, sparse tau=1000": _cp(_CPD, "II-A", "sparse", 1000.0, 0.1),
    "CPD split, sparse tau=100, eps=0.01": _cp(_CPD, "II-A", "sparse", 100.0, 0.01),
    "CPD split, HF tau=100": _cp(_CPD, "II-A", "hf", 100.0, 0.1),
    "CPD split, true state static": _cp(_CPD, "II-A", "oracle", INF, 0.0),
    "CPD split, true state tau=100": _cp(_CPD, "II-A", "oracle", 100.0, 0.0),
    "CPB alloc, sparse tau=100": _cp(_CPB, "II-0", "sparse", 100.0, 0.1),
    "CPB split, sparse tau=100": _cp(_CPB, "II-A", "sparse", 100.0, 0.1),
    "CPB split, sparse tau=1000": _cp(_CPB, "II-A", "sparse", 1000.0, 0.1),
    "CPB split, HF tau=100": _cp(_CPB, "II-A", "hf", 100.0, 0.1),
    "CPB split, HF nu=100 shrink": dataclasses.replace(II_A_SAFE_B, prior="hf", nu=100.0, diagnose=True),  # the draft's own covariance shrinkage
    "CPB alloc, true state tau=100": _cp(_CPB, "II-0", "oracle", 100.0, 0.0),
    "CPB split, true state tau=100": _cp(_CPB, "II-A", "oracle", 100.0, 0.0),
}
# CPF = CPD with the floor matched to the data-only headline rows: min_fold_shots = 400, so a context carries learned coefficients only
# once both folds hold 400 shots (the II-A rows at min shots=400 use exactly this).  Tests whether the CPD losses on LiH come from the
# prior recruiting contexts that must first be bought out of the radius bound (2026-11-09).
_CPF = dict(_CPD, min_fold_shots=400)
CLASSICAL_PRIOR.update({
    "CPF split, true state static": _cp(_CPF, "II-A", "oracle", INF, 0.0),
    "CPF split, true state tau=100": _cp(_CPF, "II-A", "oracle", 100.0, 0.0),
    "CPF split, sparse tau=100, eps=0.01": _cp(_CPF, "II-A", "sparse", 100.0, 0.01),
    "CPF split, sparse tau=100": _cp(_CPF, "II-A", "sparse", 100.0, 0.1),
})
# Intermediate floors (dose-response of the cost against min_fold_shots: 0 = CPD, 100, 200, 400 = CPF).  The radii keep radius_min_shots = 400.
for _f in (100, 200):
    _fam = dict(_CPD, min_fold_shots=_f)
    CLASSICAL_PRIOR.update({
        f"CPF{_f} split, true state tau=100": _cp(_fam, "II-A", "oracle", 100.0, 0.0),
        f"CPF{_f} split, sparse tau=100, eps=0.01": _cp(_fam, "II-A", "sparse", 100.0, 0.01),
        f"CPF{_f} split, sparse tau=100": _cp(_fam, "II-A", "sparse", 100.0, 0.1),
    })
# data-only rows of the draft to compare with: the headline at 400 shots (CPD) and the default at 50 (CPB)
CLASSICAL_PRIOR_REFERENCE = {
    "CPD": {"II-0": "II-0, safe, bound start, min shots=400, diagnose", "II-A": "II-A data, safe, bound start, min shots=400, diagnose"},
    "CPB": {"II-0": "II-0, safe, bound start, min shots=50, diagnose", "II-A": "II-A data, safe, bound start, min shots=50, diagnose"},
}
CONFIGS.update(CLASSICAL_PRIOR)
EXTENSIONS = (Reuse, PivotSpec, BlockSpec, StaticSpec)
DEFAULT = [n for n, c in CONFIGS.items() if not isinstance(c, EXTENSIONS) and not n.startswith("M2 QWC")
           and not n.endswith("selection z") and n not in ("II-0 estimated", "II-A data", "II-A data, safe", "M1 seq, safe")]
POOL_CONFIGS = ["II-0 estimated", "II-A data", "M1 static", "M1 seq", "M2 pairwise", "M2 marginal"]
DEFAULT = [n for n in DEFAULT if n not in REFEREE and n not in CLASSICAL_PRIOR]
REUSE_NAMES = [n for n, c in CONFIGS.items() if isinstance(c, Reuse)]
PIVOT_NAMES = [n for n, c in CONFIGS.items() if isinstance(c, PivotSpec)]
BLOCK_NAMES = [n for n, c in CONFIGS.items() if isinstance(c, BlockSpec)]


def reuse_setup(problem, case: str, grouping: str, strategy: str, energy_error: float):
    """Library with the energy contexts, the free data, and the designs on it."""
    terms = hamiltonian_terms(problem, case)
    rl = ReuseLibrary(problem, terms, strategy, grouping)
    library = rl.library
    oracle = moments_for(library, problem.evaluator.state)
    credit = rl.credit(oracle, energy_error)
    base = reuse_fragment_problems(problem, rl, oracle, credit)
    base_home = build_fragment_problems(problem, library, oracle, "II-0")  # plain home assignment
    split = build_fragment_problems(problem, library, oracle, "II-A")
    coords = [(p.coord_ctx, p.coord_pauli, dict(zip(p.pauli_ids.tolist(), p.pauli_target))) for p in split]
    prior = OracleMoments(library, hartree_fock_state(problem.n_qubits, problem.metadata["n_electrons"]))
    return {"library": library, "oracle": oracle, "prior": prior, "base": base, "base_home": base_home, "coords": coords,
            "credit": credit, "overlap": rl.overlap(problem), "energy_groups": len(rl.energy)}


def pivot_setup(problem, case: str, classes: str, assign: str = "split", splitting: bool = False):
    """Library of the pivot contexts, the oracle moments and every gradient's reading of them.

    ``assign="split"`` is the published scheme (every pivot that produces a product measures it);
    ``"merged"`` reads each product from one pivot context chosen by greedy set cover.  With
    ``splitting`` the coordinates of II-A (a product may be read from any context that measures it)
    are built as well, for the learned designs restricted to the pivot contexts.
    """
    terms = hamiltonian_terms(problem, case)
    library, structure = pivot_library(problem, terms, classes)
    if assign == "merged":
        apply_merged_home(library, structure)
    oracle = moments_for(library, problem.evaluator.state)
    make = pivot_fragment_problems if assign == "split" else merged_fragment_problems
    base = make(problem, structure, library, oracle)
    reference = build_fragment_problems(problem, library, oracle, "II-A") if splitting else base
    coords = [(p.coord_ctx, p.coord_pauli, dict(zip(p.pauli_ids.tolist(), p.pauli_target))) for p in reference]
    return {"library": library, "oracle": oracle, "base": base, "coords": coords,
            "structure": describe_pivot(structure, library)}


def block_setup(problem, size: int, splitting: bool = False, *, qwc_order: str = "weight"):
    """Block-wise commuting contexts of ``size`` qubits, the oracle moments and the designs on them."""
    blocks = contiguous_blocks(problem.n_qubits, size)
    if size == 1 and qwc_order == "linf":
        from contexts import coefficient_linf, qwc_groups

        linf_w = {lbl: float(w) for lbl, w in zip(problem.universal_support, coefficient_linf(problem, len(problem.universal_support)))}
        groups = qwc_groups(problem.universal_support, weights=linf_w)
        library = build_context_library(problem, "linf", groups=groups, blocks=blocks)
    else:
        groups = block_commuting_groups(problem.universal_support, blocks)
        library = build_context_library(problem, "canonical", groups=groups, blocks=blocks)
    oracle = moments_for(library, problem.evaluator.state)
    base = build_fragment_problems(problem, library, oracle, "II-0")
    reference = build_fragment_problems(problem, library, oracle, "II-A") if splitting else base
    coords = [(p.coord_ctx, p.coord_pauli, dict(zip(p.pauli_ids.tolist(), p.pauli_target))) for p in reference]
    cz = library.two_qubit_counts()
    return {"library": library, "oracle": oracle, "base": base, "coords": coords,
            "structure": {"classes": f"blocks={size}", "n_classes": len(blocks), "contexts": library.n_contexts,
                          "members_mean": float(np.mean([len(c.members) for c in library.contexts])),
                          "two_qubit_mean": float(cz.mean()), "two_qubit_max": int(cz.max()),
                          "bound_two_qubit": len(blocks) * size * (size - 1) // 2}}


def classical_moments(case: str, library, cache: dict):
    """Moments of the sparse classical approximation of a saved ADAPT state (the prior of the ``CP`` rows)."""
    if "classical" not in cache:
        from classical_prior import sparse_state_for_case

        started = time.perf_counter()
        state, info = sparse_state_for_case(case)
        moments = OracleMoments(library, state)
        moments.distributions_matrix()  # primed here so that forked workers do not each recompute them
        for alpha in range(library.n_contexts):
            moments.group_means(alpha)
        cache["classical"] = (moments, info)
        print(f"{case}: sparse classical state, m={info['m']} generators, K={info['K']} of {info['true_determinants']} determinants "
              f"(sector {info['sector_dimension']}), overlap with the state {info['overlap']:.4f}, weight outside {info['true_weight_outside']:.2e} "
              f"({time.perf_counter() - started:.0f}s)", flush=True)
    return cache["classical"][0]


def is_static(config) -> bool:
    return (config == "static" or isinstance(config, StaticSpec)
            or (isinstance(config, (PivotSpec, BlockSpec)) and config.learning == "static"))


def with_rho(config, rho: float):
    """The configuration stopping at a ``rho``-good selection (``rho = 0``: exact identification)."""
    if rho <= 0 or is_static(config):
        return config
    if isinstance(config, (Reuse, PivotSpec, BlockSpec)):
        return dataclasses.replace(config, learning=dataclasses.replace(config.learning, rho=rho))
    return dataclasses.replace(config, rho=rho)


def static_radius(problem, rho: float) -> float:
    return rho * float(problem.abs_gradients.max()) / 2.0 if rho > 0 else problem.top_gap() / 2.0


def build_model(name, problem, case, strategy, shared, cache, energy_error, rho=0.0):
    config = with_rho(CONFIGS[name], rho)
    library, oracle, prior, base, coords = shared
    if config == "static" or isinstance(config, StaticSpec):
        design = DesignSet(build_fragment_problems(problem, library, oracle, "II-0"), library.n_contexts)
        confidence = config.confidence if isinstance(config, StaticSpec) else "bonferroni"
        return StaticM1(problem, library, oracle, design, radius=static_radius(problem, rho), confidence=confidence)
    if isinstance(config, PivotSpec):
        splitting = isinstance(config.learning, LearningConfig) and config.learning.level != "II-0"
        key = ("pivot", config.classes, config.assign, splitting)
        if key not in cache:
            started = time.perf_counter()
            cache[key] = pivot_setup(problem, case, config.classes, config.assign, splitting)
            s = cache[key]["structure"]
            print(f"{case}: pivot library ({s['classes']} classes, {s['n_classes']} of them): {s['contexts']} contexts, "
                  f"{s['members_mean']:.1f} products each, {s['two_qubit_mean']:.1f} two-qubit gates on average "
                  f"({time.perf_counter() - started:.0f}s)", flush=True)
        info = cache[key]
        if config.learning == "static":
            design = DesignSet(info["base"], info["library"].n_contexts)
            return StaticM1(problem, info["library"], info["oracle"], design, radius=static_radius(problem, rho))
        return LearnedM3(problem, info["library"], info["oracle"], None, info["base"], info["coords"], config.learning)
    if isinstance(config, BlockSpec):
        splitting = isinstance(config.learning, LearningConfig) and config.learning.level != "II-0"
        key = ("blocks", config.size, splitting)
        if key not in cache:
            started = time.perf_counter()
            cache[key] = block_setup(problem, config.size, splitting)
            s = cache[key]["structure"]
            print(f"{case}: contexts of {config.size}-qubit blocks: {s['contexts']} contexts, {s['members_mean']:.1f} "
                  f"products each, {s['two_qubit_mean']:.1f} two-qubit gates on average (at most {s['two_qubit_max']}; "
                  f"bound {s['bound_two_qubit']}) ({time.perf_counter() - started:.0f}s)", flush=True)
        info = cache[key]
        if config.learning == "static":
            design = DesignSet(info["base"], info["library"].n_contexts)
            return StaticM1(problem, info["library"], info["oracle"], design, radius=static_radius(problem, rho))
        return LearnedM3(problem, info["library"], info["oracle"], None, info["base"], info["coords"], config.learning)
    if isinstance(config, LearningConfig):
        classical = classical_moments(case, library, cache) if config.prior == "sparse" else None
        return LearnedM3(problem, library, oracle, prior, base, coords, config, classical=classical)
    if isinstance(config, IndependentConfig):
        key = ("independent", config.grouping)
        if key not in cache:
            started = time.perf_counter()
            cache[key] = IndependentContexts(problem, progress=True, grouping=config.grouping)
            cache[key].set_state(problem.evaluator.state, NOISE["two_qubit"], NOISE["readout"])
            print(f"{case}: {cache[key].n_contexts} independent {config.grouping.upper()} groups built in "
                  f"{time.perf_counter() - started:.0f}s ({cache[key].cz.mean():.1f} two-qubit gates on average)", flush=True)
        return IndependentBAI(problem, cache[key], config)
    key = ("reuse", config.grouping)
    if key not in cache:
        started = time.perf_counter()
        cache[key] = reuse_setup(problem, case, config.grouping, strategy, energy_error)
        info = cache[key]
        print(f"{case}: {config.grouping} reuse library: {info['library'].n_contexts} contexts, "
              f"{info['energy_groups']} energy groups, credit {info['credit'].sum():,} shots, overlap "
              f"{info['overlap']['covered_fraction']:.2f} of the support / "
              f"{info['overlap']['covered_mass_fraction']:.2f} of the coefficient mass "
              f"({time.perf_counter() - started:.0f}s)", flush=True)
    info = cache[key]
    credit = info["credit"] if config.free_data else None
    # "no reuse" is plain grouping (home assignment); "home" lets the learned splitting use the free data on its own
    base = info["base"] if (config.free_data and config.assign == "fixed") else info["base_home"]
    return LearnedM3(problem, info["library"], info["oracle"], info["prior"], base, info["coords"],
                     config.learning, credit=credit)


def label_of(name: str) -> str:
    config = CONFIGS[name]
    if config == "static":
        return "M1 static (gap/2, exact variances)"
    if isinstance(config, StaticSpec):
        return f"M1 static (gap/2, exact variances)/confidence={config.confidence}"
    if isinstance(config, PivotSpec):
        learning = "M1 static (gap/2, exact variances)" if config.learning == "static" else config.learning.label
        return f"{learning}/pivot contexts/classes={config.classes}/assign={config.assign}"
    if isinstance(config, BlockSpec):
        learning = "M1 static (gap/2, exact variances)" if config.learning == "static" else config.learning.label
        return f"{learning}/{config.size}-qubit block contexts"
    if isinstance(config, Reuse):
        return (f"{config.learning.label}/{config.grouping}/{'reuse' if config.free_data else 'no reuse'}"
                + (f"/assign={config.assign}" if config.assign != "fixed" else ""))
    return config.label


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", default=["H4_square_eq_side1p0_CISD", "H4_square_stretch_side2p0_CISD"])
    parser.add_argument("--configs", nargs="+", default=DEFAULT, choices=list(CONFIGS))
    parser.add_argument("--strategy", default="mass")
    parser.add_argument("--grouping", choices=("weight", "mass", "vaware_hf"), default="weight",
                        help="first-fit insertion order of the fully commuting groups: decreasing Pauli weight (the benchmark) or sorted insertion by "
                             "coefficient mass (critique Q1), or vaware_hf: the covariance-aware insertion of paper_a_oracle_ceiling.py with Hartree-Fock "
                             "covariances and contrast rows from the exact gradients at --rho (oracle rows); another order needs its own --out, because the labels do not carry it")
    parser.add_argument("--rho", type=float, default=0.0,
                        help="stop at a rho-good selection (|g| >= (1 - rho) max|g|); 0: exact identification. "
                             "Needed on pools with exactly tied leaders; M1 static then uses radius rho max|g| / 2")
    parser.add_argument("--energy-error", type=float, default=1e-3,
                        help="standard error (Ha) of the last energy evaluation whose data the reuse rows hold for free")
    parser.add_argument("--gate-error", type=float, default=0.0,
                        help="two-qubit depolarising error probability after every CZ of the measurement circuits (src/noise.py)")
    parser.add_argument("--readout-error", type=float, default=0.0, help="bit-flip probability of every readout")
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--workers", type=int, default=1, help="worker processes (use OMP_NUM_THREADS=1)")
    parser.add_argument("--shard", default="1/1", help="K/N: run every N-th trial starting at K")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.grouping != "weight" and Path(args.out) == Path("runs"):
        parser.error("--grouping other than weight needs --out (for example runs_group_mass): the labels of the trial files do not carry the grouping")
    shard = parse_shard(args.shard)

    NOISE.update(two_qubit=args.gate_error, readout=args.readout_error)
    noise_tag = f", noise={args.gate_error:g}/{args.readout_error:g}" if (args.gate_error or args.readout_error) else ""
    for case in args.cases:
        problem, library, oracle, prior, base, coords = setup(case, args.strategy, args.grouping, args.rho)
        if noise_tag:  # the fully commuting library of the main study, sampled through noisy circuits
            oracle = moments_for(library, problem.evaluator.state)
            base = build_fragment_problems(problem, library, oracle, "II-0")
        shared = (library, oracle, prior, base, coords)
        cache: dict = {}
        done_names = []
        for name in args.configs:
            if is_static(CONFIGS[name]) and args.rho <= 0 and problem.top_gap() < 1e-9:
                print(f"{case}: {name}: tied leaders, exact identification has no finite cost; skipped", flush=True)
                continue
            label = (name if args.rho <= 0 else f"{name}, rho={args.rho:g}") + noise_tag
            path = trial_path(args.out, case, "step5", label, shard)
            finished = completed_trials(path, args.trials, shard) if args.resume else None
            if finished is not None:
                print(f"{case:30s} {name:28s} already complete in {path.name}; skipped", flush=True)
                continue
            try:
                model = build_model(name, problem, case, args.strategy, shared, cache, args.energy_error, args.rho)
            except ValueError as error:  # e.g. a cached problem whose orbitals do not match a rebuilt H
                print(f"{case}: {name}: SKIPPED: {error}", flush=True)
                continue
            checkpoint = Checkpoint(path)
            if not args.resume:
                checkpoint.clear()
            done = checkpoint.load()
            if done:
                print(f"{case:30s} {name:28s} resuming: {len(done)} trials", flush=True)

            def runner(rng, model=model):
                outcome = model.run(rng)
                return outcome, dict(outcome.extra)

            started = time.perf_counter()
            results = run_trials(runner, args.trials, args.seed, workers=args.workers, shard=shard,
                                 skip=done, on_result=checkpoint.add)
            seconds = time.perf_counter() - started
            results = sorted(list(done.items()) + results, key=lambda item: item[0])
            write_trials(path, label, args.trials, args.seed, [(i, o, e) for i, (o, e) in results])
            checkpoint.clear()
            summary = summarise([o for _, (o, _) in results])
            print(f"{case:30s} {name:28s} shots {summary['shots_mean']:14,.0f} +- {summary['shots_sem']:11,.0f}  "
                  f"median {summary['shots_median']:13,.0f}  correct {summary['correct_rate']:.3f}  "
                  f"({seconds:.0f}s)", flush=True)
            done_names.append(label)
        if shard == (1, 1):
            merge_case(args.out, case, "step5")
        else:
            print(f"{case}: shard {args.shard} written; run scripts/merge_trials.py --step step5 when all shards are in")
        meta_path = args.out / case / f"{case}_step5_meta.json"
        try:  # several processes of one case write this file; a half-written one is rebuilt rather than fatal
            meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        except json.JSONDecodeError:
            meta = {}
        meta.setdefault("configs", {}).update({k: label_of(k.split(", rho=")[0].split(", noise=")[0]) for k in done_names})
        for key, info in cache.items():
            if isinstance(key, tuple) and key[0] == "reuse":
                meta.setdefault("reuse_libraries", {})[key[1]] = {
                    "contexts": info["library"].n_contexts, "energy_groups": info["energy_groups"],
                    "credit_shots": int(info["credit"].sum()), "overlap": info["overlap"]}
            elif isinstance(key, tuple) and key[0] == "pivot":
                meta.setdefault("pivot_libraries", {})[f"{key[1]}/{key[2]}"] = info["structure"]
            elif isinstance(key, tuple) and key[0] == "blocks":
                meta.setdefault("block_libraries", {})[str(key[1])] = info["structure"]
        if "classical" in cache:
            meta["classical_prior"] = cache["classical"][1]
        meta.update({"trials": args.trials, "seed": args.seed, "strategy": args.strategy, "energy_error": args.energy_error, "rho": args.rho,
                     "seeding": "trial i uses SeedSequence(seed).spawn(trials)[i]", "run": run_record()})
        scratch = meta_path.with_name(f"{meta_path.name}.{os.getpid()}.tmp")  # atomic: concurrent writers never interleave
        write_json(scratch, meta)
        os.replace(scratch, meta_path)


if __name__ == "__main__":
    main()
