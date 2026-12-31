"""Bounded CPU replay after an independently verified RandomState anchor.

A state here is the entire legacy get_state() tuple, including cached
standard normal. No integer stream offset is substituted for that state.
These are candidate paths only. Conditional label counts and tuned
parameters are not additional observations.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import islice, permutations
import math

import numpy as np

from .monotone_fit import fit_monotone


@dataclass(frozen=True)
class Call:
    kind: str
    params: tuple = ()

    def draw(self, rng, n):
        p = self.params
        if self.kind in ("permutation", "shuffle"):
            items = np.repeat(np.array(p[0], dtype=object), p[1])
            if len(items) != n:
                raise ValueError("label frequencies must add to the target length")
            if self.kind == "shuffle":
                rng.shuffle(items)
                return items
            return rng.permutation(items)
        if self.kind == "choice":
            pool = p[0] if np.isscalar(p[0]) else np.asarray(p[0], dtype=object)
            return rng.choice(pool, size=n, replace=True, p=p[1] if len(p) > 1 else None)
        if self.kind in ("randint", "uniform", "normal", "binomial", "poisson"):
            return getattr(rng, self.kind)(*p, size=n)
        raise ValueError("unknown call")


def restore(state):
    if len(state) != 5 or state[0] != "MT19937":
        raise ValueError("need complete legacy RandomState state")
    rng = np.random.RandomState(0)
    rng.set_state(state)
    return rng


def after(seed, prefix):
    """Replay explicit (Call, length) operations including any warm-up."""
    rng = np.random.RandomState(seed)
    for op, n in prefix:
        op.draw(rng, n)
    return rng.get_state()


def joint_rows(expected, observed):
    """Check a common row permutation with multiplicities and no missing data."""
    def records(columns):
        columns = tuple(tuple(col) for col in columns)
        if len(columns) < 2 or len({len(c) for c in columns}) != 1 or not len(columns[0]):
            raise ValueError("need at least two aligned nonempty columns")
        for c in columns:
            if any(v is None or v == "" or
                   (isinstance(v, (float, np.floating)) and not math.isfinite(v)) for v in c):
                raise ValueError("missing value in aligned columns")
        return Counter(zip(*columns))
    return records(expected) == records(observed)


def proposals(values, *, extra=(), max_categories=4, pad=2):
    """Propose distinct label orders and nearby integer ranges.

    Only caller-specified p, lambda or sampling weights are considered.
    RandomState.shuffle shares permutation's path for these 1D arrays.
    A uniform choice of consecutive integers is covered by randint.
    """
    counts = Counter(values)
    if len(counts) < 2:
        return
    if len(counts) <= max_categories:
        for order in permutations(counts):
            yield Call("permutation", (order, tuple(counts[c] for c in order)))
    if all(isinstance(k, (int, float, np.number)) and np.isfinite(k)
           and float(k).is_integer() and -(2**31) <= k < 2**31 for k in counts):
        lo, hi = int(min(counts)), int(max(counts))
        # Legacy randint uses a 32-bit C long on Windows.
        for lower in range(max(lo-pad, -2**31), lo+1):
            for upper in range(hi+1, min(hi+1+pad, 2**31)+1):
                yield Call("randint", (lower, upper))
    yield from extra


def advance(state, values, calls, *, paired=None):
    """Yield (call, state) on exact agreement. paired=(predicted, observed)
    supplies a numerical companion when common row reordering is allowed.
    """
    # A list containing both numbers and text would otherwise coerce to strings.
    values = np.asarray(values, dtype=object)
    if values.ndim != 1 or len(values) < 2 or len(set(values)) < 2:
        return
    if paired is not None and any(len(set(col)) < 2 for col in paired):
        raise ValueError("a constant companion cannot constrain row order")
    if any(v is None or v == "" or
           (isinstance(v, (float, np.floating)) and not math.isfinite(v)) for v in values):
        return
    rng = restore(state)
    for op in calls:
        rng.set_state(state)
        y = op.draw(rng, len(values))
        if paired is None:
            ok = np.array_equal(y, values)
        else:
            ok = joint_rows([paired[0], y], [paired[1], values])
        if ok:
            yield op, rng.get_state()


def continuous(state, observed, *, families=("normal", "uniform"), models=("affine", "exp"),
               decimals=None):
    """Check an entire adjacent continuous column, including any cached first value."""
    y = np.asarray(observed, dtype=float)
    if y.ndim != 1 or len(y) < 3 or not np.isfinite(y).all() or np.ptp(y) == 0:
        return
    rng = restore(state)
    for family in families:
        if family not in ("normal", "uniform"):
            raise ValueError("expected a continuous family")
        rng.set_state(state)
        z = Call(family).draw(rng, len(y))
        for sign in (1, -1):
            for model in models:
                fit = fit_monotone(z, y, decimals=decimals, sign=sign, model=model)
                if fit is not None:
                    yield (family, model, fit), rng.get_state()


def walk(state, targets, *, budget=10000):
    """Explore an ordered, finite list of (values, calls) through complete states.

    Each step may instead use a dict of options for continuous(). Count
    every exact candidate and continuous fit against a shared budget.
    Exhaustion raises rather than reporting a truncated negative.
    """
    if budget < 0:
        raise ValueError("budget must be nonnegative")
    targets = list(targets)
    stack = [((), state)]
    while stack:
        path, current = stack.pop()
        if len(path) == len(targets):
            yield path, current
            continue
        level = len(path)
        values, opts = targets[level]
        if isinstance(opts, dict):
            budget -= 2 * len(opts.get("families", ("normal", "uniform"))) * len(
                opts.get("models", ("affine", "exp")))
            matches = continuous(current, values, **opts)
        else:
            # Cache a generator once, only if this level is reached. Avoid
            # enumerating a factorial set of proposals before checking the cap.
            if not isinstance(opts, tuple):
                opts = tuple(islice(opts, budget + 1))
                targets[level] = (values, opts)
            budget -= len(opts)
            matches = advance(current, values, opts)
        if budget < 0:
            raise RuntimeError("candidate budget exhausted")
        for op, new_state in matches:
            stack.append((path + (op,), new_state))


def threshold_intervals(state, values):
    """All exact binary splits of U < p, conditional on observed labels.

    The probability is fitted, never identified by a finite sequence.
    For each compatible orientation return (label, open lower endpoint,
    closed upper endpoint, full state after the draws).
    """
    values = np.asarray(values, dtype=object)
    if values.ndim != 1 or any(v is None or v == "" or (
            isinstance(v, (float, np.floating)) and not math.isfinite(v)) for v in values):
        return
    classes = list(dict.fromkeys(values))
    if len(classes) != 2:
        return
    rng = restore(state)
    u = rng.random_sample(len(values))
    for label in classes:
        mask = values == label
        low, high = float(u[mask].max()), float(u[~mask].min())
        if low < high:
            yield label, low, high, rng.get_state()


def categorical(state, values, *, max_categories=8):
    """Fit threshold intervals for consecutive, ordered groups of uniforms.

    The order is inferred from the simulated draws. This is a discovery
    step and its fitted cutoffs must be disclosed on replay. An exact
    ordering alone does not determine the original probabilities.
    """
    y = np.asarray(values, dtype=object)
    if y.ndim != 1 or any(v is None or v == "" or (
            isinstance(v, (float, np.floating)) and not math.isfinite(v)) for v in y):
        return None
    if not 2 <= len(set(y)) <= max_categories:
        return None
    rng = restore(state)
    u = rng.random_sample(len(y))
    order = np.argsort(u)
    x = u[order]
    labels = y[order]
    ends = np.flatnonzero(labels[:-1] != labels[1:])
    classes = labels[np.r_[ends, len(y)-1]]
    if len(classes) != len(set(y)) or np.any(x[ends] == x[ends+1]):
        return None
    bounds = [(float(x[i]), float(x[i+1])) for i in ends]
    return tuple(classes.tolist()), bounds, rng.get_state()
