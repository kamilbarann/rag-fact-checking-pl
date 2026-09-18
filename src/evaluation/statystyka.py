"""Claim-level percentile bootstrap and paired, exact McNemar inference.

Inputs are mappings from permanent claim IDs to observations. An observation
may contain an entire record or all timing repetitions of one claim. Metric
definitions and journal eligibility belong to the caller, not this module.
No metric, judge, retrieval, model, or dataset module is imported here.
"""

from __future__ import annotations

import math
import platform
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from numbers import Real
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import urlsplit

import yaml

T = TypeVar("T")


@dataclass(frozen=True)
class StatisticsConfig:
    n_resamples: int
    confidence_level: float
    seed: int
    alpha: float

    def __post_init__(self) -> None:
        if type(self.n_resamples) is not int or self.n_resamples <= 0:
            raise ValueError("n_resamples must be a positive integer")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        for name in ("confidence_level", "alpha"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not 0 < value < 1:
                raise ValueError(f"{name} must be a finite number between 0 and 1")


def load_config(path: str | Path) -> StatisticsConfig:
    """Read all run parameters from the versioned YAML configuration."""
    with Path(path).open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    _keys(data, {"bootstrap", "mcnemar"}, "config")
    bootstrap_config, mcnemar_config = data["bootstrap"], data["mcnemar"]
    _keys(bootstrap_config, {"n_resamples", "confidence_level", "seed", "method",
                             "quantile_method"}, "bootstrap")
    _keys(mcnemar_config, {"method", "alternative", "alpha"}, "mcnemar")
    if (bootstrap_config["method"], bootstrap_config["quantile_method"]) != (
        "percentile", "linear"
    ):
        raise ValueError("Only percentile bootstrap with linear quantiles is supported")
    if (mcnemar_config["method"], mcnemar_config["alternative"]) != ("exact", "two-sided"):
        raise ValueError("Only exact, two-sided McNemar inference is supported")
    return StatisticsConfig(
        n_resamples=bootstrap_config["n_resamples"],
        confidence_level=bootstrap_config["confidence_level"],
        seed=bootstrap_config["seed"],
        alpha=mcnemar_config["alpha"],
    )


def _keys(value: Any, expected: set[str], name: str) -> None:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"{name} must have exactly these keys: {sorted(expected)}")


@dataclass(frozen=True)
class BootstrapResult:
    estimate: float | None
    ci_low: float | None
    ci_high: float | None
    status: str
    n_claims: int
    claim_ids: tuple[str, ...]
    paired: bool
    contrast: str | None
    n_resamples: int
    valid_resamples: int
    undefined_resamples: int
    confidence_level: float
    seed: int
    python_version: str
    method: str = "percentile"
    quantile_method: str = "linear"
    resampling_unit: str = "claim"
    rng: str = "random.Random/MT19937/randrange"
    n_groups: int | None = None
    group_members: dict[str, tuple[str, ...]] | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe summary; undefined statistics use null, never NaN."""
        return asdict(self)


@dataclass(frozen=True)
class McNemarResult:
    # Rows: A correct, A incorrect. Columns: B correct, B incorrect.
    table: tuple[tuple[int, int], tuple[int, int]]
    n_claims: int
    claim_ids: tuple[str, ...]
    discordant_pairs: int
    statistic: int
    p_value: float
    alpha: float
    reject_null: bool
    accuracy_difference: float
    method: str = "exact"
    alternative: str = "two-sided"
    statistic_definition: str = "min(A_correct_B_incorrect, A_incorrect_B_correct)"
    contrast: str = "A - B"
    table_order: tuple[str, str] = ("correct", "incorrect")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _claim_ids(claims: Mapping[str, Any]) -> tuple[str, ...]:
    if not isinstance(claims, Mapping) or not claims:
        raise ValueError("Expected a nonempty mapping keyed by permanent claim IDs")
    if any(not isinstance(key, str) or not key.strip() for key in claims):
        raise ValueError("Claim IDs must be nonempty strings")
    return tuple(sorted(claims))


def _paired_ids(a: Mapping[str, Any], b: Mapping[str, Any]) -> tuple[str, ...]:
    ids_a, ids_b = _claim_ids(a), _claim_ids(b)
    if ids_a != ids_b:
        raise ValueError(
            "Paired inference requires identical claim ID sets; "
            f"missing in A: {sorted(set(ids_b) - set(ids_a))}; "
            f"missing in B: {sorted(set(ids_a) - set(ids_b))}"
        )
    return ids_a


def _statistic_value(value: Any) -> float | None:
    # A zero-denominator metric may explicitly return None or a nonfinite value.
    # Invalid return types and callback exceptions indicate programming errors.
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("The statistic must return a real scalar or None")
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def _linear_quantile(ordered: Sequence[float], probability: float) -> float:
    """Quantile with index (n - 1) * p and interpolation between neighbours."""
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _bootstrap(
    claim_ids: tuple[str, ...],
    evaluate: Callable[[Sequence[int]], float | None],
    config: StatisticsConfig,
    *,
    paired: bool,
    groups: Mapping[str, str] | None = None,
) -> BootstrapResult:
    count = len(claim_ids)
    members = None
    units = [(index,) for index in range(count)]
    if groups is not None:
        if _claim_ids(groups) != claim_ids:
            raise ValueError("Group assignments must cover exactly the input claim IDs")
        grouped_indices: dict[str, list[int]] = {}
        for index, claim_id in enumerate(claim_ids):
            url = groups[claim_id]
            if not isinstance(url, str):
                raise ValueError("Each independence group must be an article URL")
            parsed = urlsplit(url)
            if (url != url.strip() or parsed.scheme not in {"http", "https"}
                    or not parsed.hostname or parsed.fragment or parsed.username or parsed.password):
                raise ValueError("Each independence group must be an article URL without a fragment")
            grouped_indices.setdefault(url, []).append(index)
        units = [tuple(grouped_indices[url]) for url in sorted(grouped_indices)]
        members = {url: tuple(claim_ids[i] for i in grouped_indices[url])
                   for url in sorted(grouped_indices)}
    estimate = _statistic_value(evaluate(range(count)))
    rng = random.Random(config.seed)
    draws: list[float] = []
    for _ in range(config.n_resamples):
        indices = [index for _ in range(len(units))
                   for index in units[rng.randrange(len(units))]]
        value = _statistic_value(evaluate(indices))
        if value is not None:
            draws.append(value)

    # Dropping undefined replicates and reporting the remaining percentiles
    # would silently condition the sampling distribution on metric availability.
    undefined = config.n_resamples - len(draws)
    low = high = None
    if estimate is None:
        status = "undefined_estimate"
    elif undefined:
        status = "undefined_resamples"
    else:
        status = "ok"
        draws.sort()
        tail = (1 - config.confidence_level) / 2
        low = _linear_quantile(draws, tail)
        high = _linear_quantile(draws, 1 - tail)
    return BootstrapResult(
        estimate=estimate, ci_low=low, ci_high=high, status=status,
        n_claims=count, claim_ids=claim_ids, paired=paired,
        contrast="A - B" if paired else None,
        n_resamples=config.n_resamples, valid_resamples=len(draws),
        undefined_resamples=undefined, confidence_level=config.confidence_level,
        seed=config.seed, python_version=platform.python_version(),
        resampling_unit="article_url" if groups is not None else "claim",
        n_groups=len(units) if groups is not None else None, group_members=members,
    )


def bootstrap(
    claims: Mapping[str, T],
    statistic: Callable[[Sequence[T]], float | None],
    *,
    config: StatisticsConfig,
    groups: Mapping[str, str] | None = None,
) -> BootstrapResult:
    """Resample n whole claims with replacement, then compute the statistic.

    The callback must accept a sequence, preserve sampled multiplicities, and
    not mutate observations. For H3 each value contains all repetitions of one
    claim; only the callback flattens sampled groups to calculate its metric.
    """
    ids = _claim_ids(claims)
    observations = tuple(claims[key] for key in ids)

    def evaluate(indices: Sequence[int]) -> float | None:
        return statistic(tuple(observations[index] for index in indices))

    return _bootstrap(ids, evaluate, config, paired=False, groups=groups)


def paired_bootstrap(
    a: Mapping[str, T],
    b: Mapping[str, T],
    statistic: Callable[[Sequence[T]], float | None],
    *,
    config: StatisticsConfig,
    groups: Mapping[str, str] | None = None,
) -> BootstrapResult:
    """Percentile interval for statistic(A) - statistic(B), paired by claim ID.

    Both configurations receive exactly the same sampled IDs and multiplicities.
    No inner join, label filtering, or separate resampling of configurations.
    """
    ids = _paired_ids(a, b)
    observations_a = tuple(a[key] for key in ids)
    observations_b = tuple(b[key] for key in ids)

    def evaluate(indices: Sequence[int]) -> float | None:
        value_a = _statistic_value(statistic(tuple(observations_a[i] for i in indices)))
        value_b = _statistic_value(statistic(tuple(observations_b[i] for i in indices)))
        if value_a is None or value_b is None:
            return None
        return value_a - value_b

    return _bootstrap(ids, evaluate, config, paired=True, groups=groups)


@dataclass(frozen=True)
class BootstrapComparison:
    """Both intervals for the same estimand, always reported together."""

    classical: BootstrapResult
    grouped: BootstrapResult

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def markdown(self, metric: str) -> str:
        def interval(result: BootstrapResult) -> str:
            if result.status != "ok":
                return f"nieokreślony ({result.status}; replik: {result.undefined_resamples})"
            return f"[{result.ci_low:.6g}, {result.ci_high:.6g}]"

        label = metric.replace("|", "\\|").replace("\n", " ")
        estimate = self.classical.estimate
        point = "nieokreślona" if estimate is None else f"{estimate:.6g}"
        level = 100 * self.classical.confidence_level
        return (f"| Metryka | Estymata | Klasyczny CI {level:g}% | Grupowy CI {level:g}% |\n"
                "|---|---:|---|---|\n"
                f"| {label} | {point} | {interval(self.classical)} | {interval(self.grouped)} |\n")


def bootstrap_report(
    a: Mapping[str, T],
    statistic: Callable[[Sequence[T]], float | None],
    *,
    groups: Mapping[str, str],
    config: StatisticsConfig,
    b: Mapping[str, T] | None = None,
) -> BootstrapComparison:
    """Classical and article-cluster intervals, optionally for paired A - B.

    Sample G article URLs uniformly with replacement from G groups, taking ALL
    claims from each sampled group on both sides. Repeated groups retain their
    full multiplicity; sample sizes may vary when articles have unequal sizes.
    The statistic remains claim-weighted, never an average of article means.
    URLs must already be canonicalized as in the independence split.
    """
    if b is None:
        classical = bootstrap(a, statistic, config=config)
        grouped = bootstrap(a, statistic, config=config, groups=groups)
    else:
        classical = paired_bootstrap(a, b, statistic, config=config)
        grouped = paired_bootstrap(a, b, statistic, config=config, groups=groups)
    return BootstrapComparison(classical=classical, grouped=grouped)


def mcnemar(
    a: Mapping[str, bool | int],
    b: Mapping[str, bool | int],
    *,
    config: StatisticsConfig,
) -> McNemarResult:
    """Build the contingency table from paired binary correctness outcomes.

    Under H0 the direction of each discordant pair is Bernoulli(1/2). The exact
    two-sided p-value is min(1, 2 * P[Binomial(b + c, 1/2) <= min(b, c)]).
    With no discordant pairs p=1. The statistic is min(b, c), not chi-square.
    """
    ids = _paired_ids(a, b)
    table = [[0, 0], [0, 0]]
    for claim_id in ids:
        left, right = a[claim_id], b[claim_id]
        for value in (left, right):
            if type(value) not in (bool, int) or value not in (0, 1):
                raise ValueError(f"Claim {claim_id!r}: correctness must be bool or integer 0/1")
        table[0 if left else 1][0 if right else 1] += 1
    only_a, only_b = table[0][1], table[1][0]
    discordant = only_a + only_b
    statistic = min(only_a, only_b)
    # Integer arithmetic avoids factorial overflow and cancellation in the tail.
    numerator = 2 * sum(math.comb(discordant, k) for k in range(statistic + 1))
    denominator = 1 << discordant
    p_value = min(numerator, denominator) / denominator
    return McNemarResult(
        table=(tuple(table[0]), tuple(table[1])), n_claims=len(ids), claim_ids=ids,
        discordant_pairs=discordant, statistic=statistic, p_value=p_value,
        alpha=config.alpha, reject_null=p_value <= config.alpha,
        accuracy_difference=(only_a - only_b) / len(ids),
    )
