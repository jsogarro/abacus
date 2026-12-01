"""Amendment A3 generated factorial registry, fit-key expansion, and tier counters.

Pure stdlib + numpy only; never imports model internals or torch. Factor levels
not yet built in lg_models.py are referenced by token only.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import itertools
import json
from types import MappingProxyType
from typing import TypedDict, Unpack

import numpy as np

GENERATION_VERSION = "a3-rev12-a4-rev3-v1"
A3_I3_B2: bool = True

T1_GENERATORS: tuple[str, ...] = ("known1hop", "twohop", "falseedge", "screened")
A3_GENERATORS: tuple[str, ...] = (*T1_GENERATORS, "nonlin")
SCREENED_LIKE: tuple[str, ...] = ("screened", "nonlin")
REGIMES: tuple[str, ...] = ("noise", "moderate", "strong")
SAMPLE_SIZES: tuple[int, ...] = (109, 218, 436)
CONFIRM_SEEDS: tuple[int, ...] = tuple(range(11, 21))
REPLICATION_SEEDS: tuple[int, ...] = tuple(range(21, 31))
A3_BASE_TIERS: tuple[str, ...] = ("T1", "T2a", "T2b", "T3", "T4a")
A4_PACKAGE_TIERS: tuple[str, ...] = ("PkgH", "PkgH-B", "PkgJ")
REPLICATION_TIER = "A4-Rep"
EXECUTABLE_TIERS: tuple[str, ...] = ("T1", "PkgH", "PkgH-B", "PkgJ")
ALL_TIERS: tuple[str, ...] = (
    "T1",
    "PkgH",
    "PkgH-B",
    "PkgJ",
    "A4-Rep",
    "T2a",
    "T2b",
    "T3",
    "T4a",
    "T4b",
    "T4c",
    "T4d",
)
SEEDS = 10
DRAWS = 3
XFIT_FOLDS = 5
T4D_CHUNK_SIZE = 512

FACTORS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "E": ("tcn", "stc", "l6", "l1", "dir", "har"),
    "R": ("mlp", "lin", "gam", "hop", "rml"),
    "S": ("s0", "xs", "xr", "w1", "w10", "w100"),
    "G": ("c", "q", "m", "t", "none", "zero", "true", "rand", "k2", "k3", "rk2", "rk3"),
    "N": ("pr", "x"),
    "AB": ("a0", "a1"),
    "SC": ("gat", "mean", "gv2", "sig"),
    "D": ("d16", "d24", "d32"),
    "H": ("h1", "h2c", "h2a", "h2g"),
    "B": ("b0", "b2"),
    "EA": ("e0", "e1"),
    "EW": ("u0", "u1"),
    "AN": ("jnt", "frz", "rfz", "rjt"),
    "NE": ("n0", "n1"),
    "I": ("z", "i3"),
    "TC": ("t0", "t1"),
    "W": ("p0", "p10", "p30"),
    "RN": ("r0", "r1"),
})
FACTOR_ORDER: tuple[str, ...] = tuple(FACTORS)
V1: Mapping[str, str] = MappingProxyType({k: vals[0] for k, vals in FACTORS.items()})
P11: Mapping[str, str] = MappingProxyType({
    **V1,
    "E": "l6",
    "R": "lin",
    "G": "t",
    "N": "x",
    "AB": "a1",
})
HSTAR: Mapping[str, str] = MappingProxyType({
    **V1,
    "E": "l1",
    "R": "lin",
    "G": "t",
    "N": "x",
    "AB": "a1",
    "B": "b2",
    "EA": "e1",
    "AN": "rjt",
})
H_CHOICES: tuple[str, ...] = ("E", "R", "G", "N", "AB", "B", "EA", "AN")
H_NEEDS_T: tuple[str, ...] = ("N", "B")
_H_VARIANTS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "E": ("dir", "l6"),
    "D": ("d24", "d32"),
    "H": ("h2c", "h2a", "h2g"),
    "W": ("p10", "p30"),
    "R": ("gam", "rml"),
    "AN": ("frz", "rfz"),
    "RN": ("r1",),
    "EW": ("u1",),
})
_J_ARCHS: Mapping[str, tuple[str, str]] = MappingProxyType({
    "v1": ("tcn", "mlp"),
    "A10": ("l6", "mlp"),
    "A01": ("tcn", "lin"),
    "A11": ("l6", "lin"),
})
ARCH_FACTORS: tuple[str, ...] = ("E", "R", "S", "D", "AN", "NE", "I", "W", "RN")
RANDOM_G: frozenset[str] = frozenset({"rand", "rk2", "rk3"})
_SCREENED_ONLY_G: frozenset[str] = frozenset({"q", "k2", "k3", "rk2", "rk3"})
_GRAPH_INERT: Mapping[str, str] = MappingProxyType({
    "N": "pr",
    "AB": "a0",
    "SC": "gat",
    "H": "h1",
    "B": "b0",
    "EA": "e0",
    "EW": "u0",
})
_ARCH_GENERATORS: tuple[str, ...] = ("known1hop", "twohop", "falseedge")
_GRAPH_GENERATORS: tuple[str, ...] = ("screened", "twohop")
_ARCH_NC1_GENS: tuple[str, ...] = ("known1hop", "twohop")

T3_MASKS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "E": ("000000000001", "000000000010", "000000000100"),
    "R": ("000000001000", "000000010000", "000000100000"),
    "S": ("000001000000", "000010000000", "000100000000"),
    "GN": ("001000000000", "010000000000"),
    "AB": ("100000000000",),
    "AN": ("110111101101", "001101110010"),
    "D": ("110100001000", "010001101011"),
    "H": ("100100111111", "111001010001"),
    "SC": ("011001111111", "100110001001"),
    "W": ("100111010010", "101011001110"),
    "B": ("010110001100",),
    "EA": ("101111100111",),
    "EW": ("010101010101",),
    "NE": ("111110111000",),
    "I": ("011111100001",),
    "TC": ("101001110011",),
    "RN": ("101010111001",),
})
T3_SYMBOLS: Mapping[str, tuple[object, ...]] = MappingProxyType({
    "E": ("tcn", "l6", "l1", "dir", "stc", "har", "tcn", "l6"),
    "R": ("mlp", "lin", "gam", "rml", "hop", "mlp", "lin", "gam"),
    "S": ("s0", "xs", "w1", "w10", "w100", "s0", "xs", "w10"),
    "GN": (("c", "pr"), ("m", "pr"), ("t", "pr"), ("t", "x")),
    "D": ("d16", "d24", "d32", "d16"),
    "W": ("p0", "p10", "p30", "p0"),
})
_T3_DIM: Mapping[str, int] = MappingProxyType({f: len(ms) for f, ms in T3_MASKS.items()})

GCFG_A: tuple[tuple[str, str, str], ...] = (
    *(("c", "pr", ab) for ab in FACTORS["AB"]),
    *(("q", "pr", ab) for ab in FACTORS["AB"]),
    *(("m", "pr", ab) for ab in FACTORS["AB"]),
    *(("t", n, ab) for n in FACTORS["N"] for ab in FACTORS["AB"]),
)
GCFG_B: tuple[tuple[str, str, str], ...] = (
    ("none", "pr", "a0"),
    ("zero", "pr", "a0"),
    *(
        (g, "pr", ab)
        for g in ("true", "rand", "k2", "k3", "rk2", "rk3")
        for ab in FACTORS["AB"]
    ),
)

APPLICABILITY_A3: Mapping[str, object] = MappingProxyType({
    "primary_controls": {
        "known1hop": "A00",
        "twohop": "G00",
        "falseedge": "A00",
        "screened": "G00",
        "nonlin": "G00",
    },
    "matched_v1_reset_factors": ARCH_FACTORS,
    "head_only_by_an": {
        "jnt": "t1_head_fit",
        "frz": "closed_form_ols",
        "rfz": "closed_form_ridge",
        "rjt": "rjt_head_fit",
    },
    "cuts_twohop_strong": {
        "PkgH": (),
        "PkgH-B": (),
        "PkgJ": (),
        "A4-Rep": (),
        "T2a": {"m": ("NC1", "NC2"), "t": ("NC1", "NC2"), "c": ("NC1",), "q": ()},
        "T2b": (),
        "T3": (),
        "T4a": (),
        "T4b": (),
        "T4c": (),
        "T4d": (),
    },
    "status_rules": {
        "PkgH": {"status": "exploratory", "legacy_candidate": False},
        "PkgH-B": {"status": "exploratory", "legacy_candidate": False},
        "PkgJ": {"status": "exploratory", "legacy_candidate": False},
        "A4-Rep": {"status": "exploratory", "legacy_candidate": False},
        "T2a": {"status": "exploratory", "legacy_candidate": False},
        "T2b": {"status": "exploratory", "legacy_candidate": False},
        "T3": {"status": "exploratory", "legacy_candidate": False},
        "T4a": {"status": "exploratory", "legacy_candidate": False},
        "T4b": {"status": "exploratory", "legacy_candidate": False},
        "T4c": {"status": "exploratory", "legacy_candidate": False},
        "T4d": {"status": "exploratory", "legacy_candidate": False},
        "gonly": {"status": "reference", "legacy_candidate": False},
        "linear_row": {"status": "reference", "legacy_candidate": False},
    },
})

_COLLAPSE_RULES_META: Mapping[str, object] = MappingProxyType({
    "C1": "G != t -> N=pr, B=b0",
    "C2": "G in {none, zero} -> N,AB,SC,H,B,EA,EW base; G=zero -> TC=t0",
    "C3": "SC=sig -> N=pr, AB=a0",
    "C4": "SC=mean -> AB=a0, EA=e0",
    "C5": "R=gam -> I=z",
    "I1": "known1hop/falseedge G in {c,m,t} -> fold (or fold:2rel when G=t,B=b2), N=pr",
    "I2": "twohop G=m -> single relation matching A00",
    "I3": "known1hop AB=a0 SC in {gat,mean,gv2} -> gat on fold and fold:2rel (A3_I3_B2=1 default)",
    "I4": "G=true on noise -> none",
    "I5": "G=true on known1hop signal -> fold",
    "I6": "known1hop NC1 -> none",
    "I7": "G=zero -> N,AB,SC,H,B,EA,EW,TC inert",
    "I8": "G=none -> N,AB,SC,H,B,EA,EW inert",
})

_COMBINATION_DEFS_META: Mapping[str, str] = MappingProxyType({
    "root_transform": "one root Linear(d_in, d_out) per graph layer; basis-composed under B=b2",
    "one_rel_gat": "RGATStack if AB=a0 else CrossRelationStack(abstain=True)",
    "two_rel_pr_abstain": "one abstain slot per (target, relation) group",
    "SC=mean": "1/deg over live in-edges; AB and EA not run",
    "SC=sig": "sigmoid per edge, no normalisation; N and AB not run; EA adds pre-sigmoid",
    "E=dir": "h0 width 31; layer1 31->d; skip 31; NE width 31; RN before lag stack",
    "skipped_graph_states": "h1 and h2 are zeros of width d (never zeros_like(h0))",
    "R=gam": "I=i3 not run; S=w* includes out.weight and gamma; S=s0 keeps gamma no-decay",
    "R=rml": "I=i3, S=w*, S=xs act on both output layers / summed graph term",
    "RN=r1": "value channel 0 only; sd < 1e-8 -> 0; presence mask from raw channel 1",
    "AN_x_xs": "inner split rebuilds anchor from its four training parts only",
})


def make_levels(base: Mapping[str, str] = V1, **overrides: str) -> dict[str, str]:
    """Build a full 18-factor level mapping starting from ``base``."""
    out = dict(base)
    out.update(overrides)
    for fac in FACTOR_ORDER:
        if fac not in out or out[fac] not in FACTORS[fac]:
            raise ValueError(f"invalid level for factor {fac!r}: {out.get(fac)!r}")
    return out


def canonicalize(levels: Mapping[str, str]) -> dict[str, str]:
    """Apply cell-level definitional collapse rules C1-C5."""
    c = make_levels(levels)
    if c["G"] in ("none", "zero"):
        c.update(_GRAPH_INERT)
        if c["G"] == "zero":
            c["TC"] = "t0"
    if c["G"] != "t":
        c["N"] = "pr"
        c["B"] = "b0"
    if c["SC"] == "sig":
        c["N"] = "pr"
        c["AB"] = "a0"
    if c["SC"] == "mean":
        c["AB"] = "a0"
        c["EA"] = "e0"
    if c["R"] == "gam":
        c["I"] = "z"
    return c


def level_not_run(levels: Mapping[str, str]) -> tuple[str, ...]:
    """Return factors in ``FACTOR_ORDER`` collapsed to base by C1-C5."""
    can = canonicalize(levels)
    return tuple(k for k in FACTOR_ORDER if levels[k] != can[k])


def canonical_string(levels: Mapping[str, str], *, sample_size: int = 109) -> str:
    """Return canonical identity string ``X.<E>...<RN>`` with ``@b218``/``@b436`` suffix."""
    if sample_size not in SAMPLE_SIZES:
        raise ValueError(f"invalid sample_size {sample_size!r}; expected one of {SAMPLE_SIZES}")
    can = canonicalize(levels)
    base = "X." + ".".join(can[k] for k in FACTOR_ORDER)
    return base if sample_size == 109 else f"{base}@b{sample_size}"


def tuple_id(canonical_str: str) -> str:
    """Full 64-hex SHA-256 digest of a canonical identity string."""
    return hashlib.sha256(canonical_str.encode("utf-8")).hexdigest()


def matched_v1(levels: Mapping[str, str]) -> dict[str, str]:
    """Reset architecture factors to v1 while keeping graph factors, then canonicalize."""
    merged = dict(levels)
    for fac in ARCH_FACTORS:
        merged[fac] = V1[fac]
    return canonicalize(merged)


def primary_control_for(generator: str) -> str:
    """Return the primary gate control cell name for ``generator``."""
    controls = APPLICABILITY_A3["primary_controls"]
    if not isinstance(controls, Mapping) or generator not in controls:
        raise ValueError(f"unknown generator: {generator!r}")
    return str(controls[generator])


def head_only_control(an_level: str) -> str:
    """Return the head-only control rule for anchor level ``an_level``."""
    mapping = APPLICABILITY_A3["head_only_by_an"]
    if not isinstance(mapping, Mapping) or an_level not in mapping:
        raise ValueError(f"unknown anchor level: {an_level!r}")
    return str(mapping[an_level])


def anchor_distance(levels: Mapping[str, str]) -> int:
    """Hamming distance from the nearer anchor (``V1`` or ``P11``)."""
    d_v1 = sum(levels[k] != V1[k] for k in FACTOR_ORDER)
    d_p11 = sum(levels[k] != P11[k] for k in FACTOR_ORDER)
    return min(d_v1, d_p11)


@dataclass(frozen=True, slots=True)
class FitKey:
    """Fit-key tuple without seed; ``repeat`` separates T1's G20 twohop repeat execution."""

    sample_size: int
    generator: str
    regime: str
    kind: str
    model_cfg: str
    edge_token: str
    draw: int = 0
    inner_split: int = -1
    repeat: int = 0

    def base_key(self) -> FitKey:
        """Return deduplicated fit key with ``repeat=0``."""
        if self.repeat == 0:
            return self
        return FitKey(
            self.sample_size,
            self.generator,
            self.regime,
            self.kind,
            self.model_cfg,
            self.edge_token,
            self.draw,
            self.inner_split,
            0,
        )


@dataclass(frozen=True, slots=True)
class CellKeyExpansion:
    """Fit keys expanded for one cell over one or more generators."""

    own: tuple[FitKey, ...]
    required: tuple[FitKey, ...]
    controls: tuple[FitKey, ...]
    cuts: tuple[FitKey, ...]

    def all_keys(self) -> tuple[FitKey, ...]:
        """All emitted keys (own, required, and controls; cuts are included in required)."""
        return (*self.own, *self.required, *self.controls)


@dataclass(frozen=True)
class CellEntry:
    """One deterministic entry yielded by ``iter_tier``."""

    tier: str
    index: int
    name: str
    canonical_str: str
    tuple_id: str
    levels: Mapping[str, str]
    status: str
    sample_size: int
    generators: tuple[str, ...]
    executable: bool
    kind: str
    anchor: str | None = None
    design_row: int | None = None
    level_not_run: tuple[str, ...] = ()
    t1_cuts: tuple[str, ...] = ()


@dataclass(frozen=True)
class _T1Spec:
    name: str
    status: str
    levels: Mapping[str, str] | None
    generators: tuple[str, ...]
    cuts: tuple[str, ...]


_T1_SPECS: tuple[_T1Spec, ...] = (
    _T1Spec("A00", "control", make_levels(G="m"), _ARCH_GENERATORS, ("NC1",)),
    _T1Spec("A0M", "candidate", make_levels(G="m", S="xs"), _ARCH_GENERATORS, ()),
    _T1Spec("A0R", "candidate", make_levels(G="m", S="xr"), _ARCH_GENERATORS, ()),
    _T1Spec("A0W", "candidate", make_levels(G="m", S="w1"), _ARCH_GENERATORS, ("NC1",)),
    _T1Spec("A0S", "candidate", make_levels(G="m", E="stc"), _ARCH_GENERATORS, ("NC1",)),
    _T1Spec("A0H", "candidate", make_levels(G="m", R="hop"), _ARCH_GENERATORS, ("NC1",)),
    _T1Spec("A10", "candidate", make_levels(G="m", E="l6"), _ARCH_GENERATORS, ("NC1",)),
    _T1Spec("A01", "candidate", make_levels(G="m", R="lin"), _ARCH_GENERATORS, ("NC1",)),
    _T1Spec("A11", "candidate", make_levels(G="m", E="l6", R="lin"), _ARCH_GENERATORS, ("NC1",)),
    _T1Spec("A11v", "candidate", make_levels(G="m", E="l1", R="lin"), _ARCH_GENERATORS, ("NC1",)),
    _T1Spec("A11g", "candidate", make_levels(G="m", E="l6", R="gam"), _ARCH_GENERATORS, ("NC1",)),
    _T1Spec("A1M", "candidate", make_levels(G="m", E="l6", R="lin", S="xs"), _ARCH_GENERATORS, ()),
    _T1Spec("R1", "reference", None, _ARCH_GENERATORS, ()),
    _T1Spec("G00", "control", make_levels(G="c"), _GRAPH_GENERATORS, ()),
    _T1Spec("Gq10", "candidate", make_levels(G="q"), ("screened",), ()),
    _T1Spec("G20", "candidate", make_levels(G="m"), _GRAPH_GENERATORS, ("NC2",)),
    _T1Spec("G10", "candidate", make_levels(G="t"), _GRAPH_GENERATORS, ("NC2",)),
    _T1Spec("G1X", "candidate", make_levels(G="t", N="x"), _GRAPH_GENERATORS, ("NC2",)),
    _T1Spec("G01", "candidate", make_levels(G="c", AB="a1"), _GRAPH_GENERATORS, ()),
    _T1Spec("G11", "candidate", make_levels(G="t", N="x", AB="a1"), _GRAPH_GENERATORS, ("NC2",)),
    _T1Spec("P11", "candidate", make_levels(P11), T1_GENERATORS, ("NC1", "NC2")),
    _T1Spec("PL0", "candidate", make_levels(P11, G="c", N="pr", AB="a0"), _GRAPH_GENERATORS, ("NC1",)),
    _T1Spec("S-d32", "secondary", make_levels(P11, D="d32"), T1_GENERATORS, ()),
    _T1Spec("S-h2", "secondary", make_levels(P11, H="h2c"), T1_GENERATORS, ()),
    _T1Spec("S-b2", "secondary", make_levels(P11, B="b2"), T1_GENERATORS, ()),
    _T1Spec("S-ea", "secondary", make_levels(P11, EA="e1"), ("screened",), ()),
    _T1Spec("S-direct", "secondary", make_levels(P11, E="dir"), T1_GENERATORS, ()),
    _T1Spec("S-anchor", "secondary", make_levels(P11, AN="frz"), T1_GENERATORS, ()),
    _T1Spec("S-mlp", "secondary", make_levels(P11, R="rml"), T1_GENERATORS, ()),
)


def _edge_token_twohop(regime: str, g_level: str, *, cut: str | None) -> str | None:
    if g_level in _SCREENED_ONLY_G:
        return None
    if g_level == "true":
        return "none" if regime == "noise" else "true"
    if g_level == "rand":
        return "rand"
    return f"{g_level}|{cut}" if cut else g_level


def edge_token(
    gen: str,
    regime: str,
    g_level: str,
    *,
    b2: bool,
    cut: str | None = None,
) -> str | None:
    """Edge-set token actually fitted on ``(gen, regime)``, or ``None`` if not applicable."""
    if g_level in ("zero", "none"):
        return g_level
    if gen in ("known1hop", "falseedge"):
        return _edge_token_single_hop(gen, regime, g_level, b2=b2, cut=cut)
    if gen == "twohop":
        return _edge_token_twohop(regime, g_level, cut=cut)
    return "none" if (g_level == "true" and regime == "noise") else g_level


def _edge_token_single_hop(
    gen: str,
    regime: str,
    g_level: str,
    *,
    b2: bool,
    cut: str | None,
) -> str | None:
    if g_level in _SCREENED_ONLY_G:
        return None
    if g_level == "true":
        if regime == "noise":
            return "none"
        return "fold" if gen == "known1hop" else "nbr_only"
    if g_level == "rand":
        return "rand"
    if cut == "NC1":
        return "none"
    return "fold:2rel" if (g_level == "t" and b2) else "fold"


def unit_cfg(
    levels: Mapping[str, str],
    gen: str,
    tok: str,
    *,
    i3_at_b2: bool = A3_I3_B2,
) -> dict[str, str]:
    """Effective fitted model configuration (without ``G``) after generator collapse rules."""
    u = canonicalize(levels)
    u.pop("G")
    if u["S"] == "xr":
        u["S"] = "xs"
    if tok == "zero":
        u.update(_GRAPH_INERT)
        u["TC"] = "t0"
    elif tok == "none":
        u.update(_GRAPH_INERT)
    if gen not in SCREENED_LIKE:
        u["EA"] = "e0"
        u["EW"] = "u0"
    if tok not in ("t", "t|NC1", "t|NC2", "fold:2rel"):
        u["N"] = "pr"
    if tok in ("fold", "fold:2rel"):
        # Identity I1: one non-empty relation makes cross-relation identical to per-relation.
        u["N"] = "pr"
    i3_tok = tok == "fold" or (i3_at_b2 and tok == "fold:2rel")
    if gen == "known1hop" and i3_tok and u["AB"] == "a0" and u["SC"] in ("gat", "mean", "gv2"):
        # Identity I3: single in-edge without abstain puts weight 1 under all three scorers.
        u["SC"] = "gat"
    return u


def _cfg_string(cfg: Mapping[str, str]) -> str:
    return ".".join(cfg[k] for k in FACTOR_ORDER if k != "G")


def t2a_cuts(levels: Mapping[str, str], gen: str, regime: str) -> tuple[str, ...]:
    """Required cuts for a T2a cell on ``(gen, regime)``."""
    if gen != "twohop" or regime != "strong" or levels["G"] not in ("c", "m", "t"):
        return ()
    return ("NC1", "NC2") if levels["G"] in ("m", "t") else ("NC1",)


def required_cuts_for(cell: CellEntry, gen: str, regime: str) -> tuple[str, ...]:
    """Return required cut names for ``cell`` on ``(gen, regime)``."""
    if regime != "strong":
        return ()
    if cell.tier == "T1":
        if not cell.t1_cuts:
            return ()
        if cell.name in ("P11", "PL0") or cell.name.startswith("G"):
            return cell.t1_cuts if gen == "twohop" else ()
        return cell.t1_cuts if gen in _ARCH_NC1_GENS else ()
    if cell.tier == "T2a":
        return t2a_cuts(cell.levels, gen, regime)
    return ()


class CellFitKeyOptions(TypedDict, total=False):
    sample_size: int
    cuts: Sequence[str]
    repeat: int
    i3_at_b2: bool


def cell_fit_keys(
    levels: Mapping[str, str],
    gen: str,
    regime: str,
    **kwargs: Unpack[CellFitKeyOptions],
) -> tuple[tuple[FitKey, ...], tuple[FitKey, ...]] | None:
    """Return ``(own, required)`` fit keys for one factorial tuple on one ``(gen, regime)``."""
    sample_size = int(kwargs.get("sample_size", 109))
    cuts = tuple(kwargs.get("cuts", ()))
    repeat = int(kwargs.get("repeat", 0))
    i3_at_b2 = bool(kwargs.get("i3_at_b2", A3_I3_B2))
    b2 = levels["B"] == "b2"
    tok = edge_token(gen, regime, levels["G"], b2=b2)
    if tok is None:
        return None
    u = unit_cfg(levels, gen, tok, i3_at_b2=i3_at_b2)
    draws: tuple[int, ...] = tuple(range(DRAWS)) if levels["G"] in RANDOM_G else (0,)
    own: list[FitKey] = []
    req: list[FitKey] = []
    if u["S"] == "xs":
        base = _cfg_string({**u, "S": "s0"})
        own.extend(
            FitKey(sample_size, gen, regime, "inner", base, tok, d, k, repeat)
            for d in draws
            for k in range(XFIT_FOLDS)
        )
        req.extend(
            FitKey(sample_size, gen, regime, "full", base, tok, d, -1, 0) for d in draws
        )
    else:
        own.extend(
            FitKey(sample_size, gen, regime, "full", _cfg_string(u), tok, d, -1, repeat)
            for d in draws
        )
    for cut in cuts:
        ct = edge_token(gen, regime, levels["G"], b2=b2, cut=cut)
        if ct is None:
            raise ValueError(f"cut {cut!r} undefined for G={levels['G']!r} on {gen!r}")
        cu = unit_cfg(levels, gen, ct, i3_at_b2=i3_at_b2)
        cc = _cfg_string({**cu, "S": "s0"}) if u["S"] == "xs" else _cfg_string(cu)
        req.append(FitKey(sample_size, gen, regime, "full", cc, ct, 0, -1, 0))
    return tuple(own), tuple(req)


def _assert_same_generator(keys: Sequence[FitKey], gen: str) -> None:
    for key in keys:
        if key.generator != gen:
            raise ValueError(
                f"cross-generator key violation: expected generator={gen!r}, got {key!r}"
            )


def _expand_factorial_for_gen(
    cell: CellEntry,
    gen: str,
    *,
    include_controls: bool,
    i3_at_b2: bool,
) -> CellKeyExpansion:
    own: list[FitKey] = []
    req: list[FitKey] = []
    ctrl: list[FitKey] = []
    cut_keys: list[FitKey] = []
    is_g20_repeat = cell.tier == "T1" and cell.name == "G20" and gen == "twohop"
    rep = 1 if is_g20_repeat else 0

    for regime in REGIMES:
        cuts = required_cuts_for(cell, gen, regime)
        pair = cell_fit_keys(
            cell.levels,
            gen,
            regime,
            sample_size=cell.sample_size,
            cuts=cuts,
            repeat=rep,
            i3_at_b2=i3_at_b2,
        )
        if pair is None:
            continue
        o_keys, r_keys = pair
        own.extend(o_keys)
        req.extend(r_keys)
        if cuts:
            cut_keys.extend(r_keys[-len(cuts) :])
        if include_controls:
            mv = matched_v1(cell.levels)
            rm = cell_fit_keys(
                mv, gen, regime, sample_size=cell.sample_size, i3_at_b2=i3_at_b2
            )
            if rm is not None:
                ctrl.extend(rm[0])
                ctrl.extend(rm[1])
            if cell.levels["AN"] == "rjt":
                ctrl.append(FitKey(cell.sample_size, gen, regime, "head", "rjt", "-", 0, -1, 0))

    expanded = CellKeyExpansion(tuple(own), tuple(req), tuple(ctrl), tuple(cut_keys))
    _assert_same_generator(expanded.all_keys(), gen)
    return expanded


def expand_cell_keys(
    cell: CellEntry,
    *,
    generators: Sequence[str] | None = None,
    include_controls: bool = True,
    i3_at_b2: bool = A3_I3_B2,
) -> CellKeyExpansion:
    """Expand ``cell`` into ``(own, required, controls, cuts)`` fit keys, checking panel isolation."""
    target_gens = cell.generators if generators is None else tuple(generators)
    if cell.kind == "reference_r1":
        return CellKeyExpansion((), (), (), ())
    if cell.kind == "gonly":
        anchor = cell.anchor or "v1"
        own = tuple(
            FitKey(cell.sample_size, gen, reg, "gonly", anchor, "-", 0, -1, 0)
            for gen in target_gens
            for reg in REGIMES
        )
        return CellKeyExpansion(own, (), (), ())

    own_all: list[FitKey] = []
    req_all: list[FitKey] = []
    ctrl_all: list[FitKey] = []
    cuts_all: list[FitKey] = []
    for gen in target_gens:
        part = _expand_factorial_for_gen(
            cell, gen, include_controls=include_controls, i3_at_b2=i3_at_b2
        )
        own_all.extend(part.own)
        req_all.extend(part.required)
        ctrl_all.extend(part.controls)
        cuts_all.extend(part.cuts)
    return CellKeyExpansion(tuple(own_all), tuple(req_all), tuple(ctrl_all), tuple(cuts_all))


def applicability_for_cell(cell: CellEntry) -> dict[str, object]:
    """Return A3 applicability metadata (generators, controls, gates, status) for ``cell``."""
    gen_map: dict[str, str] = {}
    for gen in A3_GENERATORS:
        if cell.kind in ("reference_r1", "gonly"):
            gen_map[gen] = "applicable" if gen in cell.generators else "not_applicable"
        else:
            tok = edge_token(gen, "strong", cell.levels["G"], b2=cell.levels["B"] == "b2")
            gen_map[gen] = "applicable" if (gen in cell.generators and tok is not None) else "not_applicable"

    if cell.kind in ("reference_r1", "gonly"):
        gates = dict.fromkeys(("N1", "N2", "L-strong", "H-moderate", "Path", "Bypass"), "not_applicable")
        return {
            "cell": cell.name,
            "tier": cell.tier,
            "status": cell.status,
            "legacy_candidate": False,
            "generators": gen_map,
            "gates": gates,
        }

    if cell.tier == "T2a":
        cuts_two = t2a_cuts(cell.levels, "twohop", "strong")
        path_state = "applicable" if cuts_two else "not_applicable"
        bypass_state = "applicable" if cuts_two else "not_applicable"
    elif cell.tier == "T1":
        path_state = "applicable" if cell.t1_cuts else "not_applicable"
        bypass_state = "applicable" if "NC1" in cell.t1_cuts else "not_applicable"
    else:
        path_state = "not_run"
        bypass_state = "not_run"

    gates = {
        "N1": "applicable",
        "N2": "applicable",
        "L-strong": "applicable",
        "H-moderate": "applicable",
        "Path": path_state,
        "Bypass": bypass_state,
    }
    return {
        "cell": cell.name,
        "tier": cell.tier,
        "status": cell.status,
        "legacy_candidate": cell.tier == "T1" and cell.status == "candidate",
        "generators": gen_map,
        "primary_controls": {g: primary_control_for(g) for g in A3_GENERATORS},
        "matched_v1": canonical_string(matched_v1(cell.levels), sample_size=cell.sample_size),
        "p11": canonical_string(P11, sample_size=cell.sample_size),
        "head_only": head_only_control(cell.levels["AN"]),
        "gates": gates,
    }


def _popcount_parity(arr: np.ndarray) -> np.ndarray:
    out = np.zeros_like(arr)
    cur = arr.copy()
    while cur.any():
        out ^= cur & 1
        cur >>= 1
    return out


@lru_cache(maxsize=1)
def t3_design_columns() -> Mapping[str, np.ndarray]:
    """Generate the 4,096-row T3 symbol index arrays from the published 12-bit masks."""
    u = np.arange(4096, dtype=np.int64)
    cols: dict[str, np.ndarray] = {}
    for fac, masks in T3_MASKS.items():
        col = np.zeros(4096, dtype=np.int64)
        for bit_idx, mask_bits in enumerate(masks):
            col += _popcount_parity(u & int(mask_bits, 2)) << bit_idx
        col.setflags(write=False)
        cols[fac] = col
    return MappingProxyType(cols)


def verify_t3_strength(
    cols: Mapping[str, np.ndarray],
    rows: Sequence[int] | np.ndarray,
    factors: Sequence[str],
    k: int,
) -> bool:
    """Return True iff every ``k``-subset of ``factors`` is balanced on ``rows``."""
    row_idx = np.asarray(rows, dtype=np.int64)
    n_rows = len(row_idx)
    for sub in itertools.combinations(factors, k):
        key = np.zeros(n_rows, dtype=np.int64)
        card = 1
        for fac in sub:
            key = key * (1 << _T3_DIM[fac]) + cols[fac][row_idx]
            card *= 1 << _T3_DIM[fac]
        cnt = np.bincount(key, minlength=card)
        if int(cnt.min()) != int(cnt.max()):
            return False
    return True


def _build_t1_entries() -> tuple[CellEntry, ...]:
    out: list[CellEntry] = []
    for idx, spec in enumerate(_T1_SPECS):
        if spec.levels is None:
            cstr = spec.name
            out.append(
                CellEntry(
                    tier="T1",
                    index=idx,
                    name=spec.name,
                    canonical_str=cstr,
                    tuple_id=tuple_id(cstr),
                    levels=MappingProxyType({}),
                    status=spec.status,
                    sample_size=109,
                    generators=spec.generators,
                    executable=True,
                    kind="reference_r1",
                    t1_cuts=spec.cuts,
                )
            )
            continue
        can = canonicalize(spec.levels)
        cstr = canonical_string(can)
        out.append(
            CellEntry(
                tier="T1",
                index=idx,
                name=spec.name,
                canonical_str=cstr,
                tuple_id=tuple_id(cstr),
                levels=MappingProxyType(can),
                status=spec.status,
                sample_size=109,
                generators=spec.generators,
                executable=True,
                kind="t1",
                level_not_run=level_not_run(spec.levels),
                t1_cuts=spec.cuts,
            )
        )
    return tuple(out)


def _build_t2_entries(tier: str, gcfg: Sequence[tuple[str, str, str]]) -> tuple[CellEntry, ...]:
    seen: dict[str, dict[str, str]] = {}
    for e, r, s, (g, n, ab) in itertools.product(FACTORS["E"], FACTORS["R"], FACTORS["S"], gcfg):
        can = canonicalize(make_levels(E=e, R=r, S=s, G=g, N=n, AB=ab))
        cstr = canonical_string(can)
        if cstr not in seen:
            seen[cstr] = can
    entries: list[CellEntry] = []
    for idx, (cstr, can) in enumerate(seen.items()):
        entries.append(
            CellEntry(
                tier=tier,
                index=idx,
                name=cstr,
                canonical_str=cstr,
                tuple_id=tuple_id(cstr),
                levels=MappingProxyType(can),
                status="exploratory",
                sample_size=109,
                generators=A3_GENERATORS,
                executable=False,
                kind="factorial",
            )
        )
    return tuple(entries)


def _build_t3_entries() -> tuple[CellEntry, ...]:
    cols = t3_design_columns()
    entries: list[CellEntry] = []
    for row_idx in range(4096):
        raw = dict(V1)
        for fac in T3_MASKS:
            sym = int(cols[fac][row_idx])
            table = T3_SYMBOLS.get(fac, FACTORS.get(fac))
            if table is None:
                raise ValueError(f"missing symbol table for {fac!r}")
            lv = table[sym]
            if fac == "GN":
                pair = lv
                if not isinstance(pair, tuple):
                    raise TypeError(f"expected GN tuple, got {pair!r}")
                raw["G"], raw["N"] = str(pair[0]), str(pair[1])
            else:
                raw[fac] = str(lv)
        can = canonicalize(raw)
        cstr = canonical_string(can)
        entries.append(
            CellEntry(
                tier="T3",
                index=row_idx,
                name=cstr,
                canonical_str=cstr,
                tuple_id=tuple_id(cstr),
                levels=MappingProxyType(can),
                status="exploratory",
                sample_size=109,
                generators=A3_GENERATORS,
                executable=False,
                kind="factorial",
                design_row=row_idx,
                level_not_run=level_not_run(raw),
            )
        )
    return tuple(entries)


def _build_t4a_entries(known_ids: frozenset[str]) -> tuple[CellEntry, ...]:
    shell: dict[str, dict[str, str]] = {}
    for anchor in (V1, P11):
        for fac, levels in FACTORS.items():
            for val in levels:
                can = canonicalize(make_levels(anchor, **{fac: val}))
                cstr = canonical_string(can)
                if cstr not in known_ids and cstr not in shell:
                    shell[cstr] = can
    entries: list[CellEntry] = []
    for idx, (cstr, can) in enumerate(shell.items()):
        entries.append(
            CellEntry(
                tier="T4a",
                index=idx,
                name=cstr,
                canonical_str=cstr,
                tuple_id=tuple_id(cstr),
                levels=MappingProxyType(can),
                status="exploratory",
                sample_size=109,
                generators=A3_GENERATORS,
                executable=False,
                kind="factorial",
            )
        )
    for anchor_name in ("v1", "P11"):
        name = f"C-gonly@{anchor_name}"
        entries.append(
            CellEntry(
                tier="T4a",
                index=len(entries),
                name=name,
                canonical_str=name,
                tuple_id=tuple_id(name),
                levels=MappingProxyType({}),
                status="reference",
                sample_size=109,
                generators=A3_GENERATORS,
                executable=False,
                kind="gonly",
                anchor=anchor_name,
            )
        )
    return tuple(entries)


@lru_cache(maxsize=1)
def _base_tiers() -> Mapping[str, tuple[CellEntry, ...]]:
    t1 = _build_t1_entries()
    t2a = _build_t2_entries("T2a", GCFG_A)
    t2b = _build_t2_entries("T2b", GCFG_B)
    t3 = _build_t3_entries()
    known = frozenset(
        c.canonical_str
        for grp in (t1, t2a, t2b, t3)
        for c in grp
        if c.kind not in ("reference_r1", "gonly")
    )
    t4a = _build_t4a_entries(known)
    return MappingProxyType({"T1": t1, "T2a": t2a, "T2b": t2b, "T3": t3, "T4a": t4a})


def _sample_size_block_entries(
    tier: str,
    sources: Sequence[CellEntry],
) -> tuple[CellEntry, ...]:
    unique_src: list[CellEntry] = []
    seen: set[str] = set()
    for cell in sources:
        if cell.kind == "reference_r1":
            continue
        if cell.canonical_str in seen:
            continue
        seen.add(cell.canonical_str)
        unique_src.append(cell)

    entries: list[CellEntry] = []
    for bsize in (218, 436):
        for cell in unique_src:
            if cell.kind == "gonly":
                cstr = f"{cell.name}@b{bsize}"
            else:
                cstr = canonical_string(cell.levels, sample_size=bsize)
            entries.append(
                CellEntry(
                    tier=tier,
                    index=len(entries),
                    name=cstr,
                    canonical_str=cstr,
                    tuple_id=tuple_id(cstr),
                    levels=cell.levels,
                    status=cell.status if cell.kind == "gonly" else "exploratory",
                    sample_size=bsize,
                    generators=A3_GENERATORS,
                    executable=False,
                    kind="gonly" if cell.kind == "gonly" else "factorial",
                    anchor=cell.anchor,
                    design_row=cell.design_row,
                    level_not_run=cell.level_not_run,
                )
            )
    return tuple(entries)


@lru_cache(maxsize=1)
def _t4b_t4c_tiers() -> Mapping[str, tuple[CellEntry, ...]]:
    base = _base_tiers()
    t4b = _sample_size_block_entries("T4b", (*base["T1"], *base["T2a"], *base["T2b"]))
    t4c = _sample_size_block_entries("T4c", (*base["T3"], *base["T4a"]))
    return MappingProxyType({"T4b": t4b, "T4c": t4c})


@lru_cache(maxsize=1)
def earlier_tier_canonical_strings() -> frozenset[str]:
    """Bounded set of the 8,453 canonical factorial IDs covered by T1-T4a."""
    base = _base_tiers()
    return frozenset(
        c.canonical_str
        for tier in A3_BASE_TIERS
        for c in base[tier]
        if c.kind not in ("reference_r1", "gonly")
    )


def _with_twins(cells: Mapping[str, Mapping[str, str]]) -> dict[str, dict[str, str]]:
    out = {k: dict(v) for k, v in cells.items()}
    for name, lv in cells.items():
        out.setdefault(f"{name}~zero", make_levels(lv, G="zero"))
    return out


A11T: Mapping[str, str] = MappingProxyType(make_levels(E="l6", R="lin", G="t"))

A4_COVERAGE: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "H1": ("H*.E=dir",),
    "H2": ("H*", "H*.E=l6"),
    "H3": ("H*.RN=r1",),
    "H4": ("H*",),
    "H5": ("H*-G", "v1+G"),
    "H6": ("H*-AB", "v1+AB"),
    "H7": ("H*-N", "v1+N"),
    "H8": ("H*.D=d24", "H*.D=d32"),
    "H9": ("H*.H=h2c", "H*.H=h2a", "H*.H=h2g"),
    "H10": ("H*-B", "v1+B"),
    "H11": ("H*-EA", "v1+EA"),
    "H12": ("H*-AN", "v1+AN", "H*.AN=frz", "H*.AN=rfz"),
    "H14": ("H*.R=gam",),
    "H15": ("H*.W=p10", "H*.W=p30"),
    "H16": (),
    "H19": ("H*.G=c", "H*.G=none", "H*.G=zero"),
    "H20": ("H*.R=rml",),
    "H22": ("H*.G=q",),
    "H24": ("H24.w1", "H24.w10", "H24.w100", "H24.xs"),
    "H26": ("H*.G=q", "H*.G=m"),
    "H31": ("H*.EW=u1",),
    "J2": ("v1.G=m", "A10.G=m", "A01.G=m", "A11.G=m"),
    "J4": ("A11.G=t", "v1.G=t"),
    "J5": ("A11.G=t.x.a1.gat.e1",),
    "J13": ("A11.G=true", "A11.G=none", "A11.G=zero"),
    "J15": ("A11.G=none",),
    "J18": ("A11.G=k2", "A11.G=k3"),
    "J19": ("A11.G=rk2", "A11.G=rk3"),
    "J20": ("A11.G=rand",),
    "J21": ("A11.G=t.pr.a0.mean.e0", "A11.G=t.pr.a0.gv2.e0"),
    "J22": ("A11t.AN=rfz", "A11t.AN=rjt"),
    "J26": ("A11t.NE=n1",),
    "J27": ("A11t.RN=r1",),
})


def package_h_named_cells() -> Mapping[str, dict[str, str]]:
    """Return the 84 named Package H cells (H*, loo/aoi, variants, H24.xs, per-cell Arm 5 twins)."""
    cells: dict[str, dict[str, str]] = {"H*": make_levels(HSTAR)}
    for fac in H_CHOICES:
        cells[f"H*-{fac}"] = make_levels(HSTAR, **{fac: V1[fac]})
        add: dict[str, str] = {fac: HSTAR[fac]}
        if fac in H_NEEDS_T:
            add["G"] = "t"
        cells[f"v1+{fac}"] = make_levels(V1, **add)
    cells["v1+G=t"] = make_levels(V1, G="t")
    for fac, vals in _H_VARIANTS.items():
        for val in vals:
            cells[f"H*.{fac}={val}"] = make_levels(HSTAR, **{fac: val})
    for s_val in ("w1", "w10", "w100", "xs"):
        cells[f"H24.{s_val}"] = make_levels(HSTAR, R="mlp", S=s_val)
    for g_val in ("c", "none", "zero", "q", "m"):
        cells[f"H*.G={g_val}"] = make_levels(HSTAR, G=g_val)
    return _with_twins(cells)


def package_j_named_cells() -> Mapping[str, dict[str, str]]:
    """Return the 248 named Package J cells (arch x edge set, attn/EA, anchors/NE/RN, per-cell twins)."""
    cells: dict[str, dict[str, str]] = {}
    for arch_name, (e_val, r_val) in _J_ARCHS.items():
        for g_val in FACTORS["G"]:
            cells[f"{arch_name}.G={g_val}"] = make_levels(E=e_val, R=r_val, G=g_val)
    for g_val, n_val, ab_val, sc_val, ea_val in itertools.product(
        ("c", "t"), FACTORS["N"], FACTORS["AB"], FACTORS["SC"], FACTORS["EA"]
    ):
        key = f"A11.G={g_val}.{n_val}.{ab_val}.{sc_val}.{ea_val}"
        cells[key] = make_levels(E="l6", R="lin", G=g_val, N=n_val, AB=ab_val, SC=sc_val, EA=ea_val)
    anchor_bases = {
        "v1": dict(V1),
        "A11m": make_levels(E="l6", R="lin", G="m"),
        "A11t": make_levels(E="l6", R="lin", G="t"),
    }
    for base_name, base_lv in anchor_bases.items():
        for fac, val in (("AN", "rfz"), ("AN", "rjt"), ("NE", "n1"), ("RN", "r1")):
            cells[f"{base_name}.{fac}={val}"] = make_levels(base_lv, **{fac: val})
    return _with_twins(cells)


def _dedup_package_entries(
    tier: str, named_cells: Mapping[str, Mapping[str, str]]
) -> tuple[CellEntry, ...]:
    seen: dict[str, tuple[dict[str, str], tuple[str, ...]]] = {}
    for raw in named_cells.values():
        can = canonicalize(raw)
        cstr = canonical_string(can)
        if cstr not in seen:
            seen[cstr] = (can, level_not_run(raw))
    return tuple(
        CellEntry(
            tier=tier,
            index=idx,
            name=cstr,
            canonical_str=cstr,
            tuple_id=tuple_id(cstr),
            levels=MappingProxyType(can),
            status="exploratory",
            sample_size=109,
            generators=A3_GENERATORS,
            executable=True,
            kind="factorial",
            level_not_run=lnr,
        )
        for idx, (cstr, (can, lnr)) in enumerate(seen.items())
    )


def _build_pkg_h_b_entries() -> tuple[CellEntry, ...]:
    entries: list[CellEntry] = []
    for bsize in (218, 436):
        for base in (HSTAR, V1, A11T):
            for raw in (base, make_levels(base, G="zero")):
                can = canonicalize(raw)
                cstr = canonical_string(can, sample_size=bsize)
                entries.append(
                    CellEntry(
                        tier="PkgH-B",
                        index=len(entries),
                        name=cstr,
                        canonical_str=cstr,
                        tuple_id=tuple_id(cstr),
                        levels=MappingProxyType(can),
                        status="exploratory",
                        sample_size=bsize,
                        generators=A3_GENERATORS,
                        executable=True,
                        kind="factorial",
                        level_not_run=level_not_run(raw),
                    )
                )
    return tuple(entries)


def _build_a4_replication_entries(
    t1: Sequence[CellEntry],
    pkg_h: Sequence[CellEntry],
    pkg_hb: Sequence[CellEntry],
    pkg_j: Sequence[CellEntry],
) -> tuple[CellEntry, ...]:
    seen: set[str] = set()
    entries: list[CellEntry] = []
    for cell in (*t1, *pkg_h, *pkg_hb, *pkg_j):
        if cell.kind == "reference_r1" or cell.canonical_str in seen:
            continue
        seen.add(cell.canonical_str)
        entries.append(
            CellEntry(
                tier=REPLICATION_TIER,
                index=len(entries),
                name=cell.canonical_str,
                canonical_str=cell.canonical_str,
                tuple_id=cell.tuple_id,
                levels=cell.levels,
                status="exploratory",
                sample_size=cell.sample_size,
                generators=A3_GENERATORS,
                executable=False,
                kind="factorial",
                level_not_run=cell.level_not_run,
            )
        )
    return tuple(entries)


@lru_cache(maxsize=1)
def _a4_tiers() -> Mapping[str, tuple[CellEntry, ...]]:
    pkg_h = _dedup_package_entries("PkgH", package_h_named_cells())
    pkg_hb = _build_pkg_h_b_entries()
    pkg_j = _dedup_package_entries("PkgJ", package_j_named_cells())
    a4_rep = _build_a4_replication_entries(_base_tiers()["T1"], pkg_h, pkg_hb, pkg_j)
    return MappingProxyType({
        "PkgH": pkg_h,
        "PkgH-B": pkg_hb,
        "PkgJ": pkg_j,
        REPLICATION_TIER: a4_rep,
    })


def _is_hex64(value: str) -> bool:
    return len(value) == 64 and all(ch in "0123456789abcdef" for ch in value)


@dataclass(frozen=True)
class LeadScope:
    """Per-lead replication scope and exact fit-key support (A4 rev 3 section 4.8.5)."""

    lead_id: str
    kind: str
    cell: str
    generator: str
    regime: str
    fit_keys: tuple[FitKey, ...]
    comparator: str | None = None


def _fit_keys_for_cell_scope(
    entry: CellEntry, gen: str, regimes: Sequence[str], *, i3_at_b2: bool = A3_I3_B2
) -> list[FitKey]:
    keys: dict[FitKey, None] = {}
    mv = matched_v1(entry.levels)
    prim = make_levels(G="m") if gen in ("known1hop", "falseedge") else make_levels(G="c")
    twin = canonicalize({**entry.levels, "G": "zero"})
    for reg in regimes:
        for lv in (entry.levels, mv, prim, twin):
            pair = cell_fit_keys(lv, gen, reg, sample_size=entry.sample_size, i3_at_b2=i3_at_b2)
            if pair is not None:
                for fk in (*pair[0], *pair[1]):
                    keys.setdefault(fk.base_key(), None)
        head_an = "rjt" if entry.levels["AN"] == "rjt" else "jnt"
        keys.setdefault(FitKey(entry.sample_size, gen, reg, "head", head_an, "-", 0, -1, 0), None)
        keys.setdefault(FitKey(entry.sample_size, gen, reg, "head", "jnt", "-", 0, -1, 0), None)
    return list(keys)


class _LeadScopeKwargs(TypedDict, total=False):
    comparator: str | None


def _collect_lead_fit_keys(
    pool: Mapping[str, CellEntry],
    cell: str,
    comparator: str | None,
    target_gens: tuple[str, ...],
    target_regimes: tuple[str, ...],
) -> tuple[FitKey, ...]:
    keys: dict[FitKey, None] = {}
    targets = (pool[cell],) if comparator is None else (pool[cell], pool[comparator])
    for gen in target_gens:
        for entry in targets:
            for fk in _fit_keys_for_cell_scope(entry, gen, target_regimes):
                keys.setdefault(fk, None)
    return tuple(keys)


def make_lead_scope(
    *,
    lead_id: str,
    kind: str,
    cell: str,
    generator: str,
    regime: str,
    **kwargs: Unpack[_LeadScopeKwargs],
) -> LeadScope:
    """Build a verified ``LeadScope`` with exact per-lead fit-key support for A4 rev 3."""
    comparator = kwargs.get("comparator")
    if not lead_id.strip():
        raise ValueError("lead_id must be non-empty")
    if kind not in ("cell", "effect"):
        raise ValueError(f"lead kind must be 'cell' or 'effect', got {kind!r}")
    if generator not in A3_GENERATORS:
        raise ValueError(f"unknown generator {generator!r}")
    if regime not in REGIMES:
        raise ValueError(f"unknown regime {regime!r}")

    pool = {c.canonical_str: c for c in _a4_tiers()[REPLICATION_TIER]}
    if cell not in pool:
        raise ValueError(f"unknown lead cell not in A4 replication pool: {cell!r}")
    if comparator is not None and comparator not in pool:
        raise ValueError(f"unknown comparator cell not in A4 replication pool: {comparator!r}")

    target_regimes: tuple[str, ...] = REGIMES if kind == "cell" else tuple(dict.fromkeys((regime, "noise")))
    target_gens: tuple[str, ...] = pool[cell].generators if kind == "cell" else (generator,)
    return LeadScope(
        lead_id=lead_id,
        kind=kind,
        cell=cell,
        generator=generator,
        regime=regime,
        fit_keys=_collect_lead_fit_keys(pool, cell, comparator, target_gens, target_regimes),
        comparator=comparator,
    )


@dataclass(frozen=True)
class SealedLeadList:
    """Committed lead list required before executing replication tier ``A4-Rep`` (seeds 21-30)."""

    leads: tuple[LeadScope, ...]
    pkgh_manifest_sha256: str
    pkgj_manifest_sha256: str
    approval_digest: str
    lead_list_sha256: str

    def support_fit_keys(self) -> frozenset[FitKey]:
        """Return the union of base fit keys (without seed) across all listed leads."""
        return frozenset(fk.base_key() for ld in self.leads for fk in ld.fit_keys)


def _lead_scope_payload(ld: LeadScope) -> dict[str, object]:
    return {
        "lead_id": ld.lead_id,
        "kind": ld.kind,
        "cell": ld.cell,
        "comparator": ld.comparator,
        "generator": ld.generator,
        "regime": ld.regime,
        "fit_keys": [
            [
                fk.sample_size,
                fk.generator,
                fk.regime,
                fk.kind,
                fk.model_cfg,
                fk.edge_token,
                fk.draw,
                fk.inner_split,
                fk.repeat,
            ]
            for fk in ld.fit_keys
        ],
    }


def _lead_list_digest(
    leads: Sequence[LeadScope],
    pkgh_manifest_sha256: str,
    pkgj_manifest_sha256: str,
    approval_digest: str,
) -> str:
    payload = {
        "pkgh_manifest_sha256": pkgh_manifest_sha256,
        "pkgj_manifest_sha256": pkgj_manifest_sha256,
        "approval_digest": approval_digest,
        "leads": [_lead_scope_payload(ld) for ld in sorted(leads, key=lambda x: x.lead_id)],
    }
    return hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


def _verify_lead_scope_fit_keys(ld: LeadScope) -> None:
    expected = make_lead_scope(
        lead_id=ld.lead_id,
        kind=ld.kind,
        cell=ld.cell,
        generator=ld.generator,
        regime=ld.regime,
        comparator=ld.comparator,
    )
    if ld.fit_keys != expected.fit_keys:
        raise ValueError(
            f"lead {ld.lead_id!r} fit_keys disagree with recomputed registry scope"
        )


def seal_lead_list(
    leads: Sequence[LeadScope],
    *,
    pkgh_manifest_sha256: str,
    pkgj_manifest_sha256: str,
    approval_digest: str,
) -> SealedLeadList:
    """Seal an A4 rev 3 lead list (empty list allowed) against both discovery manifests and approval."""
    for label, val in (
        ("pkgh_manifest_sha256", pkgh_manifest_sha256),
        ("pkgj_manifest_sha256", pkgj_manifest_sha256),
        ("approval_digest", approval_digest),
    ):
        if not _is_hex64(val):
            raise ValueError(f"{label} must be a 64-char lowercase hex digest, got {val!r}")
    ordered = tuple(sorted(leads, key=lambda ld: ld.lead_id))
    lead_ids = [ld.lead_id for ld in ordered]
    if len(set(lead_ids)) != len(lead_ids):
        raise ValueError("duplicate lead_id in lead list")
    for ld in ordered:
        _verify_lead_scope_fit_keys(ld)
    return SealedLeadList(
        leads=ordered,
        pkgh_manifest_sha256=pkgh_manifest_sha256,
        pkgj_manifest_sha256=pkgj_manifest_sha256,
        approval_digest=approval_digest,
        lead_list_sha256=_lead_list_digest(
            ordered, pkgh_manifest_sha256, pkgj_manifest_sha256, approval_digest
        ),
    )


def verify_sealed_lead_list(
    lead_list: SealedLeadList,
    *,
    expected_sha256: str | None = None,
    expected_approval_digest: str | None = None,
    expected_pkgh_sha256: str | None = None,
    expected_pkgj_sha256: str | None = None,
) -> None:
    """Verify integrity, approval, discovery manifest bindings, and scope of a sealed lead list."""
    for label, val in (
        ("pkgh_manifest_sha256", lead_list.pkgh_manifest_sha256),
        ("pkgj_manifest_sha256", lead_list.pkgj_manifest_sha256),
        ("approval_digest", lead_list.approval_digest),
        ("lead_list_sha256", lead_list.lead_list_sha256),
    ):
        if not _is_hex64(val):
            raise ValueError(f"invalid {label} in sealed lead list: {val!r}")
    expected = _lead_list_digest(
        lead_list.leads,
        lead_list.pkgh_manifest_sha256,
        lead_list.pkgj_manifest_sha256,
        lead_list.approval_digest,
    )
    if lead_list.lead_list_sha256 != expected:
        raise ValueError("sealed lead list SHA-256 mismatch")
    checks = (
        ("expected_sha256", expected_sha256, lead_list.lead_list_sha256),
        ("expected_approval_digest", expected_approval_digest, lead_list.approval_digest),
        ("expected_pkgh_sha256", expected_pkgh_sha256, lead_list.pkgh_manifest_sha256),
        ("expected_pkgj_sha256", expected_pkgj_sha256, lead_list.pkgj_manifest_sha256),
    )
    for label, want, actual in checks:
        if want is not None and actual != want:
            raise ValueError(f"sealed lead list {label} mismatch: {actual!r} != {want!r}")
    for ld in lead_list.leads:
        _verify_lead_scope_fit_keys(ld)


def build_replication_queue(
    *,
    lead_list: SealedLeadList | None = None,
    seeds: Sequence[int] = REPLICATION_SEEDS,
) -> tuple[tuple[int, CellEntry], ...]:
    """Build the seeds 21-30 replication queue; refuses to execute without a valid sealed lead list."""
    if lead_list is None:
        raise ValueError("replication tier A4-Rep refuses to execute without a sealed lead list")
    verify_sealed_lead_list(lead_list)
    if tuple(int(s) for s in seeds) != REPLICATION_SEEDS:
        raise ValueError(
            f"replication queue requires exact REPLICATION_SEEDS {REPLICATION_SEEDS}, got {tuple(seeds)}"
        )
    if not lead_list.leads:
        return ()
    lead_set = {ld.cell for ld in lead_list.leads}
    out: list[tuple[int, CellEntry]] = []
    for idx, cell in iter_tier(REPLICATION_TIER):
        if cell.canonical_str not in lead_set:
            continue
        out.append((
            idx,
            CellEntry(
                tier=cell.tier,
                index=cell.index,
                name=cell.name,
                canonical_str=cell.canonical_str,
                tuple_id=cell.tuple_id,
                levels=cell.levels,
                status=cell.status,
                sample_size=cell.sample_size,
                generators=cell.generators,
                executable=True,
                kind=cell.kind,
                level_not_run=cell.level_not_run,
            ),
        ))
    return tuple(out)


# ---- Bounded-memory T4d canonical-shell DP and unranking ----
# State tuple: (r_gam, g_cls, n_pr, ab_a0, sc_mean)
# g_cls: 0=other, 1=t, 2=none, 3=zero
_DfaState = tuple[bool, int, bool, bool, bool]
_DistState = tuple[int, int]
_INIT_DFA: _DfaState = (False, 0, True, True, False)
_INIT_DIST: _DistState = (0, 0)


def _next_dfa_sc(state: _DfaState, val: str) -> _DfaState | None:
    r_gam, g_cls, n_pr, ab_a0, _ = state
    invalid = (
        (g_cls in (2, 3) and val != "gat")
        or (val == "sig" and (not n_pr or not ab_a0))
        or (val == "mean" and not ab_a0)
    )
    return None if invalid else (r_gam, g_cls, True, True, val == "mean")


def _next_dfa_state(pos: int, state: _DfaState, val: str) -> _DfaState | None:
    r_gam, g_cls, n_pr, ab_a0, sc_mean = state
    res: _DfaState | None
    if pos == 1:
        res = (val == "gam", g_cls, n_pr, ab_a0, sc_mean)
    elif pos == 3:
        cls = 1 if val == "t" else (2 if val == "none" else (3 if val == "zero" else 0))
        res = (r_gam, cls, n_pr, ab_a0, sc_mean)
    elif pos == 4:
        res = (r_gam, g_cls, val == "pr", ab_a0, sc_mean) if (g_cls == 1 or val == "pr") else None
    elif pos == 5:
        res = (
            (r_gam, g_cls, n_pr, val == "a0", sc_mean)
            if (g_cls not in (2, 3) or val == "a0")
            else None
        )
    elif pos == 6:
        res = _next_dfa_sc(state, val)
    else:
        res = _next_dfa_tail(pos, state, val)
    return res


def _next_dfa_tail(pos: int, state: _DfaState, val: str) -> _DfaState | None:
    r_gam, g_cls, n_pr, ab_a0, sc_mean = state
    res: _DfaState | None = state
    if pos == 8:
        res = state if (g_cls not in (2, 3) or val == "h1") else None
    elif pos == 9:
        res = state if (g_cls == 1 or val == "b0") else None
    elif pos == 10:
        res = None if ((g_cls in (2, 3) or sc_mean) and val != "e0") else (r_gam, g_cls, n_pr, ab_a0, False)
    elif pos == 11:
        res = state if (g_cls not in (2, 3) or val == "u0") else None
    elif pos == 14:
        res = None if (r_gam and val != "z") else (False, g_cls, n_pr, ab_a0, sc_mean)
    elif pos == 15:
        res = None if (g_cls == 3 and val != "t0") else (r_gam, 0, n_pr, ab_a0, sc_mean)
    return res


def _next_dist(pos: int, dist: _DistState, val: str) -> _DistState:
    fac = FACTOR_ORDER[pos]
    d1, d2 = dist
    if pos < 6:
        nd1 = d1 + int(val != V1[fac])
        nd2 = d2 + int(val != P11[fac])
        # Factors 6..17 agree between V1 and P11, so min(d1, d2) is sufficient after pos=5.
        return (min(nd1, nd2), -1) if pos == 5 else (nd1, nd2)
    return (d1 + int(val != V1[fac]), -1)


class _T4dIndex:
    """Stateless shell-ordered rank/unrank index over canonical factorial cells."""

    def __init__(self, excluded_strings: frozenset[str]) -> None:
        self._memo: dict[tuple[int, int, _DfaState, _DistState], int] = {}
        self.shell_counts: tuple[int, ...] = tuple(
            self._count(d, 0, _INIT_DFA, _INIT_DIST) for d in range(len(FACTOR_ORDER) + 1)
        )
        prefix: list[int] = [0]
        for cnt in self.shell_counts:
            prefix.append(prefix[-1] + cnt)
        self.shell_offsets: tuple[int, ...] = tuple(prefix)
        self.total_canonical: int = prefix[-1]

        excl: list[int] = []
        for cstr in excluded_strings:
            parts = cstr.split(".")[1:]
            lv = dict(zip(FACTOR_ORDER, parts, strict=True))
            excl.append(self.rank(lv))
        excl.sort()
        self.excluded_ranks: tuple[int, ...] = tuple(excl)
        self.remaining_per_b: int = self.total_canonical - len(self.excluded_ranks)

    def _count(self, target_d: int, pos: int, state: _DfaState, dist: _DistState) -> int:
        if pos == len(FACTOR_ORDER):
            return 1 if dist[0] == target_d else 0
        if pos >= 6 and dist[0] > target_d:
            return 0
        key = (target_d, pos, state, dist)
        cached = self._memo.get(key)
        if cached is not None:
            return cached
        total = 0
        for val in FACTORS[FACTOR_ORDER[pos]]:
            ns = _next_dfa_state(pos, state, val)
            if ns is None:
                continue
            total += self._count(target_d, pos + 1, ns, _next_dist(pos, dist, val))
        self._memo[key] = total
        return total

    def rank(self, levels: Mapping[str, str]) -> int:
        target_d = anchor_distance(levels)
        offset = self.shell_offsets[target_d]
        state = _INIT_DFA
        dist = _INIT_DIST
        for pos, fac in enumerate(FACTOR_ORDER):
            chosen = levels[fac]
            for val in FACTORS[fac]:
                ns = _next_dfa_state(pos, state, val)
                if ns is None:
                    continue
                nd = _next_dist(pos, dist, val)
                if val == chosen:
                    state, dist = ns, nd
                    break
                offset += self._count(target_d, pos + 1, ns, nd)
        return offset

    def unrank(self, global_rank: int) -> dict[str, str]:
        target_d = 0
        while target_d + 1 < len(self.shell_offsets) and self.shell_offsets[target_d + 1] <= global_rank:
            target_d += 1
        rem = global_rank - self.shell_offsets[target_d]
        state = _INIT_DFA
        dist = _INIT_DIST
        out: dict[str, str] = {}
        for pos, fac in enumerate(FACTOR_ORDER):
            for val in FACTORS[fac]:
                ns = _next_dfa_state(pos, state, val)
                if ns is None:
                    continue
                nd = _next_dist(pos, dist, val)
                cnt = self._count(target_d, pos + 1, ns, nd)
                if rem < cnt:
                    out[fac] = val
                    state, dist = ns, nd
                    break
                rem -= cnt
        return out

    def t4d_to_global_rank(self, within_b_idx: int) -> int:
        lo, hi = 0, len(self.excluded_ranks)
        while lo < hi:
            mid = (lo + hi) // 2
            if self.excluded_ranks[mid] - mid <= within_b_idx:
                lo = mid + 1
            else:
                hi = mid
        return within_b_idx + lo


@lru_cache(maxsize=1)
def _t4d_index() -> _T4dIndex:
    return _T4dIndex(earlier_tier_canonical_strings())


def tier_size(tier: str) -> int:
    """Total number of ``(index, CellEntry)`` records in ``tier``."""
    if tier in A3_BASE_TIERS:
        return len(_base_tiers()[tier])
    if tier in (*A4_PACKAGE_TIERS, REPLICATION_TIER):
        return len(_a4_tiers()[tier])
    if tier in ("T4b", "T4c"):
        return len(_t4b_t4c_tiers()[tier])
    if tier == "T4d":
        return len(SAMPLE_SIZES) * _t4d_index().remaining_per_b
    raise ValueError(f"unknown tier: {tier!r}")


def iter_tier(tier: str, *, start_index: int = 0) -> Iterator[tuple[int, CellEntry]]:
    """Yield ``(index, CellEntry)`` for ``tier`` in fixed deterministic order from ``start_index``."""
    if start_index < 0:
        raise ValueError(f"start_index must be >= 0, got {start_index}")
    if tier in A3_BASE_TIERS:
        entries = _base_tiers()[tier]
        for idx in range(start_index, len(entries)):
            yield idx, entries[idx]
        return
    if tier in (*A4_PACKAGE_TIERS, REPLICATION_TIER):
        entries = _a4_tiers()[tier]
        for idx in range(start_index, len(entries)):
            yield idx, entries[idx]
        return
    if tier in ("T4b", "T4c"):
        entries = _t4b_t4c_tiers()[tier]
        for idx in range(start_index, len(entries)):
            yield idx, entries[idx]
        return
    if tier == "T4d":
        yield from _iter_t4d(start_index)
        return
    raise ValueError(f"unknown tier: {tier!r}")


def _iter_t4d(start_index: int) -> Iterator[tuple[int, CellEntry]]:
    t4d = _t4d_index()
    per_b = t4d.remaining_per_b
    total = len(SAMPLE_SIZES) * per_b
    for idx in range(start_index, total):
        b_slot, within_b = divmod(idx, per_b)
        bsize = SAMPLE_SIZES[b_slot]
        levels = t4d.unrank(t4d.t4d_to_global_rank(within_b))
        cstr = canonical_string(levels, sample_size=bsize)
        yield (
            idx,
            CellEntry(
                tier="T4d",
                index=idx,
                name=cstr,
                canonical_str=cstr,
                tuple_id=tuple_id(cstr),
                levels=MappingProxyType(levels),
                status="exploratory",
                sample_size=bsize,
                generators=A3_GENERATORS,
                executable=False,
                kind="factorial",
            ),
        )


def iter_tier_slice(tier: str, start_index: int, count: int) -> list[tuple[int, CellEntry]]:
    """Materialise up to ``count`` entries of ``tier`` beginning at ``start_index``."""
    return list(itertools.islice(iter_tier(tier, start_index=start_index), count))


def iter_t4d_chunks(
    *, chunk_size: int = T4D_CHUNK_SIZE, start_index: int = 0
) -> Iterator[tuple[tuple[int, CellEntry], ...]]:
    """Yield T4d entries in fixed-size chunks (default 512) starting at ``start_index``."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    it = iter_tier("T4d", start_index=start_index)
    while True:
        chunk = tuple(itertools.islice(it, chunk_size))
        if not chunk:
            return
        yield chunk


def build_executable_queue(
    *, tiers: Sequence[str] = EXECUTABLE_TIERS
) -> tuple[tuple[int, CellEntry], ...]:
    """Build the executable run queue for A4 (T1 + PkgH + PkgH-B + PkgJ only)."""
    out: list[tuple[int, CellEntry]] = []
    for tier in tiers:
        if tier not in EXECUTABLE_TIERS:
            raise ValueError(f"tier {tier!r} is outside executable ceiling {EXECUTABLE_TIERS}")
        allowed_b = (218, 436) if tier == "PkgH-B" else (109,)
        for idx, cell in iter_tier(tier):
            if not cell.executable or cell.sample_size not in allowed_b:
                raise ValueError(f"non-executable cell in queue: {cell.tier}/{cell.name}")
            out.append((idx, cell))
    return tuple(out)


def _canonical_json_bytes(obj: object) -> bytes:
    def _default(val: object) -> object:
        if isinstance(val, MappingProxyType):
            return dict(val)
        raise TypeError(f"cannot serialize {type(val).__name__}")

    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_default).encode("utf-8")


def _default_t1_registry_sha256() -> str:
    payload = [
        {
            "name": s.name,
            "status": s.status,
            "levels": None if s.levels is None else dict(s.levels),
            "generators": list(s.generators),
            "cuts": list(s.cuts),
        }
        for s in _T1_SPECS
    ]
    return hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


def _default_t1_applicability_sha256() -> str:
    payload = [
        {"cell": c.name, "generators": list(c.generators), "cuts": list(c.t1_cuts)}
        for c in _base_tiers()["T1"]
    ]
    return hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


def registry_sha256(
    *,
    t1_registry_sha: str | None = None,
    t1_applicability_sha: str | None = None,
    i3_at_b2: bool = A3_I3_B2,
    generation_version: str = GENERATION_VERSION,
    effects_sha: str | None = None,
) -> str:
    """Hash T1 registry/applicability digests plus all A3 generation inputs (never an ID list)."""
    payload = {
        "generation_version": generation_version,
        "t1_registry_sha256": (
            _default_t1_registry_sha256() if t1_registry_sha is None else t1_registry_sha
        ),
        "t1_applicability_sha256": (
            _default_t1_applicability_sha256()
            if t1_applicability_sha is None
            else t1_applicability_sha
        ),
        **({"effects_sha256": effects_sha} if effects_sha is not None else {}),
        "factors": {k: list(v) for k, v in FACTORS.items()},
        "factor_order": list(FACTOR_ORDER),
        "v1": dict(V1),
        "p11": dict(P11),
        "hstar": dict(HSTAR),
        "a11t": dict(A11T),
        "a4_coverage": {k: list(v) for k, v in A4_COVERAGE.items()},
        "h_choices": list(H_CHOICES),
        "h_needs_t": list(H_NEEDS_T),
        "h_variants": {k: list(v) for k, v in _H_VARIANTS.items()},
        "j_archs": {k: list(v) for k, v in _J_ARCHS.items()},
        "collapse_rules": dict(_COLLAPSE_RULES_META),
        "i3_at_b2": bool(i3_at_b2),
        "combination_definitions": dict(_COMBINATION_DEFS_META),
        "tier_rules": {
            "t1_generators": list(T1_GENERATORS),
            "a3_generators": list(A3_GENERATORS),
            "screened_like": list(SCREENED_LIKE),
            "regimes": list(REGIMES),
            "sample_sizes": list(SAMPLE_SIZES),
            "confirm_seeds": list(CONFIRM_SEEDS),
            "replication_seeds": list(REPLICATION_SEEDS),
            "a3_base_tiers": list(A3_BASE_TIERS),
            "a4_package_tiers": list(A4_PACKAGE_TIERS),
            "replication_tier": REPLICATION_TIER,
            "executable_tiers": list(EXECUTABLE_TIERS),
            "all_tiers": list(ALL_TIERS),
            "seeds": SEEDS,
            "draws": DRAWS,
            "xfit_folds": XFIT_FOLDS,
            "gcfg_a": [list(t) for t in GCFG_A],
            "gcfg_b": [list(t) for t in GCFG_B],
            "t4d_chunk_size": T4D_CHUNK_SIZE,
        },
        "t3_masks": {k: list(v) for k, v in T3_MASKS.items()},
        "t3_symbols": {k: list(v) for k, v in T3_SYMBOLS.items()},
        "applicability_a3": APPLICABILITY_A3,
    }
    return hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


# ---- Tier and panel fit-key counter (Section 0, 5, 11) ----


class _TierAccumulator:
    def __init__(self, done: set[FitKey]) -> None:
        self.done = done
        self.gross = 0
        self.keys: set[FitKey] = set()
        self.control_keys: set[FitKey] = set()

    def add_cell(self, cell: CellEntry, *, include_controls: bool, i3_at_b2: bool) -> None:
        for gen in cell.generators:
            exp = expand_cell_keys(
                cell, generators=(gen,), include_controls=include_controls, i3_at_b2=i3_at_b2
            )
            own_req = [k.base_key() for k in (*exp.own, *exp.required)]
            self.gross += len(own_req)
            self.keys.update(own_req)
            if include_controls:
                self.control_keys.update(k.base_key() for k in exp.controls)

    def summarize(self, cells_count: int) -> dict[str, object]:
        own_set = set(self.keys)
        all_keys = self.keys | self.control_keys
        self.keys = all_keys
        reused = all_keys & self.done
        inc = all_keys - self.done
        by_gen = Counter(k.generator for k in inc)
        by_kind = Counter(("cut" if "|" in k.edge_token else k.kind) for k in inc)
        ctrl_only = (self.control_keys - own_set) - self.done
        return {
            "cells": cells_count,
            "gross": SEEDS * self.gross,
            "unique": SEEDS * len(all_keys),
            "reused": SEEDS * len(reused),
            "incremental": SEEDS * len(inc),
            "incremental_control_only": SEEDS * len(ctrl_only),
            "incremental_control_only_head": SEEDS * sum(k.kind == "head" for k in ctrl_only),
            "incremental_matched_v1_by_generator": {
                g: SEEDS * sum(k.generator == g and k.kind != "head" for k in ctrl_only)
                for g in A3_GENERATORS
            },
            "incremental_by_kind": {k: SEEDS * v for k, v in sorted(by_kind.items())},
            "incremental_by_generator": {g: SEEDS * by_gen[g] for g in A3_GENERATORS},
        }


def _comparator_keys(sample_size: int = 109, *, i3_at_b2: bool = A3_I3_B2) -> set[FitKey]:
    keys: set[FitKey] = set()
    for gen in A3_GENERATORS:
        prim = make_levels(G="m") if gen in ("known1hop", "falseedge") else make_levels(G="c")
        for regime in REGIMES:
            for lv in (prim, dict(P11)):
                pair = cell_fit_keys(lv, gen, regime, sample_size=sample_size, i3_at_b2=i3_at_b2)
                if pair is not None:
                    keys.update(pair[0])
                    keys.update(pair[1])
            keys.add(FitKey(sample_size, gen, regime, "head", "jnt", "-", 0, -1, 0))
    return keys


def _available_arm5_twins(
    cells: Sequence[CellEntry],
    pool: set[FitKey],
    *,
    sample_size: int = 109,
    i3_at_b2: bool = A3_I3_B2,
) -> set[FitKey]:
    keys_read: set[FitKey] = set()
    for cell in cells:
        if cell.kind in ("reference_r1", "gonly"):
            continue
        twin_lv = {**cell.levels, "G": "zero"}
        for gen in A3_GENERATORS:
            pairs = [
                cell_fit_keys(twin_lv, gen, rg, sample_size=sample_size, i3_at_b2=i3_at_b2)
                for rg in REGIMES
            ]
            if all(p is not None for p in pairs):
                twin_keys = {k for p in pairs if p is not None for k in (*p[0], *p[1])}
                if twin_keys <= pool:
                    keys_read.update(twin_keys)
    return keys_read


def _rebase_keys(keys: set[FitKey], sample_size: int) -> set[FitKey]:
    return {
        FitKey(
            sample_size,
            k.generator,
            k.regime,
            k.kind,
            k.model_cfg,
            k.edge_token,
            k.draw,
            k.inner_split,
            0,
        )
        for k in keys
    }


def _count_t1(base: Mapping[str, tuple[CellEntry, ...]], *, i3_at_b2: bool) -> tuple[dict[str, object], set[FitKey]]:
    acc = _TierAccumulator(set())
    for cell in base["T1"]:
        if cell.kind == "reference_r1":
            continue
        acc.add_cell(cell, include_controls=False, i3_at_b2=i3_at_b2)
    for gen in T1_GENERATORS:
        for regime in REGIMES:
            acc.keys.add(FitKey(109, gen, regime, "head", "jnt", "-", 0, -1, 0))
            acc.gross += 1
    rep = acc.summarize(len(base["T1"]))
    exec_by_gen = dict(rep["incremental_by_generator"])  # type: ignore[arg-type]
    exec_by_gen["twohop"] = int(exec_by_gen["twohop"]) + SEEDS * len(REGIMES)
    rep["neural_cells"] = len(base["T1"]) - 1
    rep["executed_per_plan"] = SEEDS * len(acc.keys) + SEEDS * len(REGIMES)
    rep["incremental"] = rep["executed_per_plan"]
    rep["executed_by_generator"] = exec_by_gen
    return rep, acc.keys


def _count_exploratory_tiers(
    base: Mapping[str, tuple[CellEntry, ...]],
    t1_keys: set[FitKey],
    *,
    i3_at_b2: bool,
) -> tuple[dict[str, dict[str, object]], dict[str, set[FitKey]]]:
    comp = _comparator_keys(109, i3_at_b2=i3_at_b2)
    t1_ids = {c.canonical_str for c in base["T1"] if c.kind != "reference_r1"}
    tiers_keys: dict[str, set[FitKey]] = {"T1": set(t1_keys)}
    done = set(t1_keys)
    reports: dict[str, dict[str, object]] = {}

    t2a_acc = _TierAccumulator(done)
    for cell in base["T2a"]:
        t2a_acc.add_cell(cell, include_controls=True, i3_at_b2=i3_at_b2)
    t2a_acc.control_keys |= {k for k in comp if k.generator == "nonlin"}
    c2a_ids = {c.canonical_str for c in base["T2a"]}
    reports["T2a"] = {**t2a_acc.summarize(len(base["T2a"])), "cells_new": len(c2a_ids - t1_ids)}
    done |= t2a_acc.keys
    tiers_keys["T2a"] = set(t2a_acc.keys)

    t2b_acc = _TierAccumulator(done)
    for cell in base["T2b"]:
        t2b_acc.add_cell(cell, include_controls=True, i3_at_b2=i3_at_b2)
    c2b_ids = {c.canonical_str for c in base["T2b"]}
    reports["T2b"] = {
        **t2b_acc.summarize(len(base["T2b"])),
        "cells_new": len(c2b_ids - t1_ids - c2a_ids),
    }
    done |= t2b_acc.keys
    tiers_keys["T2b"] = set(t2b_acc.keys)

    t3_acc = _TierAccumulator(done)
    for cell in base["T3"]:
        t3_acc.add_cell(cell, include_controls=True, i3_at_b2=i3_at_b2)
    c3_ids = {c.canonical_str for c in base["T3"]}
    known_pre_t3 = t1_ids | c2a_ids | c2b_ids
    reports["T3"] = {
        **t3_acc.summarize(len(base["T3"])),
        "design_rows": len(base["T3"]),
        "distinct_canonical_cells": len(c3_ids),
        "cells_new": len(c3_ids - known_pre_t3),
        "xs_rows_with_derived_xr": sum(1 for c in base["T3"] if c.levels["S"] == "xs"),
    }
    done |= t3_acc.keys
    tiers_keys["T3"] = set(t3_acc.keys)

    t4a_acc = _TierAccumulator(done)
    for cell in base["T4a"]:
        t4a_acc.add_cell(cell, include_controls=(cell.kind != "gonly"), i3_at_b2=i3_at_b2)
    reports["T4a"] = {**t4a_acc.summarize(len(base["T4a"])), "cells_new": len(base["T4a"])}
    tiers_keys["T4a"] = set(t4a_acc.keys)
    return reports, tiers_keys


def _apply_bundle_reads(
    reports: dict[str, dict[str, object]],
    tiers_keys: Mapping[str, set[FitKey]],
    base: Mapping[str, tuple[CellEntry, ...]],
    *,
    i3_at_b2: bool,
) -> dict[str, dict[str, int]]:
    comp = _comparator_keys(109, i3_at_b2=i3_at_b2)
    t3_twins = _available_arm5_twins(
        base["T3"], tiers_keys["T1"] | tiers_keys["T2a"] | tiers_keys["T2b"], i3_at_b2=i3_at_b2
    )
    t4a_twins = _available_arm5_twins(
        base["T4a"],
        tiers_keys["T1"] | tiers_keys["T2a"] | tiers_keys["T2b"] | tiers_keys["T3"],
        i3_at_b2=i3_at_b2,
    )
    reads = {
        "T2a": tiers_keys["T2a"] | comp,
        "T2b": tiers_keys["T2b"] | comp,
        "T3": tiers_keys["T3"] | comp | t3_twins,
        "T4a": tiers_keys["T4a"] | comp | t4a_twins,
    }
    prev = {
        "T2a": ("T1",),
        "T2b": ("T1", "T2a"),
        "T3": ("T1", "T2a", "T2b"),
        "T4a": ("T1", "T2a", "T2b", "T3"),
    }
    for name, read_set in reads.items():
        earlier = set().union(*(tiers_keys[e] for e in prev[name]))
        reports[name]["unique"] = SEEDS * len(read_set)
        reports[name]["reused"] = SEEDS * len(read_set & earlier)

    t2a_uncut = {k for k in tiers_keys["T2a"] if "|" not in k.edge_token}
    zero_twins = {k for k in tiers_keys["T2b"] if k.edge_token in {"zero"}}
    joined = t2a_uncut | zero_twins | comp
    later_reads = set().union(*reads.values()) | joined
    panels: dict[str, dict[str, int]] = {}
    for gen in A3_GENERATORS:
        row = {
            tier: int(reports[tier]["incremental_by_generator"][gen])  # type: ignore[index]
            for tier in A3_BASE_TIERS
        }
        row["total"] = sum(row.values())
        row["t1_keys_read_by_later_tiers"] = SEEDS * sum(
            k.generator == gen for k in (later_reads & tiers_keys["T1"])
        )
        panels[gen] = row
    return panels


def count_tiers(*, i3_at_b2: bool = A3_I3_B2) -> dict[str, object]:
    """Compute exact per-tier and per-generator fit counts matching A3 section 0/5/11."""
    base = _base_tiers()
    t1_rep, t1_keys = _count_t1(base, i3_at_b2=i3_at_b2)
    exp_reports, tiers_keys = _count_exploratory_tiers(base, t1_keys, i3_at_b2=i3_at_b2)
    all_reports: dict[str, dict[str, object]] = {"T1": t1_rep, **exp_reports}
    panels = _apply_bundle_reads(all_reports, tiers_keys, base, i3_at_b2=i3_at_b2)

    out: dict[str, object] = dict(all_reports)
    lo = {
        k
        for k in (tiers_keys["T1"] | tiers_keys["T2a"] | tiers_keys["T2b"])
        if "|" not in k.edge_token
    }
    hi = tiers_keys["T3"] | tiers_keys["T4a"]
    for bsize in (218, 436):
        lo_b = _rebase_keys(lo, bsize)
        hi_b = _rebase_keys(hi, bsize)
        out[f"T4b@{bsize}"] = {"incremental": SEEDS * len(lo_b)}
        out[f"T4c@{bsize}"] = {"incremental": SEEDS * len(hi_b - lo_b)}

    t4d = _t4d_index()
    out["T4d"] = {
        "canonical_cells_full_factorial": t4d.total_canonical,
        "earlier_tier_cells": len(t4d.excluded_ranks),
        "remaining_per_sample_size": t4d.remaining_per_b,
        "sample_sizes": len(SAMPLE_SIZES),
    }
    out["panels"] = panels
    cum: dict[str, int] = {}
    running = 0
    for tier in A3_BASE_TIERS:
        running += int(all_reports[tier]["incremental"])  # type: ignore[arg-type]
        cum[tier] = running
    out["cumulative_incremental_B109"] = cum
    sorted_ids = sorted(earlier_tier_canonical_strings())
    out["id_count"] = len(sorted_ids)
    out["id_list_sha256"] = hashlib.sha256("\n".join(sorted_ids).encode("utf-8")).hexdigest()
    return out


def _count_pkg_h_b(
    pkg_hb: Sequence[CellEntry], *, i3_at_b2: bool
) -> tuple[dict[str, object], set[FitKey]]:
    h28_keys: set[FitKey] = set()
    by_b: dict[int, int] = {}
    for bsize in (218, 436):
        acc = _TierAccumulator(set())
        for cell in pkg_hb:
            if cell.sample_size == bsize:
                acc.add_cell(cell, include_controls=True, i3_at_b2=i3_at_b2)
        b_keys = acc.keys | acc.control_keys | _comparator_keys(bsize, i3_at_b2=i3_at_b2)
        by_b[bsize] = SEEDS * len(b_keys)
        h28_keys |= b_keys
    by_gen = Counter(k.generator for k in h28_keys)
    by_kind = Counter(("cut" if "|" in k.edge_token else k.kind) for k in h28_keys)
    rep: dict[str, object] = {
        "cells": len(pkg_hb),
        "incremental": SEEDS * len(h28_keys),
        "by_B": by_b,
        "incremental_by_kind": {k: SEEDS * v for k, v in sorted(by_kind.items())},
        "incremental_by_generator": {g: SEEDS * by_gen[g] for g in A3_GENERATORS},
    }
    return rep, h28_keys


def _count_a3_reuse_from_packages(
    base: Mapping[str, tuple[CellEntry, ...]],
    t1_keys: set[FitKey],
    pkg_keys: set[FitKey],
    *,
    i3_at_b2: bool,
) -> tuple[dict[str, int], int]:
    _, a3_tiers_keys = _count_exploratory_tiers(base, t1_keys, i3_at_b2=i3_at_b2)
    seen = set(t1_keys)
    saved: dict[str, int] = {}
    for tier in ("T2a", "T2b", "T3", "T4a"):
        inc = a3_tiers_keys[tier] - seen
        saved[tier] = SEEDS * len(inc & pkg_keys)
        seen |= a3_tiers_keys[tier]
    saved["total"] = sum(saved.values())
    saved["package_keys_outside_A3_T1_T4a"] = SEEDS * len(pkg_keys - seen)
    a3_exec_check = SEEDS * len(seen) + SEEDS * len(REGIMES)
    return saved, a3_exec_check


def _count_pkg_j_dependencies(
    t1_keys: set[FitKey],
    h_acc: _TierAccumulator,
    h28_keys: set[FitKey],
    j_acc: _TierAccumulator,
    *,
    i3_at_b2: bool,
) -> dict[str, object]:
    """Compute A4 rev 4 PkgJ dependency union including B-block size effects' B=109 reference side."""
    comp = _comparator_keys(109, i3_at_b2=i3_at_b2)
    ref_acc = _TierAccumulator(set())
    for base_lv in (HSTAR, V1, A11T):
        for lv in (base_lv, canonicalize({**base_lv, "G": "zero"})):
            c_lv = canonicalize(lv)
            cstr = canonical_string(c_lv, sample_size=109)
            entry = CellEntry(
                tier="PkgJ-ref",
                index=0,
                name=cstr,
                canonical_str=cstr,
                tuple_id=tuple_id(cstr),
                levels=MappingProxyType(c_lv),
                status="exploratory",
                sample_size=109,
                generators=A3_GENERATORS,
                executable=True,
                kind="cell",
            )
            ref_acc.add_cell(entry, include_controls=True, i3_at_b2=i3_at_b2)
    jref = ref_acc.keys | ref_acc.control_keys | comp
    j_deps = j_acc.keys | j_acc.control_keys | jref
    h_all = (h_acc.keys | h_acc.control_keys | h28_keys) - t1_keys
    j_inc_execs = SEEDS * len(j_acc.keys - (t1_keys | h_acc.keys | h28_keys))
    return {
        "from_PkgH_B109": SEEDS * len((j_deps & h_all) - h28_keys),
        "from_B_block": SEEDS * len(h28_keys),
        "size_reference_keys_not_in_J_cells": SEEDS * len(jref - j_acc.keys - j_acc.control_keys),
        "independent_refit_share": round(SEEDS * len((j_deps & h_all) | h28_keys) / j_inc_execs, 4),
    }


def count_a4_packages(*, i3_at_b2: bool = A3_I3_B2) -> dict[str, object]:
    """Compute exact per-package, per-generator, replication-ceiling, and A3-reuse counts (A4 rev 3)."""
    base = _base_tiers()
    a4 = _a4_tiers()
    t1_rep, t1_keys = _count_t1(base, i3_at_b2=i3_at_b2)
    t1_ids = {c.canonical_str for c in base["T1"] if c.kind != "reference_r1"}
    comp = _comparator_keys(109, i3_at_b2=i3_at_b2)

    h_acc = _TierAccumulator(set(t1_keys))
    for cell in a4["PkgH"]:
        h_acc.add_cell(cell, include_controls=True, i3_at_b2=i3_at_b2)
    h_acc.control_keys |= comp
    h_ids = {c.canonical_str for c in a4["PkgH"]}
    h_rep: dict[str, object] = {
        **h_acc.summarize(len(a4["PkgH"])),
        "named_cells": len(package_h_named_cells()),
        "distinct_canonical_cells": len(h_ids),
        "cells_also_in_T1": len(h_ids & t1_ids),
    }

    hb_rep, h28_keys = _count_pkg_h_b(a4["PkgH-B"], i3_at_b2=i3_at_b2)

    done_h = t1_keys | h_acc.keys | h28_keys
    j_acc = _TierAccumulator(done_h)
    for cell in a4["PkgJ"]:
        j_acc.add_cell(cell, include_controls=True, i3_at_b2=i3_at_b2)
    j_acc.control_keys |= comp
    j_ids = {c.canonical_str for c in a4["PkgJ"]}
    j_summary = j_acc.summarize(len(a4["PkgJ"]))
    h_made = (h_acc.keys | h28_keys) - t1_keys
    j_reads_from_h = len(j_acc.keys & h_made)
    j_inc_keys = len(j_acc.keys - done_h)
    j_rep: dict[str, object] = {
        **j_summary,
        "named_cells": len(package_j_named_cells()),
        "distinct_canonical_cells": len(j_ids),
        "reads_from_PkgH": SEEDS * j_reads_from_h,
        "independent_refit_share": round(j_reads_from_h / j_inc_keys, 4),
        "cells_also_in_T1": len(j_ids & t1_ids),
        "cells_also_in_PkgH": len(j_ids & h_ids),
        "dependency_reads_from_B_block": SEEDS * len(h28_keys),
    }

    b109_union = h_acc.keys | j_acc.keys
    pkg_keys = b109_union | h28_keys
    total_inc = (
        int(t1_rep["incremental"])  # type: ignore[arg-type]
        + int(h_rep["incremental"])  # type: ignore[arg-type]
        + int(hb_rep["incremental"])  # type: ignore[arg-type]
        + int(j_rep["incremental"])  # type: ignore[arg-type]
    )
    a3_saved, a3_check = _count_a3_reuse_from_packages(base, t1_keys, pkg_keys, i3_at_b2=i3_at_b2)
    pkgj_deps = _count_pkg_j_dependencies(t1_keys, h_acc, h28_keys, j_acc, i3_at_b2=i3_at_b2)
    return {
        "T1": t1_rep,
        "PkgH": h_rep,
        "PkgH-B": hb_rep,
        "PkgJ": j_rep,
        "PkgJ_dependencies": pkgj_deps,
        "replication_ceiling": {
            "B109_union": SEEDS * len(b109_union),
            "B_block": SEEDS * len(h28_keys),
            "total": SEEDS * len(pkg_keys),
            "of_which_from_T1_on_11_20": SEEDS * len(b109_union & t1_keys),
        },
        "A4_total_incremental_incl_T1": total_inc,
        "A3_fleet_reuse_same_class": a3_saved,
        "A3_T1_T4a_check": a3_check,
    }
