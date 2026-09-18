"""Sensitivity-rank lookups for prose that cites a parameter's rank."""
from __future__ import annotations


def rank(F, label):
    for i, r in enumerate(F.sensitivity_delivery, start=1):
        if r["parameter"] == label:
            return i
    return None


def ordinal(n):
    if n is None:
        return "unranked"
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def ranked(F, label):
    return f"ranked {ordinal(rank(F, label))} of {len(F.sensitivity_delivery)} on delivery outcomes"


def rank_list(F, labels):
    rs = sorted(r for r in (rank(F, x) for x in labels) if r)
    return ", ".join(ordinal(r) for r in rs)
