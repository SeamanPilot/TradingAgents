"""Score logged ratings against later prices, without calling a model.

Settlement scores a decision over one window against its benchmark, and pays for
a reflection on it. This only reads prices, over several windows, and also
compares each stock with the others rated on the same date: a list of technology
stocks can beat the index in a good technology month with no skill in the rating.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean, variance

from tradingagents.agents.rating import RATING_REVIEW
from tradingagents.memory import TradingMemoryLog
from tradingagents.memory.settlement import fetch_returns, resolve_benchmark

HIGH = ("Buy", "Overweight")
LOW = ("Hold", "Underweight", "Sell")
# Below this many ratings in either group, a gap is not worth reading.
MIN_GROUP = 10
# At this share of ratings in one group, the rating hardly tells stocks apart.
ONE_SIDED = 0.9


@dataclass
class ScoredRating:
    date: str
    ticker: str
    rating: str
    days: int
    ret: float
    vs_benchmark: float
    vs_peers: float | None = None    # None when no other stock was scored for the date


@dataclass
class Scores:
    ratings: list[tuple[str, str, str]]    # (date, ticker, rating) of every rating in the log
    windows: list[int]
    scored: list[ScoredRating] = field(default_factory=list)
    failures: list[tuple[str, str, str]] = field(default_factory=list)
    unreadable: int = 0

    def gap(self, days: int) -> tuple[float, float] | None:
        """How far high ratings beat low ones over ``days`` against their peers, and
        two standard errors of that; None with fewer than two in either group."""
        rows = [s for s in self.scored if s.days == days and s.vs_peers is not None]
        high = [s.vs_peers for s in rows if s.rating in HIGH]
        low = [s.vs_peers for s in rows if s.rating in LOW]
        if len(high) < 2 or len(low) < 2:
            return None
        error = math.sqrt(variance(high) / len(high) + variance(low) / len(low))
        return mean(high) - mean(low), 2 * error

    def render(self) -> str:
        if not self.ratings:
            return "No ratings in this log."
        total = len(self.ratings)
        high = sum(r in HIGH for _, _, r in self.ratings)
        lines = [f"{total} ratings: {high} high (Buy, Overweight), "
                 f"{total - high} low (Hold, Underweight, Sell)"]
        if self.unreadable:
            lines.append(f"{self.unreadable} decisions without a readable rating were left out.")
        if total >= MIN_GROUP and max(high, total - high) >= ONE_SIDED * total:
            lines.append("Nearly all ratings are on one side, so they hardly tell stocks apart.")
        for days in self.windows:
            rows = [s for s in self.scored if s.days == days]
            lines += ["", f"After {days} trading days: {len(rows)} of {total} scored"]
            for name, group in (("High", HIGH), ("Low", LOW)):
                members = [s for s in rows if s.rating in group]
                if not members:
                    continue
                peers = [s.vs_peers for s in members if s.vs_peers is not None]
                lines.append(
                    f"- {name}: n={len(members)}, return {mean(s.ret for s in members):+.1%}, "
                    f"vs benchmark {mean(s.vs_benchmark for s in members):+.1%}"
                    + (f", vs the other stocks' average {mean(peers):+.1%}" if peers else ""))
            gap = self.gap(days)
            if gap:
                size, margin = (100 * value for value in gap)
                lines.append(f"- High minus low: {size:+.1f} points, give or take {margin:.1f}")
                compared = [s.rating in HIGH for s in rows if s.vs_peers is not None]
                if min(sum(compared), len(compared) - sum(compared)) < MIN_GROUP:
                    lines.append("  Too few ratings to read anything into this yet.")
                elif abs(size) <= margin:
                    lines.append("  That is within chance.")
        lines += ["", "Returns run from the first close after each rating's date and leave out "
                      "trading costs. Stocks move together, so the true margin is wider."]
        return "\n".join(lines)

    def write_csv(self, path: str | Path) -> None:
        with open(path, "w", newline="", encoding="utf-8") as f:
            out = csv.writer(f)
            out.writerow(["date", "ticker", "rating", "trading_days", "return",
                          "vs_benchmark", "vs_peers"])
            for s in self.scored:
                out.writerow([s.date, s.ticker, s.rating, s.days, f"{s.ret:.4f}",
                              f"{s.vs_benchmark:.4f}",
                              "" if s.vs_peers is None else f"{s.vs_peers:.4f}"])


def score_log(path: str | Path, config: dict, windows=(5, 20, 60)) -> Scores:
    """Score every rating in the memory log at ``path`` over each window of trading days.

    The log is only read. A window that has not fully traded yet is left out.
    """
    if not Path(path).is_file():
        raise FileNotFoundError(f"no memory log at {path}")
    windows = sorted(set(windows))
    if not windows or windows[0] < 1:
        raise ValueError("windows must be whole numbers of trading days, at least 1")
    entries = TradingMemoryLog({"memory_log_path": str(path)}).load_entries()
    rated = [e for e in entries if e["rating"] != RATING_REVIEW]
    result = Scores(ratings=[(e["date"], e["ticker"], e["rating"]) for e in rated],
                    windows=windows, unreadable=len(entries) - len(rated))
    for date, ticker, rating in result.ratings:
        benchmark = resolve_benchmark(ticker, config)
        for days in windows:
            try:
                ret, alpha, _, _ = fetch_returns(ticker, date, days, benchmark=benchmark)
            except Exception as exc:  # one ticker without prices must not end the scoring
                result.failures.append((ticker, date, str(exc)))
                break
            if ret is None:
                break  # a longer window has not traded either
            result.scored.append(ScoredRating(date, ticker, rating, days, ret, alpha))

    for s in result.scored:
        others = [o.ret for o in result.scored
                  if (o.date, o.days) == (s.date, s.days) and o.ticker != s.ticker]
        if others:
            s.vs_peers = s.ret - mean(others)
    return result
