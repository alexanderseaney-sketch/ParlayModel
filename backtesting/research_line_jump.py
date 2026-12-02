"""Whole-board check behind models/line_jump.py (2026-12-02).

For every graded prop on a volume stat with a known Underdog closing price, compares how
often it went Over with Underdog's own devigged price, by how far this week's line moved
from the player's previous-game line. A negative `gap` means the Over hit less often
than its price said. Usage: python backtesting/research_line_jump.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backtest_line_history as L  # noqa: E402
import backtest_underdog_lines as B  # noqa: E402
import line_jump as LJ  # noqa: E402
from utils import normalize_name  # noqa: E402


def main():
    g = L.gate_line_moves(pd.read_csv(L.OUT_CSV))
    m = g[(g["choice"] == "over") & g["stat_name"].isin(list(LJ.STATS)) & g["fair_over"].between(0.03, 0.97)
          & g["went_over"].notna()].drop_duplicates(["season", "week", "full_name", "stat_name"]).copy()
    keys = m.assign(_k=m["full_name"].apply(normalize_name)).rename(columns={"_team": "team"})
    last = LJ.previous_lines(keys, pd.read_csv(os.path.join(B.RAW, "underdog_line_history.csv")),
                             B.SCHEDULES, normalize_name)
    m["jump"] = (m["stat_value"] - last) / np.maximum(last, LJ.FLOOR)
    m["gap"] = m["went_over"] - m["fair_over"]
    m["move"] = pd.cut(m["jump"], [-9, -0.15, -0.05, 0.05, 0.15, 0.3, 0.5, 99])
    print(m.groupby("move", observed=True).agg(gap=("gap", "mean"), over=("went_over", "mean"),
                                               price=("fair_over", "mean"), n=("gap", "size")).round(3))
    j = m[m["jump"] >= LJ.JUMP]
    print("\nline up 30%+, by week:")
    print(j.groupby("week").agg(gap=("gap", "mean"), n=("gap", "size")).round(3).T)


if __name__ == "__main__":
    main()
