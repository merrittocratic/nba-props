"""Prune the wide feature table, one model at a time, on evidence from the model itself.

    uv run --group model python -m nbaprops.prune --tidy-dir data/tidy_long
    uv run --group model python -m nbaprops.prune --tidy-dir data/tidy_long --models minutes
    uv run --group model python -m nbaprops.prune --tidy-dir data/tidy_long --ahead

`--ahead` prunes the ahead model: the late groups (statmodel.LATE_GROUPS: who is out
tonight, whether he starts, the game market) are taken out before anything is fitted,
because a prediction made a day or more before the game cannot know them. Its files carry
"ahead" in the name (kept_features_ahead_<model>.txt, prune_rounds_ahead.parquet,
prune_removed_ahead.parquet). Without the flag the lists are for the tip-off model.

Expected for --ahead (written before the first run, 2026-12-02): the full-table miss
starts near the "earlier games only" figures (minutes about 4.75). The minutes model
keeps more features than the tip-off model's 107 and leans on the start-share,
recent-minutes and games-missed features in place of `starting`; the rate models' lists
change little, because they hardly used the late groups (group shuffle under 1%).

Five models are pruned separately: the minutes model and the four per-36 rate models
inside minutes x rate (rate_pts, rate_reb, rate_ast, rate_fg3m). The one-step model for a
stat later gets the union of the minutes list and that stat's rate list
(statmodel.load_kept).

Features come out in rounds, with a refit between rounds, never all at once: near-copies
hide each other under permutation importance, so a feature that scores zero next to its
twin may matter once the twin is gone.

    1. Whole groups first. A group is a candidate when shuffling all of it together
       does not raise the validation miss (group shuffle <= 0). The candidates are taken
       out together and the model refitted; if the miss is worse than with every feature,
       each candidate is tested on its own and only those that pass are taken out. The
       refit without the group is the leave-one-group-out test for that model.
    2. Then the lowest-scoring features. Each round recomputes the permutation
       importance on the current model, takes out the lowest CUT share of what is left,
       and refits. The round is kept if the validation miss is no worse than the miss
       with every feature (plus --tolerance, default 0). If it is worse the same round is
       retried with half the cut; pruning stops when the cut would fall under MIN_CUT.

The yardstick for every round is the miss of the model with every feature, so a string of
kept rounds cannot drift upward. A rate model's miss is measured on the stat: its per-36
prediction times the full-feature minutes model's predicted minutes over 36.

Caution: the rounds are judged on the 2024-25 validation season, which is also where the
model families are compared, so the validation scores of the pruned models are a little
optimistic. The test seasons are not read.

Which round's list is kept (decided after the first run, 2026-12-02): the rounds go on
until the miss climbs back to the full-table miss, so the last kept round is the smallest
list that ties the full table, not the best one. The minutes model was at its best with
154 features (4.3455) and back at 4.3665 with 29. The list written to
kept_features_<model>.txt is therefore the smallest one whose miss is within MARGIN of the
best round's miss; the last kept round's list goes to kept_features_<model>_smallest.txt.
`--choose-only` reapplies this to the saved rounds without refitting.

Writes to <tidy-dir>: kept_features_<model>.txt (one name per line), prune_rounds.parquet
(one row per round) and prune_removed.parquet (one row per feature removed: model, round,
group, its importance when removed).

Expected (written before the first run, 2026-12-02): well over half the features come out
of every model with the miss unchanged to three decimals (541 of 765 moved no one-step
model by 0.01% in the first importance run). The rate models keep fewer features than
minutes. Team, opponent and game market go as whole groups for the rate models or lose
most of their features; form, rates, availability and teammates out stay. The miss
improves slightly (under 0.3%) rather than staying level, because fewer noise features
are offered at each split.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from nbaprops.importance import RATE_MODELS, actual_for, fit_model, permutation
from nbaprops.statmodel import LATE_GROUPS, TRAIN_THROUGH, VALIDATION, mae

PRUNED = ["minutes", *RATE_MODELS]
CUT = 0.3  # share of the remaining features taken out in a round
MIN_CUT = 0.04
MIN_FEATURES = 15
MARGIN = 0.0005  # the chosen list is the smallest within this share of the best round's miss


class Pruner:
    """Holds one model's data and scores a feature list on the validation season."""

    def __init__(self, name, train, valid, dictionary, minutes_pred, tolerance: float):
        self.name, self.train, self.valid = name, train, valid
        self.group_of = dict(zip(dictionary.name, dictionary.group, strict=True))
        self.y = actual_for(name, valid)
        self.scale = minutes_pred / 36 if name.startswith("rate_") else 1.0
        self.tolerance = tolerance
        self.rounds: list[dict] = []
        self.removed: list[dict] = []

    def fit(self, cols: list[str]):
        model = fit_model(self.name, self.train, cols)
        x = self.valid[cols].to_numpy(dtype="float32")
        return model, x, mae(self.y, model.predict(x) * self.scale)

    def scores(self, model, x, cols):
        groups: dict[str, list[int]] = {}
        for i, c in enumerate(cols):
            groups.setdefault(self.group_of[c], []).append(i)
        _, by_feature, by_group = permutation(model, x, self.y, self.scale, groups)
        return pd.Series(by_feature, index=cols), by_group

    def record(self, kind, names, importances, before, miss, kept, note=""):
        number = len(self.rounds) + 1
        self.rounds.append(
            {
                "model": self.name, "round": number, "kind": kind, "tried": len(names),
                "features_before": before, "miss": miss, "base_miss": self.base,
                "kept": kept, "note": note,
            }
        )  # fmt: skip
        verdict = "kept" if kept else "put back"
        print(
            f"  round {number} ({kind}{' ' + note if note else ''}): {len(names)} out of {before}"
            f" -> miss {miss:.4f} against {self.base:.4f}: {verdict}",
            flush=True,
        )
        if kept:
            self.removed += [
                {
                    "model": self.name, "round": number, "kind": kind, "name": n,
                    "group": self.group_of[n], "importance": float(importances.get(n, np.nan)),
                }
                for n in names
            ]  # fmt: skip

    def ok(self, miss: float) -> bool:
        return miss <= self.base * (1 + self.tolerance)

    def run(self, cols: list[str]) -> list[str]:
        model, x, self.base = self.fit(cols)
        print(f"{self.name}: every feature ({len(cols)}): miss {self.base:.4f}", flush=True)
        feature_scores, group_scores = self.scores(model, x, cols)

        # 1. whole groups
        candidates = [g for g, score in group_scores.items() if score <= 0]
        print("  group shuffle (% rise):", {g: round(v, 3) for g, v in group_scores.items()})
        if candidates:
            in_group = {g: [c for c in cols if self.group_of[c] == g] for g in candidates}
            names = [c for g in candidates for c in in_group[g]]
            trial = [c for c in cols if c not in set(names)]
            new_model, new_x, miss = self.fit(trial)
            note = "+".join(candidates)
            self.record("groups", names, feature_scores, len(cols), miss, self.ok(miss), note)
            if self.ok(miss):
                cols, model, x = trial, new_model, new_x
            elif len(candidates) > 1:
                passed = []
                for g in candidates:
                    trial = [c for c in cols if c not in set(in_group[g])]
                    _, _, miss = self.fit(trial)
                    self.record("group alone", in_group[g], feature_scores, len(cols), miss,
                                False, g + (": passes" if self.ok(miss) else ""))  # fmt: skip
                    if self.ok(miss):
                        passed.append(g)
                if passed:
                    names = [c for g in passed for c in in_group[g]]
                    trial = [c for c in cols if c not in set(names)]
                    new_model, new_x, miss = self.fit(trial)
                    note = "+".join(passed)
                    self.record("groups", names, feature_scores, len(cols), miss, self.ok(miss),
                                note)  # fmt: skip
                    if self.ok(miss):
                        cols, model, x = trial, new_model, new_x

        # 2. lowest-scoring features, in rounds
        cut = CUT
        feature_scores, _ = self.scores(model, x, cols)
        while cut >= MIN_CUT and len(cols) > MIN_FEATURES:
            n_out = min(math.ceil(cut * len(cols)), len(cols) - MIN_FEATURES)
            names = feature_scores.sort_values(kind="stable").index[:n_out].tolist()
            trial = [c for c in cols if c not in set(names)]
            new_model, new_x, miss = self.fit(trial)
            kept = self.ok(miss)
            self.record("features", names, feature_scores, len(cols), miss, kept,
                        f"cut {cut:.0%}")  # fmt: skip
            if kept:
                cols, model, x = trial, new_model, new_x
                feature_scores, _ = self.scores(model, x, cols)
            else:
                cut /= 2
        return cols


def choose(rounds: pd.DataFrame, removed: pd.DataFrame, cols: list[str], margin: float = MARGIN):
    """Per model: (chosen list, its round, its miss, the last kept round's list).

    Round 0 is the full table. The chosen round is the latest kept round whose miss is
    within `margin` of the lowest miss over round 0 and every kept round.
    """
    out = {}
    for name, r in rounds.groupby("model", sort=False):
        kept_rounds = r[r.kept]
        misses = {0: float(r.base_miss.iloc[0])}
        misses.update(zip(kept_rounds["round"], kept_rounds.miss, strict=True))
        best = min(misses.values())
        chosen = max(n for n, miss in misses.items() if miss <= best * (1 + margin))
        gone = removed[removed.model == name]
        early = set(gone[gone["round"] <= chosen].name)
        every = set(gone.name)
        out[name] = (
            [c for c in cols if c not in early],
            chosen,
            misses[chosen],
            [c for c in cols if c not in every],
        )
    return out


def write_lists(tidy: Path, rounds, removed, dictionary, tag: str = "") -> None:
    cols = dictionary.name.tolist()
    picked = choose(rounds, removed, cols)
    for name, (kept, chosen, miss, smallest) in picked.items():
        (tidy / f"kept_features_{tag}{name}.txt").write_text("\n".join(kept) + "\n")
        (tidy / f"kept_features_{tag}{name}_smallest.txt").write_text("\n".join(smallest) + "\n")
        base = float(rounds[rounds.model == name].base_miss.iloc[0])
        print(
            f"{name}: list after round {chosen}: {len(kept)} features, miss {miss:.4f}"
            f" (full table {base:.4f}; smallest list {len(smallest)})"
        )
    print("\nFeatures kept, by group")
    print(summary(dictionary, {name: v[0] for name, v in picked.items()}).to_string())


def summary(dictionary: pd.DataFrame, kept: dict[str, list[str]]) -> pd.DataFrame:
    """Features kept per group, one column per model, beside the group's size."""
    out = {"in table": dictionary.groupby("group", sort=False).size()}
    for name, cols in kept.items():
        out[name] = dictionary[dictionary.name.isin(cols)].groupby("group").size()
    table = pd.DataFrame(out).fillna(0).astype(int)
    table.loc["total"] = table.sum()
    return table


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tidy-dir", type=Path, default=Path("data/tidy_long"))
    ap.add_argument("--models", nargs="+", default=PRUNED, choices=PRUNED)
    ap.add_argument(
        "--tolerance",
        type=float,
        default=0.0,
        help="a round is kept if its miss is within this share of the full-table miss",
    )
    ap.add_argument(
        "--choose-only",
        action="store_true",
        help="rewrite the kept lists from the saved rounds, without refitting",
    )
    ap.add_argument(
        "--ahead",
        action="store_true",
        help="prune the ahead model: the late groups are left out from the start",
    )
    args = ap.parse_args()
    tidy = args.tidy_dir
    dictionary = pd.read_parquet(tidy / "features_wide_dictionary.parquet")
    tag, file_tag = ("ahead_", "_ahead") if args.ahead else ("", "")
    if args.ahead:
        dictionary = dictionary[~dictionary.group.isin(LATE_GROUPS)].reset_index(drop=True)
    if args.choose_only:
        rounds = pd.read_parquet(tidy / f"prune_rounds{file_tag}.parquet")
        removed = pd.read_parquet(tidy / f"prune_removed{file_tag}.parquet")
        write_lists(tidy, rounds, removed, dictionary, tag)
        return
    df = pd.read_parquet(tidy / "features_wide.parquet")
    cols = dictionary.name.tolist()
    df = df[df.season <= VALIDATION]  # the test seasons are not read past this line
    train, valid = df[df.season <= TRAIN_THROUGH], df[df.season == VALIDATION]

    started = time.time()
    minutes_model = fit_model("minutes", train, cols)
    minutes_pred = minutes_model.predict(valid[cols].to_numpy(dtype="float32"))
    rounds, removed, kept = [], [], {}
    for name in args.models:
        pruner = Pruner(name, train, valid, dictionary, minutes_pred, args.tolerance)
        kept[name] = pruner.run(cols)
        rounds += pruner.rounds
        removed += pruner.removed
        last = [r for r in pruner.rounds if r["kept"]]
        final = last[-1]["miss"] if last else pruner.base
        print(
            f"{name}: kept {len(kept[name])} of {len(cols)}; miss {pruner.base:.4f} ->"
            f" {final:.4f}; {time.time() - started:.0f}s so far",
            flush=True,
        )
    suffix = file_tag + ("" if set(args.models) == set(PRUNED) else "_" + "_".join(args.models))
    rounds, removed = pd.DataFrame(rounds), pd.DataFrame(removed)
    rounds.to_parquet(tidy / f"prune_rounds{suffix}.parquet", index=False)
    removed.to_parquet(tidy / f"prune_removed{suffix}.parquet", index=False)
    write_lists(tidy, rounds, removed, dictionary, tag)


if __name__ == "__main__":
    main()
