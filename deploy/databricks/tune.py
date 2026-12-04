"""Optuna tuning for one stat-model task, built to run as a Databricks serverless task.

One run tunes ONE model: `minutes`, a rate model (`rate_pts`, `rate_reb`, `rate_ast`,
`rate_fg3m`), a one-step model (`onestep_<stat>`, the stat fitted directly), or `ridge`
(the ridge penalty for all five targets, cheap). Self-contained: no nbaprops import, the
task gets only this file. Mirrors src/nbaprops/statmodel.py (poisson boosted trees, the
minutes x rate family: rate fitted on games of 4+ minutes on stat / minutes * 36, weighted
by minutes).

Time split. Seasons are labelled by their end year. Rows after 2025 are dropped right after
loading, so the test seasons are never read into a model. The search fits on season <= 2023
and scores on season 2024 (the 2023-24 season). Only at the end of a study, once, the best
settings and the current fixed settings are refitted on season <= 2024 and scored on 2025.

Expectation (written before any run, gates nothing): the fixed setting is close to a
reasonable boosted-tree setting, so tuning should shave a small amount off the inner miss,
on the order of 1 to 3 percent for minutes and points, less for threes. The 2025 miss of
the tuned setting should land within about 1 percent of its inner-split gain, and could be
slightly worse. Ridge should gain little: its penalty of 300 was picked by hand.

Objective (average miss on the check season, lower is better):
  minutes, onestep: mean absolute error on every season-2024 row.
  rate: minutes-weighted absolute error of the per-36 rate on season-2024 rows with 4+
    minutes, mean(|rate_pred - rate| * minutes / 36), which equals the miss on the stat
    itself when the minutes are known.

Trial 0 is the current fixed setting (learning_rate 0.04, 24 leaves, min_samples_leaf 60,
l2 1.0, max_features 0.5, no depth limit), so the search can only match or beat it on the
inner split. The search uses a high tree cap (2000) with early stopping on a random 10
percent slice deciding the tree count; the fixed setting keeps its own cap of 600.

Ahead model (--ahead, added 2026-12-03). Reads kept_features_ahead_<model>.txt (the lists
pruned without the late groups: availability, teammates out, game market) and writes to
tuned_ahead/ so the tip-off settings in tuned/ are untouched. Everything else is the same.
Expectation (written before the run, gates nothing): as with the tip-off model, minutes
improves by about 0.4 percent on 2025 (4.743 to about 4.72) and minutes x rate on the four
stats by 0.1 percent or less.

Usage (see deploy/databricks/README.md):
  tune.py --model minutes --trials 50 --timeout-minutes 60
  tune.py --model minutes --trials 50 --timeout-minutes 180 --ahead
"""

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

VOLUME_DEFAULT = "/Volumes/themerrittocracytest/nba_props/landing"
EXPERIMENT_DEFAULT = "/Shared/nba-props-baseline"
STATS = ["pts", "reb", "ast", "fg3m"]
MODELS = ["minutes", *[f"rate_{s}" for s in STATS], *[f"onestep_{s}" for s in STATS], "ridge"]
RIDGE_TARGETS = ["minutes", *STATS]
LAST_SEASON = 2025  # rows after this season are dropped on load
INNER_TRAIN_THROUGH, INNER_CHECK = 2023, 2024
FINAL_TRAIN_THROUGH, VALIDATION = 2024, 2025
MIN_RATE_MINUTES = 4
SEED = 42
SEARCH_MAX_ITER = 2000
FIXED_MAX_ITER = 600
FIXED_PARAMS = dict(
    learning_rate=0.04, max_leaf_nodes=24, min_samples_leaf=60, l2_regularization=1.0,
    max_features=0.5, max_depth=None,
)  # fmt: skip
FIXED_ALPHA = 300.0
MAX_DEPTH_CHOICES = [None, 4, 5, 6, 7, 8, 9, 10, 11, 12]
SMOKE_ROWS_PER_SEASON = 1500
SMOKE_FEATURES = 60


def say(*args) -> None:
    print(*args, flush=True)


# ---------------------------------------------------------------------------------------
# feature lists and data
# ---------------------------------------------------------------------------------------


def read_list(path: str) -> list[str] | None:
    """One feature name per line; None when the file does not exist."""
    if not os.path.exists(path):
        return None
    with open(path) as handle:
        return [line.strip() for line in handle if line.strip()]


def load_kept_lists(stat_dir: str, ahead: bool = False) -> dict[str, list[str] | None]:
    names = ["minutes", *[f"rate_{s}" for s in STATS]]
    stem = "kept_features_ahead_" if ahead else "kept_features_"
    return {n: read_list(f"{stat_dir}/{stem}{n}.txt") for n in names}


def resolve_features(model: str, kept: dict, dictionary: list[str]) -> list[str]:
    """Feature columns for one model, in dictionary order.

    minutes -> minutes list; rate_<s> -> rate list for s; onestep_<s> -> union of the minutes
    list and that stat's rate list. A missing list falls back to every dictionary feature,
    loudly.
    """

    def one(key: str) -> list[str]:
        names = kept.get(key)
        if names is None:
            say("!" * 78)
            say(f"!! kept list for {key} is MISSING: using ALL {len(dictionary)} features")
            say("!" * 78)
            return list(dictionary)
        known = set(dictionary)
        extra = [n for n in names if n not in known]
        if extra:
            say(f"warning: {len(extra)} names in the kept list for {key} not in dictionary, "
                f"ignored (first: {extra[:3]})")  # fmt: skip
        return [n for n in names if n in known]

    if model == "minutes":
        wanted = set(one("minutes"))
    elif model.startswith("rate_"):
        wanted = set(one(model))
    elif model.startswith("onestep_"):
        wanted = set(one("minutes")) | set(one(f"rate_{model.split('_', 1)[1]}"))
    else:
        raise ValueError(f"no feature list for model {model}")
    return [n for n in dictionary if n in wanted]


def feature_sets(model: str, kept: dict, dictionary: list[str]) -> dict[str, list[str]]:
    """Named feature sets a task needs. Rate tasks also need the minutes set for the final
    minutes x rate figure; ridge needs one set per target."""
    if model == "ridge":
        sets = {"minutes": resolve_features("minutes", kept, dictionary)}
        for s in STATS:
            sets[s] = resolve_features(f"onestep_{s}", kept, dictionary)
        return sets
    sets = {"main": resolve_features(model, kept, dictionary)}
    if model.startswith("rate_"):
        sets["minutes"] = resolve_features("minutes", kept, dictionary)
    return sets


def load_table(stat_dir: str, columns: list[str], smoke: bool = False) -> pd.DataFrame:
    """Read the needed columns and drop every row after the validation season at once."""
    import pyarrow.parquet as pq

    path = f"{stat_dir}/features_wide.parquet"
    have = set(pq.read_schema(path).names)
    meta = ["season", "minutes", *STATS]
    feats = [c for c in columns if c in have]
    if len(feats) < len(columns):
        say(f"warning: {len(columns) - len(feats)} wanted features not in the table, ignored")
    table = pd.read_parquet(path, columns=list(dict.fromkeys(meta + feats)))
    table = table[table.season <= LAST_SEASON].reset_index(drop=True)
    table[feats] = table[feats].astype("float32")
    table = table.dropna(subset=["minutes", *STATS]).reset_index(drop=True)
    if smoke:
        parts = [
            g.sample(n=min(len(g), SMOKE_ROWS_PER_SEASON), random_state=SEED)
            for _, g in table.groupby("season")
        ]
        table = pd.concat(parts).reset_index(drop=True)
    return table


# ---------------------------------------------------------------------------------------
# models and scoring
# ---------------------------------------------------------------------------------------


def parse_model(model: str) -> tuple[str, str]:
    """-> (kind, target column). kind is minutes, rate or onestep."""
    if model == "minutes":
        return "minutes", "minutes"
    kind, stat = model.split("_", 1)
    return kind, stat


def make_hgb(params: dict, max_iter: int):
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(
        loss="poisson", max_iter=max_iter, early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=30, random_state=SEED, **params,
    )  # fmt: skip


def fit_score(kind: str, target: str, params: dict, max_iter: int, train, check, cols):
    """Fit on `train`, score on `check`. -> (miss, trees used, fitted model).

    For rate models the miss is the minutes-weighted miss of the per-36 rate on check rows
    with 4+ minutes. Otherwise it is the mean absolute error on every check row.
    """
    model = make_hgb(params, max_iter)
    t0 = time.time()
    if kind == "rate":
        long = train[train.minutes >= MIN_RATE_MINUTES]
        model.fit(long[cols], long[target] / long.minutes * 36, sample_weight=long.minutes)
        rows = check[check.minutes >= MIN_RATE_MINUTES]
        rate_actual = rows[target] / rows.minutes * 36
        miss = float(((model.predict(rows[cols]) - rate_actual).abs() * rows.minutes / 36).mean())
    else:
        model.fit(train[cols], train[target])
        miss = float((model.predict(check[cols]) - check[target]).abs().mean())
    model.fit_seconds_ = time.time() - t0
    return miss, int(model.n_iter_), model


def suggest_params(trial) -> dict:
    return dict(
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
        max_leaf_nodes=trial.suggest_int("max_leaf_nodes", 8, 96, log=True),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 20, 300, log=True),
        l2_regularization=trial.suggest_float("l2_regularization", 0.01, 30.0, log=True),
        max_features=trial.suggest_float("max_features", 0.2, 1.0),
        max_depth=trial.suggest_categorical("max_depth", MAX_DEPTH_CHOICES),
    )


def split(table: pd.DataFrame):
    """Inner split for the search: train through 2023, check on 2024."""
    return table[table.season <= INNER_TRAIN_THROUGH], table[table.season == INNER_CHECK]


def open_run(mlflow, **kwargs):
    """mlflow.start_run, or a no-op context if tracking fails (the study matters more)."""
    import contextlib

    try:
        return mlflow.start_run(**kwargs)
    except Exception as err:
        say(f"warning: mlflow start_run failed, continuing without it: {err}")
        return contextlib.nullcontext()


def log_trial_mlflow(mlflow, number, params, metrics) -> None:
    try:
        with mlflow.start_run(run_name=f"trial-{number}", nested=True):
            mlflow.log_params({k: str(v) for k, v in params.items()})
            mlflow.log_metrics(metrics)
    except Exception as err:  # logging must never kill a study
        say(f"warning: mlflow trial logging failed: {err}")


def run_study(kind, target, table, cols, trials, timeout_minutes, mlflow, label=""):
    """Optuna study for a boosted model. -> (study, trial-0 info). Scores season 2024 only."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    train, check = split(table)
    say(f"[{label or target}] inner split: train {len(train):,} rows, check {len(check):,} rows")
    info = {}

    def objective(trial):
        params = suggest_params(trial)
        miss, trees, model = fit_score(kind, target, params, SEARCH_MAX_ITER, train, check, cols)
        trial.set_user_attr("trees", trees)
        trial.set_user_attr("fit_seconds", model.fit_seconds_)
        info[trial.number] = (miss, trees)
        log_trial_mlflow(
            mlflow, trial.number, params,
            {"inner_miss": miss, "trees_used": trees, "fit_seconds": model.fit_seconds_},
        )  # fmt: skip
        say(f"[{label or target}] trial {trial.number}: miss {miss:.4f}, trees {trees}, "
            f"fit {model.fit_seconds_:.0f}s")  # fmt: skip
        return miss

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.enqueue_trial(dict(FIXED_PARAMS))  # trial 0 is the current fixed setting
    study.optimize(objective, n_trials=trials, timeout=timeout_minutes * 60, catch=(Exception,))
    return study


def complete(study) -> list:
    import optuna

    return [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]


def fixed_inner(kind, target, table, cols, study):
    """Inner-split miss of the fixed setting (cap 600). Trial 0 already holds it when its
    early stopping ended before 600 trees; otherwise refit with the 600 cap."""
    t0 = [t for t in complete(study) if t.number == 0]
    if t0 and t0[0].user_attrs["trees"] < FIXED_MAX_ITER:
        return t0[0].value, t0[0].user_attrs["trees"]
    train, check = split(table)
    miss, trees, _ = fit_score(kind, target, FIXED_PARAMS, FIXED_MAX_ITER, train, check, cols)
    return miss, trees


def best_params_clean(params: dict) -> dict:
    out = dict(params)
    out["max_iter"] = SEARCH_MAX_ITER
    return out


def final_validation(model, kind, target, table, cols, best, tuned_dir, sets, prefix):
    """Refit best and fixed on season <= 2024, score 2025 once. -> dict of figures."""
    train = table[table.season <= FINAL_TRAIN_THROUGH]
    valid = table[table.season == VALIDATION]
    say(f"[{model}] FINAL: train {len(train):,} rows (<=2024), validation {len(valid):,} (2025)")
    out = {"validation_rows": int(len(valid))}
    fits = {}
    for name, params, cap in (
        ("best", best, SEARCH_MAX_ITER),
        ("fixed", FIXED_PARAMS, FIXED_MAX_ITER),
    ):
        miss, trees, fitted = fit_score(kind, target, params, cap, train, valid, cols)
        fits[name] = fitted
        out[f"valid_miss_{name}"] = miss
        out[f"valid_trees_{name}"] = trees
        say(f"[{model}] 2025 miss, {name} setting: {miss:.4f} ({trees} trees)")
    if kind == "rate":
        # minutes x rate on the stat, using a minutes model refitted on <= 2024
        mpath = f"{tuned_dir}/{prefix}minutes.json"
        mcols = sets["minutes"]
        if os.path.exists(mpath):
            with open(mpath) as handle:
                saved = json.load(handle)["best_params"]
            mparams = {k: v for k, v in saved.items() if k != "max_iter"}
            mcap, source = int(saved.get("max_iter", SEARCH_MAX_ITER)), f"tuned ({mpath})"
        else:
            mparams, mcap, source = FIXED_PARAMS, FIXED_MAX_ITER, "fixed setting (no tuned minutes)"
        say(f"[{model}] minutes model for minutes x rate: {source}")
        mmodel = make_hgb(mparams, mcap).fit(train[mcols], train.minutes)
        minutes_pred = mmodel.predict(valid[mcols])
        for name in ("best", "fixed"):
            stat_pred = fits[name].predict(valid[cols]) / 36 * minutes_pred
            out[f"valid_miss_stat_minutes_x_rate_{name}"] = float(
                np.abs(valid[target] - stat_pred).mean()
            )
        out["minutes_model_settings"] = source
        out["valid_miss_note"] = (
            "valid_miss_* is the rate miss given actual minutes (minutes-weighted, 4+ minute "
            "rows); valid_miss_stat_minutes_x_rate_* is the miss on the stat itself"
        )
    return out


def write_result(result, tuned_dir, prefix, model, start, loaded, mc, smoke) -> str:
    result["seconds"] = round(time.time() - start, 1)
    result["load_seconds"] = round(loaded - start, 1)
    result["machine"] = mc
    result["smoke"] = smoke
    os.makedirs(tuned_dir, exist_ok=True)
    out_path = f"{tuned_dir}/{prefix}{model}.json"
    with open(out_path, "w") as handle:
        json.dump(result, handle, indent=2, default=str)
    return out_path


def machine() -> dict:
    try:
        memory_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, OSError, AttributeError):
        memory_gb = float("nan")
    return {"cores": os.cpu_count(), "memory_gb": round(memory_gb, 1)}


# ---------------------------------------------------------------------------------------
# ridge
# ---------------------------------------------------------------------------------------


def ridge_study(target, table, cols, trials, timeout_minutes, mlflow, tuned_dir, prefix):
    """Tune the ridge penalty for one target. Imputer and scaler are fitted once per split,
    so a trial is just one Ridge solve."""
    import optuna
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    train, check = split(table)
    prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # columns that are entirely blank
        xtr = prep.fit_transform(train[cols])
        xck = prep.transform(check[cols])

    def miss_for(alpha):
        model = Ridge(alpha=alpha).fit(xtr, train[target])
        return float(np.abs(np.clip(model.predict(xck), 0, None) - check[target]).mean())

    def objective(trial):
        alpha = trial.suggest_float("alpha", 1.0, 30000.0, log=True)
        t0 = time.time()
        miss = miss_for(alpha)
        log_trial_mlflow(mlflow, trial.number, {"target": target, "alpha": alpha},
                         {"inner_miss": miss, "fit_seconds": time.time() - t0})  # fmt: skip
        say(f"[ridge {target}] trial {trial.number}: alpha {alpha:.1f}, miss {miss:.4f}")
        return miss

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.enqueue_trial({"alpha": FIXED_ALPHA})
    study.optimize(objective, n_trials=trials, timeout=timeout_minutes * 60, catch=(Exception,))
    done = complete(study)
    if not done:
        raise RuntimeError(f"ridge {target}: no trial completed")
    best_alpha = study.best_params["alpha"]
    fixed_miss = [t.value for t in done if t.number == 0]
    fixed_miss = fixed_miss[0] if fixed_miss else miss_for(FIXED_ALPHA)

    final_train = table[table.season <= FINAL_TRAIN_THROUGH]
    valid = table[table.season == VALIDATION]
    valid_miss = {}
    for name, alpha in (("best", best_alpha), ("fixed", FIXED_ALPHA)):
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=alpha))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe.fit(final_train[cols], final_train[target])
        pred = np.clip(pipe.predict(valid[cols]), 0, None)
        valid_miss[name] = float(np.abs(pred - valid[target]).mean())
    say(f"[ridge {target}] alpha {best_alpha:.1f} (fixed {FIXED_ALPHA}); 2025 miss "
        f"{valid_miss['best']:.4f} vs {valid_miss['fixed']:.4f}")  # fmt: skip
    return {
        "best_params": {"alpha": best_alpha},
        "inner_miss_best": study.best_value,
        "inner_miss_fixed": fixed_miss,
        "valid_miss_best": valid_miss["best"],
        "valid_miss_fixed": valid_miss["fixed"],
        "fixed_params": {"alpha": FIXED_ALPHA},
        "trials_completed": len(done),
        "trials_failed": sum(t.state.name == "FAIL" for t in study.trials),
        "trials_requested": trials,
        "timeout_cut_short": len(study.trials) < trials,
        "feature_count": len(cols),
    }


# ---------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------


def setup_mlflow(experiment: str):
    try:
        import mlflow

        mlflow.set_experiment(experiment)
        return mlflow
    except Exception as err:
        say(f"warning: mlflow unavailable, trials will not be logged: {err}")

        class Stub:
            def start_run(self, *a, **k):
                import contextlib

                return contextlib.nullcontext()

            def __getattr__(self, name):
                return lambda *a, **k: None

        return Stub()


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--ridge-trials", type=int, default=25, help="trials per ridge target")
    ap.add_argument("--timeout-minutes", type=float, default=60.0,
                    help="study wall-clock limit; stops cleanly, still writes")  # fmt: skip
    ap.add_argument("--volume", default=VOLUME_DEFAULT)
    ap.add_argument("--experiment", default=EXPERIMENT_DEFAULT)
    ap.add_argument("--smoke", action="store_true", help="tiny sample, 2 trials, cheap check")
    ap.add_argument(
        "--ahead",
        action="store_true",
        help="ahead model: the ahead kept lists, results in tuned_ahead/",
    )
    args = ap.parse_args(argv)

    start = time.time()
    trials = 2 if args.smoke else args.trials
    ridge_trials = 2 if args.smoke else args.ridge_trials
    prefix = "smoke_" if args.smoke else ""
    stat_dir = f"{args.volume}/stat_model"
    tuned_dir = f"{stat_dir}/tuned_ahead" if args.ahead else f"{stat_dir}/tuned"
    mc = machine()
    say(f"model {args.model}; cores {mc['cores']}, memory {mc['memory_gb']} GB; "
        f"trials {trials}, timeout {args.timeout_minutes} min; smoke {args.smoke}; "
        f"ahead {args.ahead}; results in {tuned_dir}")  # fmt: skip

    dictionary = pd.read_parquet(f"{stat_dir}/features_wide_dictionary.parquet").name.tolist()
    kept = load_kept_lists(stat_dir, ahead=args.ahead)
    sets = feature_sets(args.model, kept, dictionary)
    if args.smoke:
        sets = {k: v[:SMOKE_FEATURES] for k, v in sets.items()}
    needed = list(dict.fromkeys(c for cols in sets.values() for c in cols))
    table = load_table(stat_dir, needed, smoke=args.smoke)
    for k in sets:
        sets[k] = [c for c in sets[k] if c in table.columns]
    loaded = time.time()
    say(f"loaded {len(table):,} rows, seasons {table.season.min()}-{table.season.max()}, "
        f"{len(needed)} features in {loaded - start:.0f}s")  # fmt: skip
    assert table.season.max() <= LAST_SEASON

    mlflow = setup_mlflow(args.experiment)
    tags = ("ahead-" if args.ahead else "") + ("smoke-" if args.smoke else "")
    run_name = f"tune-{tags}{args.model}"
    with open_run(mlflow, run_name=run_name):
        try:
            mlflow.log_params({"model": args.model, "trials": trials,
                               "timeout_minutes": args.timeout_minutes,
                               "features": len(needed), "smoke": args.smoke,
                               "ahead": args.ahead})  # fmt: skip
        except Exception as err:
            say(f"warning: mlflow param logging failed: {err}")

        if args.model == "ridge":
            per_target = {}
            per_timeout = args.timeout_minutes / len(RIDGE_TARGETS)
            for target in RIDGE_TARGETS:
                cols = sets["minutes" if target == "minutes" else target]
                with open_run(mlflow, run_name=f"ridge-{target}", nested=True):
                    per_target[target] = ridge_study(
                        target, table, cols, ridge_trials, per_timeout, mlflow, tuned_dir, prefix
                    )
            result = {"model": "ridge", "ahead": args.ahead, "targets": per_target}
        else:
            kind, target = parse_model(args.model)
            cols = sets["main"]
            study = run_study(kind, target, table, cols, trials, args.timeout_minutes, mlflow,
                              label=args.model)  # fmt: skip
            done = complete(study)
            if not done:
                raise RuntimeError("no trial completed")
            studied = time.time()
            best = dict(study.best_params)
            fixed_miss, fixed_trees = fixed_inner(kind, target, table, cols, study)
            result = {
                "model": args.model,
                "ahead": args.ahead,
                "best_params": best_params_clean(best),
                "fixed_params": {**FIXED_PARAMS, "max_iter": FIXED_MAX_ITER},
                "best_trial_number": study.best_trial.number,
                "trees_used": study.best_trial.user_attrs["trees"],
                "trees_used_fixed": fixed_trees,
                "inner_miss_best": study.best_value,
                "inner_miss_fixed": fixed_miss,
                "inner_split": "train season <= 2023, check season 2024",
                "validation_split": "train season <= 2024, validation season 2025",
                "trials_completed": len(done),
                "trials_failed": sum(t.state.name == "FAIL" for t in study.trials),
                "trials_requested": trials,
                "study_seconds": round(studied - loaded, 1),
                "timeout_cut_short": len(study.trials) < trials,
                "feature_count": len(cols),
                "final_validation": "pending",
            }
            # save the search now: the final refits can be slow, and a killed task keeps this
            write_result(result, tuned_dir, prefix, args.model, start, loaded, mc, args.smoke)
            final = final_validation(
                args.model, kind, target, table, cols, best, tuned_dir, sets, prefix
            )
            result.update(final)
            result["final_validation"] = "done"
        out_path = write_result(result, tuned_dir, prefix, args.model, start, loaded, mc,
                                args.smoke)  # fmt: skip
        say(json.dumps(result, indent=2, default=str))
        say(f"wrote {out_path}; total {result['seconds']:.0f}s")
        try:
            mlflow.log_dict(result, "result.json")
        except Exception as err:
            say(f"warning: mlflow result logging failed: {err}")
    return result


if __name__ == "__main__":
    main(sys.argv[1:])
