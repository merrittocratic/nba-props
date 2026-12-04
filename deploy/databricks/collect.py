"""Gather the tuned settings written by tune.py into data/tidy_long/tuned_settings.json.

Run locally after the tuning job finishes (no cost: a file copy from the volume).

  uv run python deploy/databricks/collect.py                  # downloads via the CLI
  uv run python deploy/databricks/collect.py --local-dir DIR  # reads tuned/*.json from DIR

  uv run python deploy/databricks/collect.py --ahead          # ahead model: tuned_ahead/
                                                              # -> tuned_settings_ahead.json

Downloading uses `databricks fs cp -r --profile DEFAULT` on <volume>/stat_model/tuned. Smoke
files (smoke_*.json) are skipped. Prints a table of inner-split and 2025 misses, fixed
against tuned.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

VOLUME = "/Volumes/themerrittocracytest/nba_props/landing"
ORDER = ["minutes", "rate_pts", "rate_reb", "rate_ast", "rate_fg3m",
         "onestep_pts", "onestep_reb", "onestep_ast", "onestep_fg3m", "ridge"]  # fmt: skip


def download(volume: str, profile: str, dest: Path, folder: str = "tuned") -> None:
    src = f"dbfs:{volume}/stat_model/{folder}"
    subprocess.run(
        ["databricks", "fs", "cp", "-r", "--overwrite", src, str(dest), "--profile", profile],
        check=True,
    )


def read_all(folder: Path) -> dict:
    found = {}
    for path in sorted(folder.glob("*.json")):
        if path.name.startswith("smoke_"):
            continue
        found[path.stem] = json.loads(path.read_text())
    return found


def flatten(settings: dict) -> dict:
    """One top-level entry per model, as statmodel.load_tuned reads them: the ridge result
    (one file, five targets) becomes ridge_minutes, ridge_pts, ... each with best_params."""
    flat = {}
    for name, r in settings.items():
        if name == "ridge":
            for target, v in r["targets"].items():
                flat[f"ridge_{target}"] = v
        else:
            flat[name] = r
    return flat


def shown(value) -> str:
    """A 2024-25 miss, or "pending" when the task stopped before its final refits."""
    return "pending" if value is None else f"{value:.4f}"


def rows(settings: dict) -> list[tuple]:
    out = []
    ridge = [f"ridge_{t}" for t in ("minutes", "pts", "reb", "ast", "fg3m")]
    order = [n for n in ORDER if n != "ridge"] + ridge
    for name in order + [k for k in settings if k not in order]:
        v = settings.get(name)
        if v is None:
            out.append((name, "missing", "", "", "", "", "", ""))
            continue
        for label in [name]:
            out.append((
                label, v["trials_completed"], f"{v['inner_miss_fixed']:.4f}",
                f"{v['inner_miss_best']:.4f}", shown(v.get("valid_miss_fixed")),
                shown(v.get("valid_miss_best")),
                "cut" if v["timeout_cut_short"] else "full",
                json.dumps(v["best_params"]),
            ))  # fmt: skip
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-dir", help="folder already holding tuned/*.json")
    ap.add_argument("--volume", default=VOLUME)
    ap.add_argument("--profile", default="DEFAULT")
    ap.add_argument("--ahead", action="store_true", help="ahead model: reads tuned_ahead/")
    ap.add_argument("--out", help="default data/tidy_long/tuned_settings[_ahead].json")
    args = ap.parse_args()
    if args.out is None:
        name = "tuned_settings_ahead.json" if args.ahead else "tuned_settings.json"
        args.out = f"data/tidy_long/{name}"

    if args.local_dir:
        settings = read_all(Path(args.local_dir))
    else:
        with tempfile.TemporaryDirectory() as tmp:
            folder = "tuned_ahead" if args.ahead else "tuned"
            download(args.volume, args.profile, Path(tmp), folder)
            settings = read_all(Path(tmp))
    if not settings:
        raise SystemExit("no tuned/*.json files found")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    settings = flatten(settings)
    out.write_text(json.dumps(settings, indent=2))

    head = ("model", "trials", "inner fixed", "inner tuned", "2025 fixed", "2025 tuned",
            "study", "best params")  # fmt: skip
    table = [head, *rows(settings)]
    widths = [max(len(str(r[i])) for r in table) for i in range(len(head) - 1)]
    for r in table:
        print("  ".join(str(r[i]).ljust(widths[i]) for i in range(len(head) - 1)), r[-1])
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
