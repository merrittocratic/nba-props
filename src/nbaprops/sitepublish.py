r"""Publish the built public pages: copy them into a clone of the site repo and push.

    python -m nbaprops.sitepublish --public data/site_build/public \
        --site-repo ~/merrittocratic.github.io

The site is GitHub Pages serving the default branch of the site repo, so publishing is a git
push. This step uses whatever git access the machine already has for that repo (the clone's
own remote); it holds no secret, reads none and prints none.

What it does, in order:
1. Stops (exit 1) when a built page is missing or still holds the template's empty data
   marker, when --site-repo is not a git clone, or when that clone has uncommitted changes.
2. `git pull --ff-only`, so a change made to the site repo elsewhere is kept.
3. Copies only the files it owns (PAGES below: the two pages and nba/data.json, the page's
   data as a file for the question box's Worker). Nothing else in the site repo is touched or
   deleted: CNAME (the custom domain), README and any hand-made page stay as they are.
4. When the pages differ from the committed ones only by the "built" time stamp, it restores
   them and stops with exit 0: nothing new to show, no commit. Hourly builds on a day without
   new lines or injury changes therefore add nothing to the site repo's history.
5. Otherwise commits those pages ("Site build <UTC time>") and pushes the current branch.
   With --no-push the commit is made and not pushed (for a first look on the Mini).

Two publishers share the one clone on the Mini: this one, and boxscore-prophet's
scripts/site_publish.sh for nfl/index.html. Both hold the same lock while they work, a folder
named <clone>.publish.lock beside the clone (made with mkdir, removed on exit; three tries five
seconds apart; a lock older than 15 minutes is taken as left by a crashed run and removed), so
the two never copy or commit at the same moment. If the copy or the commit fails, this
publisher's pages are put back as committed, so a failed run cannot leave the clone with
uncommitted changes that would stop every later run of both publishers. A commit whose push
failed is pushed by the next run, even when the pages have not changed since.

Git never asks for a password here (GIT_TERMINAL_PROMPT=0): without working access the push
fails with exit 1 and the reason in the log, it does not hang a launchd job.

Expectation, written before the first run (2026-12-12): in a scratch clone of a local bare
repo, a first publish makes one commit holding the two pages and leaves CNAME alone; a second
publish of the same pages with a later "built" stamp makes no commit; a changed page makes a
second commit; a dirty clone or a missing page stops with exit 1 before anything is copied.
Observed (2026-12-12, tests/test_sitepublish.py and a scratch run with the real pages): as
expected; the two pages are 2 KB and 346 KB, and a publish takes under a second locally.

Lock, restore and late push added 2026-12-13 after reading the NFL publisher. Expectation: a
held lock stops this publisher with exit 1 before anything is copied and is left in place; a
lock older than 15 minutes is removed and the publish goes ahead; a commit that fails after the
copy leaves `git status` clean; an unpushed commit goes out on the next run with unchanged
pages. Observed (tests/test_sitepublish.py): as expected.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

PAGES = ("index.html", "nba/index.html", "nba/data.json")
EMPTY_DATA = "/*DATA*/null"
BUILT_STAMP = re.compile(r'"built":"[^"]*"')
GIT_TIMEOUT = 180
LOCK_TRIES = 3
LOCK_WAIT = 5.0  # seconds between tries
LOCK_STALE = 15 * 60  # a lock older than this was left by a crashed run


class PublishError(Exception):
    pass


def git(repo: Path, *args: str) -> str:
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    try:
        done = subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            text=True,
            env=env,
            timeout=GIT_TIMEOUT,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise PublishError(f"git {args[0]} did not finish in {GIT_TIMEOUT} s") from exc
    if done.returncode:
        raise PublishError(f"git {' '.join(args)} failed: {done.stderr.strip()}")
    return done.stdout


def same_but_stamp(old: str, new: str) -> bool:
    return BUILT_STAMP.sub("", old) == BUILT_STAMP.sub("", new)


def check_pages(public: Path) -> None:
    for page in PAGES:
        path = public / page
        if not path.exists():
            raise PublishError(f"missing built page {path}")
        if EMPTY_DATA in path.read_text():
            raise PublishError(f"{path} still holds the empty data marker")


def lock_path(repo: Path) -> Path:
    """The lock folder beside the clone, the same one boxscore-prophet's site_publish.sh takes."""
    return Path(str(repo).rstrip("/") + ".publish.lock")


def take_lock(repo: Path, tries: int = LOCK_TRIES, wait: float = LOCK_WAIT) -> Path:
    lock = lock_path(repo)
    try:
        if time.time() - lock.stat().st_mtime > LOCK_STALE:
            print(f"removing a lock older than {LOCK_STALE // 60} minutes", file=sys.stderr)
            lock.rmdir()
    except OSError:
        pass  # no lock there, or it went away meanwhile
    for attempt in range(tries):
        try:
            lock.mkdir()
            return lock
        except FileExistsError:
            if attempt + 1 < tries:
                time.sleep(wait)
    raise PublishError(f"another publisher holds {lock}")


def unpushed(repo: Path) -> bool:
    try:
        return bool(git(repo, "rev-list", "@{u}..HEAD").strip())
    except PublishError:
        return False  # no upstream branch set: nothing to compare with


def restore(repo: Path) -> None:
    """Put this publisher's pages back as committed, so a failed run leaves the clone clean."""
    for page in PAGES:
        try:
            git(repo, "reset", "-q", "--", page)
            try:
                git(repo, "cat-file", "-e", f"HEAD:{page}")
            except PublishError:
                (repo / page).unlink(missing_ok=True)  # never committed: remove the copy
            else:
                git(repo, "checkout", "--", page)
        except (PublishError, OSError) as exc:
            print(f"could not restore {page}: {exc}", file=sys.stderr)


def publish(
    public: Path,
    repo: Path,
    push: bool = True,
    now: datetime | None = None,
    lock_tries: int = LOCK_TRIES,
    lock_wait: float = LOCK_WAIT,
) -> str:
    """Copy, commit and push. Returns one line saying what happened."""
    check_pages(public)
    if not (repo / ".git").exists():
        raise PublishError(f"{repo} is not a git clone of the site repo")
    lock = take_lock(repo, lock_tries, lock_wait)
    try:
        return _publish(public, repo, push, now)
    finally:
        try:
            lock.rmdir()
        except OSError:
            pass


def _publish(public: Path, repo: Path, push: bool, now: datetime | None) -> str:
    if git(repo, "status", "--porcelain").strip():
        raise PublishError(f"{repo} has uncommitted changes; not touching it")
    has_remote = bool(git(repo, "remote").strip())
    if has_remote:
        git(repo, "pull", "--ff-only")
    changed = False
    for page in PAGES:
        target = repo / page
        new = (public / page).read_text()
        old = target.read_text() if target.exists() else None
        if old is None or not same_but_stamp(old, new):
            changed = True
    if not changed:
        if push and has_remote and unpushed(repo):
            git(repo, "push", "origin", "HEAD")
            return "pages unchanged; pushed an earlier commit that had not reached the remote"
        return "no change apart from the build time; nothing published"
    stamp = (now or datetime.now(UTC)).strftime("%Y-%m-%d %H:%M UTC")
    try:
        for page in PAGES:
            target = repo / page
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(public / page, target)
        git(repo, "add", "--", *PAGES)
        git(repo, "commit", "-m", f"Site build {stamp}", "--", *PAGES)
    except (PublishError, OSError):
        restore(repo)
        raise
    if not push:
        return f"committed 'Site build {stamp}', not pushed (--no-push)"
    if not has_remote:
        raise PublishError(f"{repo} has no remote to push to")
    git(repo, "push", "origin", "HEAD")
    return f"published 'Site build {stamp}'"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--public", type=Path, default=Path("data/site_build/public"))
    ap.add_argument("--site-repo", type=Path, required=True, help="clone of the site repo")
    ap.add_argument("--no-push", action="store_true", help="commit in the clone, do not push")
    args = ap.parse_args(argv)
    try:
        print(publish(args.public, args.site_repo.expanduser(), push=not args.no_push))
    except PublishError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
