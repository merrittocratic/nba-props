"""nbaprops.sitepublish: built pages into a clone of the site repo, committed and pushed."""

import os
import subprocess
import time
from pathlib import Path

import pytest

from nbaprops import sitepublish


def run(cwd: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout


def pages(public: Path, built: str, body: str = "ranges") -> None:
    (public / "nba").mkdir(parents=True, exist_ok=True)
    (public / "index.html").write_text("<html>home</html>")
    (public / "nba" / "index.html").write_text(
        f'<script>var DATA = {{"built":"{built}","x":"{body}"}};</script>'
    )
    (public / "nba" / "data.json").write_text(f'{{"built":"{built}","x":"{body}"}}')


@pytest.fixture
def site(tmp_path):
    bare = tmp_path / "site.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(bare)], check=True)
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", str(bare), str(clone)], check=True)
    run(clone, "config", "user.name", "Test")
    run(clone, "config", "user.email", "test@example.invalid")
    run(clone, "checkout", "-q", "-b", "main")
    (clone / "CNAME").write_text("example.invalid\n")
    run(clone, "add", "CNAME")
    run(clone, "commit", "-q", "-m", "domain")
    run(clone, "push", "-q", "-u", "origin", "main")
    public = tmp_path / "public"
    return bare, clone, public


def commits(repo: Path) -> int:
    return len(run(repo, "log", "--oneline", "main").splitlines())


def test_publish_commits_pushes_and_keeps_cname(site):
    bare, clone, public = site
    pages(public, "09:00")
    said = sitepublish.publish(public, clone)
    assert said.startswith("published")
    assert commits(bare) == 2
    assert (clone / "CNAME").read_text() == "example.invalid\n"
    names = run(bare, "show", "--name-only", "--format=", "main").split()
    assert sorted(names) == ["index.html", "nba/data.json", "nba/index.html"]


def test_only_the_build_time_changed_makes_no_commit(site):
    bare, clone, public = site
    pages(public, "09:00")
    sitepublish.publish(public, clone)
    pages(public, "10:00")
    said = sitepublish.publish(public, clone)
    assert "nothing published" in said
    assert commits(bare) == 2
    assert run(clone, "status", "--porcelain").strip() == ""
    pages(public, "11:00", body="new lines")
    assert sitepublish.publish(public, clone).startswith("published")
    assert commits(bare) == 3


def test_no_push_commits_locally_only(site):
    bare, clone, public = site
    pages(public, "09:00")
    assert "not pushed" in sitepublish.publish(public, clone, push=False)
    assert commits(clone) == 2
    assert commits(bare) == 1


def test_stops_before_copying(site, tmp_path):
    bare, clone, public = site
    with pytest.raises(sitepublish.PublishError, match="missing built page"):
        sitepublish.publish(public, clone)
    pages(public, "09:00")
    (public / "nba" / "index.html").write_text("var DATA = /*DATA*/null;")
    with pytest.raises(sitepublish.PublishError, match="empty data marker"):
        sitepublish.publish(public, clone)
    pages(public, "09:00")
    (clone / "notes.txt").write_text("by hand")
    with pytest.raises(sitepublish.PublishError, match="uncommitted"):
        sitepublish.publish(public, clone)
    assert not (clone / "index.html").exists()
    with pytest.raises(sitepublish.PublishError, match="not a git clone"):
        sitepublish.publish(public, tmp_path / "nowhere")
    assert sitepublish.main(["--public", str(public), "--site-repo", str(clone)]) == 1
    assert commits(bare) == 1


def test_lock_held_stops_and_a_stale_lock_is_removed(site):
    bare, clone, public = site
    pages(public, "09:00")
    lock = sitepublish.lock_path(clone)
    lock.mkdir()
    with pytest.raises(sitepublish.PublishError, match="another publisher holds"):
        sitepublish.publish(public, clone, lock_tries=2, lock_wait=0.01)
    assert lock.exists() and not (clone / "index.html").exists()
    old = time.time() - sitepublish.LOCK_STALE - 60
    os.utime(lock, (old, old))
    assert sitepublish.publish(public, clone, lock_tries=1).startswith("published")
    assert not lock.exists()
    assert commits(bare) == 2


def test_failed_commit_leaves_the_clone_clean(site):
    bare, clone, public = site
    pages(public, "09:00")
    sitepublish.publish(public, clone)
    hook = clone / ".git" / "hooks" / "pre-commit"
    hook.write_text("#!/bin/sh\nexit 1\n")
    hook.chmod(0o755)
    pages(public, "10:00", body="new lines")
    with pytest.raises(sitepublish.PublishError, match="commit"):
        sitepublish.publish(public, clone)
    assert run(clone, "status", "--porcelain").strip() == ""
    assert "ranges" in (clone / "nba" / "index.html").read_text()
    assert not sitepublish.lock_path(clone).exists()
    hook.unlink()
    assert sitepublish.publish(public, clone).startswith("published")
    assert commits(bare) == 3


def test_first_publish_that_fails_removes_its_copies(site):
    bare, clone, public = site
    pages(public, "09:00")
    hook = clone / ".git" / "hooks" / "pre-commit"
    hook.write_text("#!/bin/sh\nexit 1\n")
    hook.chmod(0o755)
    with pytest.raises(sitepublish.PublishError):
        sitepublish.publish(public, clone)
    assert run(clone, "status", "--porcelain").strip() == ""
    assert not (clone / "index.html").exists()


def test_unpushed_commit_goes_out_on_the_next_run(site):
    bare, clone, public = site
    pages(public, "09:00")
    sitepublish.publish(public, clone, push=False)
    assert commits(bare) == 1
    pages(public, "10:00")
    assert "pushed an earlier commit" in sitepublish.publish(public, clone)
    assert commits(bare) == 2
