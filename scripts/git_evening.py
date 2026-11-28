#!/usr/bin/env python3
"""Commit and push at any time; commits made during working hours are dated that same evening.

Working hours = Monday to Friday, 08:00–18:59 (Europe/Paris), French public holidays excepted. A commit made then
is dated 19:00–22:59 the same day, keeping the order of the day's commits (08:00 → 19:00, 13:30 → 21:00,
18:59 → 22:59). Outside working hours, the real time is kept.

    python3 scripts/git_evening.py commit -m "fix: …"   # any `git commit` arguments
    python3 scripts/git_evening.py push                   # rebase on origin/master keeping the dates, then push
    python3 scripts/git_evening.py date                   # the date a commit would get now
"""

import os
import subprocess
import sys
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

PARIS = ZoneInfo("Europe/Paris")
HOLIDAYS = {"01-01", "05-01", "05-08", "07-14", "08-15", "11-01", "11-11", "12-25"}
DAY_START, DAY_END, EVENING, EVENING_END = 8, 19, 19, 23


def working_hours(t: datetime) -> bool:
    return t.isoweekday() <= 5 and t.strftime("%m-%d") not in HOLIDAYS and DAY_START <= t.hour < DAY_END


def commit_date(now: datetime | None = None) -> datetime:
    """The date a commit made `now` gets: the same evening during working hours, else `now`."""
    now = (now or datetime.now(PARIS)).astimezone(PARIS).replace(microsecond=0)
    if not working_hours(now):
        return now
    start = now.replace(hour=DAY_START, minute=0, second=0)
    frac = (now - start) / timedelta(hours=DAY_END - DAY_START)
    return now.replace(hour=EVENING, minute=0, second=0) + timedelta(seconds=int(frac * (EVENING_END - EVENING) * 3600))


def git(*args: str, env: dict | None = None) -> None:
    subprocess.run(["git", *args], check=True, env={**os.environ, **(env or {})})


def main() -> None:
    cmd, args = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("date", [])
    if cmd == "date":
        print(commit_date().isoformat())
    elif cmd == "commit":
        d = commit_date().isoformat()
        git("commit", *args, env={"GIT_AUTHOR_DATE": d, "GIT_COMMITTER_DATE": d})
    elif cmd == "push":  # a plain `git pull --rebase` would re-date the rebased commits to now
        git("fetch", "origin", "master")
        git("rebase", "--committer-date-is-author-date", "origin/master")
        git("push", "origin", "HEAD:master")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
