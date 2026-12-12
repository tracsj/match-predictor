"""The refresh's failure handling, with no network.

Written 2026-12-12 after one 60s read timeout on extra/CHN failed a whole
forward run. Before that, `refresh_current` deleted every current-season and
extra-country file and then fetched, so a single failed fetch removed a
country's whole history from the corpus. These pin the replacement:

  - a network error or 5xx is retried before it counts as a failure
  - a failed re-fetch leaves the previous copy's bytes on disk
  - that is tolerated (`stale`) for an extra country with a copy, and fatal
    (`errors`) for a main division or for an extra with no copy at all

Expected bytes are written out literally rather than read back from the file
under test, so a test cannot agree with a wrong result by construction.
"""

from __future__ import annotations

import pandas as pd
import pytest
import requests

from src.data import footballdata as fd

TODAY = pd.Timestamp("2026-12-12")  # season code 2627
OLD = b"Div,Date\nOLD,01/01/2026\n"
NEW = b"Div,Date\nNEW,12/12/2026\n"


class Resp:
    def __init__(self, status: int, content: bytes = b""):
        self.status_code = status
        self.content = content


class FakeSession:
    """Answers per URL suffix from a script of outcomes; the last one repeats.

    An outcome is a Resp or an exception instance to raise. Any URL with no
    script is a 404, which is what the real server says for most targets.
    """

    def __init__(self, script: dict[str, list]):
        self.script = {k: list(v) for k, v in script.items()}
        self.calls: list[str] = []

    def get(self, url, timeout=None):
        self.calls.append(url)
        for suffix, outcomes in self.script.items():
            if url.endswith(suffix):
                out = outcomes.pop(0) if len(outcomes) > 1 else outcomes[0]
                if isinstance(out, Exception):
                    raise out
                return out
        return Resp(404)


@pytest.fixture
def raw(tmp_path, monkeypatch):
    """A private RAW_DIR holding one current-season main file and one extra."""
    monkeypatch.setattr(fd, "RAW_DIR", tmp_path)
    monkeypatch.setattr(fd, "MAIN_DIVISIONS", ["E0"])
    monkeypatch.setattr(fd, "EXTRA_COUNTRIES", ["CHN"])
    monkeypatch.setattr(fd, "season_codes", lambda *a, **k: ["2526", "2627"])
    (tmp_path / "main").mkdir()
    (tmp_path / "extra").mkdir()
    (tmp_path / "main" / "2526_E0.csv").write_bytes(OLD)   # past season, never re-fetched
    (tmp_path / "main" / "2627_E0.csv").write_bytes(OLD)
    (tmp_path / "extra" / "CHN.csv").write_bytes(OLD)
    return tmp_path


def refresh(sess, waits=(5.0, 20.0)):
    slept: list[float] = []
    rep = fd.refresh_current(session=sess, pause=0, today=TODAY,
                             waits=waits, sleep=slept.append)
    return rep, slept


TIMEOUT = requests.exceptions.ReadTimeout("Read timed out. (read timeout=60)")


def test_a_timeout_then_success_updates_the_file_with_no_error(raw):
    sess = FakeSession({"/new/CHN.csv": [TIMEOUT, Resp(200, NEW)],
                        "/2627/E0.csv": [Resp(200, NEW)]})
    rep, slept = refresh(sess)
    assert rep.errors == [] and rep.stale == []
    assert (raw / "extra" / "CHN.csv").read_bytes() == NEW
    assert 5.0 in slept  # it waited before the second attempt
    assert sum(u.endswith("/new/CHN.csv") for u in sess.calls) == 2


def test_a_5xx_is_retried(raw):
    sess = FakeSession({"/new/CHN.csv": [Resp(503), Resp(200, NEW)],
                        "/2627/E0.csv": [Resp(200, NEW)]})
    rep, _ = refresh(sess)
    assert rep.errors == [] and rep.stale == []
    assert (raw / "extra" / "CHN.csv").read_bytes() == NEW


def test_an_extra_that_never_answers_keeps_its_old_copy_and_is_tolerated(raw):
    sess = FakeSession({"/new/CHN.csv": [TIMEOUT],
                        "/2627/E0.csv": [Resp(200, NEW)]})
    rep, _ = refresh(sess)
    assert rep.errors == []
    assert len(rep.stale) == 1 and rep.stale[0].startswith("extra/CHN:")
    assert (raw / "extra" / "CHN.csv").read_bytes() == OLD
    assert sum(u.endswith("/new/CHN.csv") for u in sess.calls) == 3  # 1 + 2 retries
    assert (raw / "main" / "2627_E0.csv").read_bytes() == NEW


def test_an_extra_with_no_previous_copy_is_still_fatal(raw):
    (raw / "extra" / "CHN.csv").unlink()
    sess = FakeSession({"/new/CHN.csv": [TIMEOUT],
                        "/2627/E0.csv": [Resp(200, NEW)]})
    rep, _ = refresh(sess)
    assert rep.stale == []
    assert len(rep.errors) == 1 and rep.errors[0].startswith("extra/CHN:")


def test_a_main_division_failure_is_fatal_and_keeps_the_old_copy(raw):
    sess = FakeSession({"/new/CHN.csv": [Resp(200, NEW)],
                        "/2627/E0.csv": [TIMEOUT]})
    rep, _ = refresh(sess)
    assert rep.stale == []
    assert len(rep.errors) == 1 and rep.errors[0].startswith("main/2627/E0:")
    assert (raw / "main" / "2627_E0.csv").read_bytes() == OLD


def test_a_404_for_a_file_already_held_does_not_delete_it_or_memoise_it(raw):
    sess = FakeSession({"/new/CHN.csv": [Resp(404)],
                        "/2627/E0.csv": [Resp(200, NEW)]})
    rep, _ = refresh(sess)
    assert (raw / "extra" / "CHN.csv").read_bytes() == OLD
    assert len(rep.stale) == 1
    assert "extra/CHN" not in fd._load_missing()


def test_a_404_for_a_division_not_yet_published_is_memoised_as_before(raw):
    (raw / "main" / "2627_E0.csv").unlink()
    sess = FakeSession({"/new/CHN.csv": [Resp(200, NEW)],
                        "/2627/E0.csv": [Resp(404)]})
    rep, _ = refresh(sess)
    assert rep.errors == [] and rep.stale == []
    assert "main/2627/E0" in fd._load_missing()
    assert not (raw / "main" / "2627_E0.csv").exists()


def test_past_season_files_are_not_re_fetched(raw):
    sess = FakeSession({"/new/CHN.csv": [Resp(200, NEW)],
                        "/2627/E0.csv": [Resp(200, NEW)]})
    refresh(sess)
    assert not any("/2526/" in u for u in sess.calls)
    assert (raw / "main" / "2526_E0.csv").read_bytes() == OLD
