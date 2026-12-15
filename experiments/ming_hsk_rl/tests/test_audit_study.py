import json

import pytest

from audit_study import require_finished, verify_step_coverage


def test_missing_and_failed_jobs_cannot_pass_terminal_gate(tmp_path):
    jobs = tmp_path / "job"
    jobs.mkdir()
    with pytest.raises(ValueError, match="E3"):
        require_finished(tmp_path, ("E3",))
    (jobs / "E3.exit").write_text("1\n", encoding="ascii")
    with pytest.raises(ValueError, match="E3"):
        require_finished(tmp_path, ("E3",))
    (jobs / "E3.exit").write_text("0\n", encoding="ascii")
    require_finished(tmp_path, ("E3",))


def test_partial_updates_and_uncommitted_group_journal_cannot_pass(tmp_path):
    directory = tmp_path / "steps"
    directory.mkdir()
    for index in range(2):
        row = {"updates": index + 1, "groups_consumed": 4 * (index + 1), "grad_norm": 0.2,
               "groups": [{"group_index": 4 * index + i} for i in range(4)]}
        (directory / f"{index:06d}.json").write_text(json.dumps(row), encoding="utf8")
    with pytest.raises(ValueError, match="250"):
        verify_step_coverage(directory, 250, 8)
    with pytest.raises(ValueError, match="uncommitted"):
        verify_step_coverage(directory, 2, 4)
    assert len(verify_step_coverage(directory, 2, 8)) == 8
