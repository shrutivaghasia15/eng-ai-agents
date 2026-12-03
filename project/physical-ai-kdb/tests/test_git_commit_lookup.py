from pathlib import Path
import subprocess


def test_git_commit_lookup_from_kdb_directory():
    root = Path(__file__).resolve().parents[1] / "kdb"

    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root.parent,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert len(result.stdout.strip()) == 40
