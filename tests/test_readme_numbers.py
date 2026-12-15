import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from check_readme_numbers import check  # noqa: E402


def test_readme_headlines_match_results():
    missing = check()
    assert not missing, f"README numbers out of date: {missing}"
