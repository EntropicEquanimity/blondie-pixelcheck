import pytest

from blondie_pixelcheck.check import run_check
from blondie_pixelcheck.finding import ORDER


@pytest.fixture
def check(tmp_path):
    """Run the checks and return {check id: finding} for one image."""

    def run(target, **options):
        result = run_check(target, **options)
        found = {}
        for finding in result.findings:
            if finding.id not in found or ORDER[finding.level] < ORDER[found[finding.id].level]:
                found[finding.id] = finding
        return found

    return run
