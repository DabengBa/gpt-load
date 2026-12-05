"""Shared release constants and pull request body."""

import re

REPO = "DabengBa/gpt-load"
URL = "https://github.com/DabengBa/gpt-load.git"
PREFIX = "automation/lm-detector-"
FILES = (
    "go.mod",
    "go.sum",
    "THIRD_PARTY_NOTICES.md",
    "internal/control/modeltrace_detector.go",
    "internal/control/lmdata/unified_bank.json",
    "internal/control/lmdata/shared_detector.bin",
)
SHA = re.compile(r"^[0-9a-f]{40}$")
EXPECTED_CHECKS = {
    "deployment-tests"
}  # .github/workflows/deployment-tests.yml, PRs to dev


def pr_body(upstream):
    # Keep the original body so a PR created before an interrupted run is resumable.
    return (
        f"Updates the SDK and fingerprint data to https://github.com/Ikaleio/lm-detector/commit/{upstream}. "
        "Validated by the release entry point."
    )
