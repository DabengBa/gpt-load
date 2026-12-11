#!/usr/bin/env python3
"""Run the remote activation script without Docker or production files."""

import unittest

if __package__:
    from .activation_cases_one import ActivationCasesOne
    from .activation_cases_two import ActivationCasesTwo
    from .activation_test_support import ActivationSupport
else:
    from activation_cases_one import ActivationCasesOne
    from activation_cases_two import ActivationCasesTwo
    from activation_test_support import ActivationSupport


class RemoteActivationTests(ActivationCasesOne, ActivationCasesTwo, ActivationSupport):
    pass


if __name__ == "__main__":
    unittest.main()
