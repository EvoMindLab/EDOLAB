"""Concrete EDOLAB OO instances."""

import instances.algorithms  # noqa: F401
import instances.problems  # noqa: F401

# The competition folder Competition/CEC2027/ of the repository registers its problems F1-F12 and P1-P12 and
# its algorithms when it is importable, i.e. when running from the root of the EDOLAB repository.
try:
    import Competition.CEC2027.registration  # noqa: F401
except ModuleNotFoundError as _error:
    if _error.name not in ("Competition", "Competition.CEC2027"):
        raise
