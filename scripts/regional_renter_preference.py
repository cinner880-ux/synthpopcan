"""Optional two-person tenure penalty for the offline 2021 integer fits."""

from numbers import Integral

import numpy as np

from synthpopcan._regional_constraints import _bedroom_bounds as _bedroom_bounds
from synthpopcan._regional_constraints import (
    _implied_renter_range as _implied_renter_range,
)
from synthpopcan._regional_constraints import (
    _minimum_bedroom_distance as _minimum_bedroom_distance,
)
from synthpopcan._regional_constraints import _possible_rates as _possible_rates
from synthpopcan._regional_constraints import _rate_bounds as _rate_bounds
from synthpopcan._regional_constraints import (
    household_size_bounds as household_size_bounds,
)
from synthpopcan._regional_constraints import renter_preference as renter_preference
from synthpopcan._regional_constraints import two_person_bounds as two_person_bounds


def renter_weight(renters: int, schedule: str) -> float:
    """Experimental weights per household of absolute two-person rental error."""
    if not isinstance(renters, Integral) or isinstance(renters, bool) or renters < 0:
        raise ValueError("Supply a published nonnegative integer renter count.")
    schedules = {
        "four": (4.0, 4.0, 4.0),
        "mild": (1.0, 2.0, 4.0),
        "skip": (0.0, 1.0, 4.0),
    }
    if schedule not in schedules:
        raise ValueError("Use the four, mild or skip research schedule.")
    return schedules[schedule][0 if renters == 0 else 1 if renters < 25 else 2]


def renter_count_bounds(
    total: int, homes: int, with_child: int, fractional_share: float
) -> tuple[int, int]:
    """Tighten the integer renter range implied by the child-share guard.

    For each possible number of rentals, test the nearest whole number of
    homes with a child. Any integer solution with that denominator would
    have to do at least as well. Counts inside the returned range can
    still be impossible. A missing baseline rate imposes no restriction.
    """
    if (
        any(
            not isinstance(value, Integral) or isinstance(value, bool)
            for value in (total, homes, with_child)
        )
        or not 0 <= with_child <= homes <= total
        or not 0 <= fractional_share <= 1
    ):
        raise ValueError("Check the two-person household counts and child share.")
    if homes == 0:
        return 0, int(total)
    n = np.arange(1, total + 1)
    possible = n[_possible_rates(n, fractional_share, with_child / homes)]
    return int(possible[0]), int(possible[-1])
