# Copyright Netherlands eScience Center and Open Data Infrastructure for Social Science and Economic Innovations
# (ODISSEI). Licensed under the Apache License 2.0, see LICENSE file.
# Partially generated and refined with Claude Code (Opus 5.5).
"""Events whose timing is known in advance, because they recur on a fixed calendar date.

A registry that records income every January 1st produces an `INCOME` event whose timing
carries no information: given the person's birthdate and that they are still observed, the
date is certain. Modelling such an event as a random outcome wastes model capacity at best.
At worst it cannot be fitted at all: Delphi's exponential waiting times cannot express "in
exactly one year". A `ScheduledEvent` declares the rule instead. Models read the event as
an input and never predict it, and a generator inserts it by the rule.
"""

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

__all__ = ["ScheduledEvent"]

_EPOCH = date(1970, 1, 1)


@dataclass(frozen=True)
class ScheduledEvent:
    """An event that occurs every year on the same calendar date, from a given age on.

    Declaring an event scheduled is only right when the rule really determines every
    occurrence, given what the model sees. For example, income recorded every January 1st from age 18
    for as long as the person is alive qualifies, since the generator stops at death. Income
    that starts with a person's first job does not.

    Args:
        event: The event label, as it appears in the `EVENT` column.
        month: Month of the yearly date, 1-12.
        day: Day of the month. February 29th is rejected, as it does not occur every year.
        min_age: The first occurrence is the first such date on or after the person's
            `min_age`-th birthday. Someone born on February 29th has their birthday on
            March 1st in a common year.
    """

    event: str
    month: int = 1
    day: int = 1
    min_age: int = 0

    def __post_init__(self) -> None:
        try:
            date(2001, self.month, self.day)  # a common year, which rules out February 29th
        except ValueError:
            raise ValueError(
                f"ScheduledEvent {self.event!r}: month={self.month}, day={self.day} is not a date that occurs every year"
            ) from None
        if self.min_age < 0:
            raise ValueError(f"ScheduledEvent {self.event!r}: min_age must be non-negative, got {self.min_age}")

    def ages(self, birth: int, until: int) -> np.ndarray:
        """Every age at which the event occurs, in whole days since birth, up to `until`.

        Args:
            birth: The person's birthdate, in days since 1970-01-01, as
                `SequenceStore.time_offsets` holds it for a cache measured from birth.
            until: The last age to include, in days.

        Returns:
            Ascending ages in days, as int64.
        """
        born = _EPOCH + timedelta(days=int(birth))
        try:
            start = born.replace(year=born.year + self.min_age)
        except ValueError:  # born on February 29th, and the birthday falls in a common year
            start = date(born.year + self.min_age, 3, 1)
        first_year = start.year if date(start.year, self.month, self.day) >= start else start.year + 1
        last_year = (born + timedelta(days=max(int(until), 0))).year
        years = (np.arange(first_year, last_year + 1) - 1970).astype("datetime64[Y]")
        months = years.astype("datetime64[M]") + np.timedelta64(self.month - 1, "M")
        dates = months.astype("datetime64[D]") + np.timedelta64(self.day - 1, "D")
        ages = (dates - np.datetime64(born, "D")).astype(np.int64)
        return ages[ages <= until]
