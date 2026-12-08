# Copyright Netherlands eScience Center and Open Data Infrastructure for Social Science and Economic Innovations
# (ODISSEI). Licensed under the Apache License 2.0, see LICENSE file.
# Partially generated and refined with Claude Code (Opus 5.5).
"""Competing-risks hazards that are piecewise constant over days, with an optional calendar term.

Delphi's head gives one constant rate per event type until the next token. With
`config.hazard_bins` it gives one per type and per bin of days elapsed since the last
token instead, and with `config.calendar_hazard` each is multiplied by a learned
day-of-year profile of its type. On elapsed day `i >= 1` after a token on calendar day
`t0`, type `k` then has the hazard

    log h_{k,i} = a_{b(i),k} + s_k(slot(t0 + i)),

where `a` is the head's output for the bin `b(i)` that holds day `i`, and `s_k` the
profile, `0` without the calendar term. Hazards are constant within a day, because dates
are all the data resolve.

Times here are integer days throughout: elapsed days count from the last token, calendar
days from 1970-01-01, as `SequenceStore.time_offsets` does. A calendar day is a person's
birthdate plus an age.
"""

import math
from collections.abc import Sequence

import torch
import torch.nn as nn

__all__ = [
    "CALENDAR_SCALE",
    "CalendarHazard",
    "bin_bounds",
    "calendar_exposure",
    "civil_date",
    "cumulative_hazard",
    "day_log_hazard",
    "log1mexp_exp",
    "sample_piecewise",
]

DAYS_IN_LEAP_YEAR = 366
FEB_29 = 59
"""Slot of February 29th. Every year has the same slots, so a common year skips this one."""

CALENDAR_SCALE = 100.0
"""Factor between `CalendarHazard`'s parameters and the log profile they give.

Adam-type optimizers move every parameter by about the learning rate per step, whatever the
size of its gradient. A table entry would then need ten thousand steps at a learning rate of
6e-4 to reach the peak of a date that is certain, `log(366)` and more, while the head's log
hazards, sums over `n_embd` weights, move about a hundred times faster. Scaling the table up
is a learning rate multiplier for it alone, which the optimizer setup need not know about.
"""

_OPEN_END = 2**40
"""Last day of the open-ended last bin: later than any wait, small enough to add a date to."""
_TINY = torch.finfo(torch.float32).tiny


def civil_date(days: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Calendar year and day-of-year slot of days since 1970-01-01.

    Slots count the days of a leap year, so that a date has the same slot in every year:
    January 1st is 0, February 29th is 59, March 1st is 60 and December 31st is 365. A common
    year has no day in slot 59.

    A vectorized `civil_from_days` (H. Hinnant, "chrono-compatible low-level date
    algorithms"), which counts years from March 1st so that the leap day falls last.

    Args:
        days: Integer days since 1970-01-01, any shape.

    Returns:
        `(year, slot)`, both int64 of the shape of `days`.
    """
    z = days.to(torch.int64) + 719468  # days since 0000-03-01
    era = torch.div(z, 146097, rounding_mode="floor")
    day_of_era = z - era * 146097
    year_of_era = (day_of_era - day_of_era // 1460 + day_of_era // 36524 - day_of_era // 146096) // 365
    day_of_march_year = day_of_era - (365 * year_of_era + year_of_era // 4 - year_of_era // 100)
    slot = (day_of_march_year + 60) % DAYS_IN_LEAP_YEAR
    # A March-based year runs into January and February of the next calendar year.
    year = year_of_era + era * 400 + (day_of_march_year >= 306)
    return year, slot


def _is_leap(year: torch.Tensor) -> torch.Tensor:
    return (year % 4 == 0) & ((year % 100 != 0) | (year % 400 == 0))


def _leap_years_before(year: torch.Tensor) -> torch.Tensor:
    """Leap years before `year`, counted from an arbitrary origin: only differences are used."""
    y = year - 1
    floor = lambda d: torch.div(y, d, rounding_mode="floor")  # noqa: E731
    return floor(4) - floor(100) + floor(400)


class CalendarHazard(nn.Module):
    """A learned day-of-year profile `s_k` per event type, the calendar term of the hazard.

    One free parameter per type and slot, so a profile can be as sharp as a single date:
    a yearly record on January 1st puts all of its type's hazard on slot 0. Shared by all
    persons, which is what makes the cumulative hazard cheap (see `calendar_exposure`).

    The profile is normalized to `mean(exp(s_k)) = 1` over the 366 slots. Otherwise a
    constant could move freely between it and the head's output `a`, and with the
    normalization `exp(a)` stays the average hazard per day.

    The profile is `scale * weight`, normalized; see `CALENDAR_SCALE` for why.
    """

    def __init__(self, n_types: int, scale: float = CALENDAR_SCALE) -> None:
        super().__init__()
        self.scale = scale
        self.weight = nn.Parameter(torch.empty(n_types, DAYS_IN_LEAP_YEAR))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Flat, so that a fresh model's hazards are those of the head alone.
        nn.init.zeros_(self.weight)

    def forward(self) -> torch.Tensor:
        """The normalized log profiles `s`, shape `(n_types, 366)`."""
        scaled = self.scale * self.weight
        return scaled - torch.logsumexp(scaled, dim=-1, keepdim=True) + math.log(DAYS_IN_LEAP_YEAR)


def bin_bounds(hazard_bins: Sequence[int], device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """First and last elapsed day of each bin, as `config.hazard_bins` defines them.

    `hazard_bins` holds the first day of every bin but the first, which starts on day 1:
    `[8, 31]` gives the bins of days 1-7, 8-30 and 31 onwards.

    Returns:
        `(first, last)`, int64 of shape `(len(hazard_bins) + 1,)`. The open-ended last bin
        ends on a day later than any wait.
    """
    edges = [1, *(int(edge) for edge in hazard_bins)]
    first = torch.tensor(edges, dtype=torch.int64, device=device)
    last = torch.tensor([*(edge - 1 for edge in edges[1:]), _OPEN_END], dtype=torch.int64, device=device)
    return first, last


def calendar_exposure(log_calendar: torch.Tensor, first_day: torch.Tensor, last_day: torch.Tensor) -> torch.Tensor:
    """Sum of `exp(s_k)` over the calendar days `first_day..last_day`, both included.

    The integral of the calendar term over a stretch of days, which multiplies `exp(a)`
    in the cumulative hazard. Computed in closed form rather than day by day: each whole
    year adds the sum over its slots, a common year skipping February 29th, and the part
    years at either end come from prefix sums over the slots. Year counts are integers, so
    nothing large is subtracted from anything large except within a single year.

    Args:
        log_calendar: The profiles `s`, shape `(K, 366)`, as `CalendarHazard` returns them.
        first_day: Calendar days, int64 of any shape.
        last_day: Calendar days, int64 of the same shape.

    Returns:
        Shape `first_day.shape + (K,)`, float32. Zero where `last_day < first_day`.
    """
    profile = log_calendar.float().exp()
    # `prefix[:, j]` is the sum over the slots before `j` in a leap year.
    prefix = torch.nn.functional.pad(profile.cumsum(-1), (1, 0)).T  # (367, K)
    feb_29 = profile[:, FEB_29]
    leap_year, common_year = prefix[-1], prefix[-1] - feb_29

    def before(day: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The year of `day` and the sum over that year's days before it."""
        year, slot = civil_date(day)
        skipped = (~_is_leap(year) & (slot > FEB_29)).unsqueeze(-1)
        return year, prefix[slot] - torch.where(skipped, feb_29, 0.0)

    start_year, start_part = before(first_day)
    stop_year, stop_part = before(last_day + 1)
    n_leap = _leap_years_before(stop_year) - _leap_years_before(start_year)
    n_common = stop_year - start_year - n_leap
    whole = n_leap.unsqueeze(-1) * leap_year + n_common.unsqueeze(-1) * common_year
    total = (whole + stop_part - start_part).clamp(min=0.0)
    return torch.where((last_day >= first_day).unsqueeze(-1), total, 0.0)


def _bin_totals(
    log_hazard: torch.Tensor,
    start_day: torch.Tensor,
    first: torch.Tensor,
    last: torch.Tensor,
    log_calendar: torch.Tensor | None,
) -> torch.Tensor:
    """Hazard summed over all types and over elapsed days `first..last` of each bin.

    Args:
        log_hazard: `a`, shape `(N, nb, K)`.
        start_day: Calendar day of the last token, shape `(N,)`.
        first, last: Elapsed days, broadcastable to `(N, nb)`.
        log_calendar: The profiles, shape `(K, 366)`, or `None` for none.

    Returns:
        Shape `(N, nb)`.
    """
    first, last = torch.broadcast_tensors(first, last)
    if log_calendar is None:
        exposure = (last - first + 1).clamp(min=0).to(log_hazard.dtype).unsqueeze(-1)
    else:
        start_day = start_day.unsqueeze(-1)
        exposure = calendar_exposure(log_calendar, start_day + first, start_day + last)
    # Summed as `exp(a + log(exposure))` rather than `exp(a) * exposure`: a large `a` on an
    # empty stretch would give `inf * 0`, and a NaN gradient even where it is masked out.
    log_terms = log_hazard + exposure.clamp(min=_TINY).log()
    return torch.where(exposure > 0, log_terms, -torch.inf).exp().sum(-1)


def cumulative_hazard(
    log_hazard: torch.Tensor,
    start_day: torch.Tensor,
    n_days: torch.Tensor,
    bins: tuple[torch.Tensor, torch.Tensor],
    log_calendar: torch.Tensor | None = None,
) -> torch.Tensor:
    """`H(n)`, the hazard of all types summed over elapsed days `1..n`.

    Args:
        log_hazard: `a`, shape `(N, nb, K)`.
        start_day: Calendar day of the last token, int64 of shape `(N,)`. Ignored without
            a calendar term.
        n_days: `n`, int64 of shape `(N,)`. `0` gives `0`.
        bins: `bin_bounds(config.hazard_bins)`.
        log_calendar: The profiles, shape `(K, 366)`, or `None` for none.

    Returns:
        Shape `(N,)`.
    """
    first, last = bins
    return _bin_totals(log_hazard, start_day, first, torch.minimum(last, n_days.unsqueeze(-1)), log_calendar).sum(-1)


def _bin_of(day: torch.Tensor, first: torch.Tensor) -> torch.Tensor:
    # Not `searchsorted`: a comparison against a handful of bins runs anywhere, the meta
    # device included, which is where FLOPs are counted.
    return ((day.unsqueeze(-1) >= first).sum(-1) - 1).clamp(min=0)


def day_log_hazard(
    log_hazard: torch.Tensor,
    start_day: torch.Tensor,
    day: torch.Tensor,
    bins: tuple[torch.Tensor, torch.Tensor],
    log_calendar: torch.Tensor | None = None,
) -> torch.Tensor:
    """`log h_{k,day}`, the log hazard of each type on elapsed day `day`.

    Args:
        log_hazard: `a`, shape `(N, nb, K)`.
        start_day: Calendar day of the last token, int64 of shape `(N,)`.
        day: Elapsed day, at least 1, int64 of shape `(N,)`.
        bins: `bin_bounds(config.hazard_bins)`.
        log_calendar: The profiles, shape `(K, 366)`, or `None` for none.

    Returns:
        Shape `(N, K)`.
    """
    index = _bin_of(day, bins[0])
    out = log_hazard.gather(1, index[:, None, None].expand(-1, 1, log_hazard.size(-1))).squeeze(1)
    if log_calendar is not None:
        _, slot = civil_date(start_day + day)
        out = out + log_calendar.float().T[slot]
    return out


def log1mexp_exp(log_h: torch.Tensor) -> torch.Tensor:
    """`log(1 - exp(-exp(log_h)))`: the log-probability of any event on a day of total hazard `exp(log_h)`.

    Each branch gets inputs clamped to its own range, because `torch.where` passes a zero
    gradient into the branch it discards, and zero times an infinite derivative is NaN.
    """
    small = log_h.clamp(max=-5.0)
    h = small.exp()
    # log(1 - e^-h) = log(h) - h/2 + h^2/24 + O(h^3), accurate to 1e-7 for h < e^-5.
    series = small - h / 2 + h * h / 24
    # Past e^30, e^-h is 0 in any float format.
    exact = torch.log(-torch.expm1(-log_h.clamp(min=-5.0, max=30.0).exp()))
    return torch.where(log_h < -5.0, series, exact)


def sample_piecewise(
    log_hazard: torch.Tensor,
    start_day: torch.Tensor,
    bins: tuple[torch.Tensor, torch.Tensor],
    log_calendar: torch.Tensor | None,
    max_wait: int,
    generator: torch.Generator | None = None,
    exp_draw: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draws the day of the next event and its type.

    By inversion: the next event falls on the first day `n` whose cumulative hazard `H(n)`
    reaches a draw `E ~ Exponential(1)`, so that `P(n) = exp(-H(n - 1)) - exp(-H(n))`, and is
    of type `k` with probability `h_{k,n} / h_n`. That is the likelihood
    `chunked_piecewise_hazard_nll` fits, exactly.

    The bin holding `n` is found from the totals of whole bins, then `n` within it by a
    binary search over days, of fixed length so that no step waits on the device.

    Args:
        log_hazard: `a`, shape `(B, nb, K)`. `-inf` for types that cannot occur; every row
            needs at least one finite entry.
        start_day: Calendar day of the last token, int64 of shape `(B,)`. Ignored without
            a calendar term.
        bins: `bin_bounds(config.hazard_bins)`.
        log_calendar: The profiles, shape `(K, 366)`, or `None` for none.
        max_wait: Latest elapsed day to search. A row whose hazard does not add up to its
            draw by then gets this day.
        generator: Optional RNG.
        exp_draw: Optional. The draws `E`, shape `(B,)`, in place of fresh ones.

    Returns:
        `(day, token)`, the elapsed day of the event, at least 1, and its type, both int64
        of shape `(B,)`.
    """
    if max_wait < 1:
        raise ValueError(f"max_wait must be at least one day, got {max_wait}")
    B, nb, K = log_hazard.shape
    if exp_draw is None:
        exp_draw = torch.empty(B, device=log_hazard.device).exponential_(generator=generator)

    first, last = bins
    last = last.clamp(max=max_wait)
    totals = _bin_totals(log_hazard, start_day, first, last, log_calendar)
    cumulative = totals.cumsum(-1)
    # Totals are non-negative, so this counts the bins that end before the draw is reached.
    index = (cumulative < exp_draw.unsqueeze(-1)).sum(-1)
    reached = index < nb
    index = index.clamp(max=nb - 1)
    before = (cumulative - totals).gather(-1, index.unsqueeze(-1)).squeeze(-1)
    bin_hazard = log_hazard.gather(1, index[:, None, None].expand(-1, 1, K))
    bin_first = first[index]

    low, high = bin_first, last[index].clamp(min=bin_first)
    # Enough halvings for the widest bin. One device sync per step, not one per halving.
    widest = int((last - first).max()) + 1
    for _ in range(widest.bit_length()):
        middle = (low + high) // 2
        accumulated = before + _bin_totals(
            bin_hazard, start_day, bin_first.unsqueeze(-1), middle.unsqueeze(-1), log_calendar
        ).squeeze(-1)
        crossed = accumulated >= exp_draw
        high = torch.where(crossed, middle, high)
        low = torch.where(crossed, low, middle + 1)
    day = torch.where(reached, low, torch.full_like(low, max_wait))

    log_h = day_log_hazard(log_hazard, start_day, day, bins, log_calendar)
    token = torch.multinomial(torch.softmax(log_h, dim=-1), num_samples=1, generator=generator).squeeze(-1)
    return day, token
