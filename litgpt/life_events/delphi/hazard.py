# Copyright Netherlands eScience Center and Open Data Infrastructure for Social Science and Economic Innovations
# (ODISSEI). Licensed under the Apache License 2.0, see LICENSE file.
# Partially generated and refined with Claude Code (Opus 5.5).
"""Competing-risks hazards that are piecewise constant over days, with an optional calendar term.

Delphi's head gives one constant rate per event type until the next token. The head of
`PiecewiseHazardDelphi` gives one per type and per bin of days elapsed since the last
token instead, with the bins of `config.hazard_bins`, and with a positive
`config.calendar_hazard_scale` each is multiplied by a learned day-of-year profile of its
type. On elapsed day `i >= 1` after a token on calendar day `t0`, type `k` then has the
hazard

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
from typing import NamedTuple

import torch
import torch.nn as nn

__all__ = [
    "CALENDAR_SCALE",
    "CalendarHazard",
    "CalendarSums",
    "bin_bounds",
    "calendar_exposure",
    "calendar_sums",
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
The value of `Config.calendar_hazard_scale` that `delphi-2m-piecewise` uses, whose default
of 0 gives no calendar term.
"""

_OPEN_END = 2**40
"""Last day of the open-ended last bin: later than any wait, small enough to add a date to."""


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
        if not 0 < scale < math.inf:
            raise ValueError(
                f"The calendar profile's scale, calendar_hazard_scale, must be positive and finite, got {scale}"
            )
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


def _profile_sums(profile: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """What sums of a day-of-year profile over stretches of days are made of.

    Args:
        profile: `exp(s)`, shape `(..., 366)`: one profile per type, or per row.

    Returns:
        `(prefix, per_year)`. `prefix[..., j]` is the sum over the slots before `j`, shape
        `(..., 367)`. `per_year` holds the sums over a leap year, over a common year and over
        February 29th, shape `(..., 3)`, in the order `_year_position` counts them.
    """
    prefix = torch.nn.functional.pad(profile.cumsum(-1), (1, 0))
    feb_29 = profile[..., FEB_29]
    return prefix, torch.stack([prefix[..., -1], prefix[..., -1] - feb_29, feb_29], dim=-1)


def _year_position(day: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Where calendar days fall, in terms a profile can be summed in.

    Returns:
        `(slot, position)`. `slot` is the day-of-year slot of each day, int64 of the shape of
        `day`. `position` has shape `day.shape + (3,)`: the leap years and the common years
        before the day's year, counted from an arbitrary origin, and minus one if the year is
        a common one past February 28th, which skips slot 59. With `prefix` and `per_year`
        of a profile from `_profile_sums`, its sum over the days `first..stop - 1` is

            dot(position(stop) - position(first), per_year) + prefix[slot(stop)] - prefix[slot(first)]

        The positions are differenced as integers, so nothing large is subtracted from
        anything large but within one year.
    """
    year, slot = civil_date(day)
    leaps = _leap_years_before(year)
    skipped = ~_is_leap(year) & (slot > FEB_29)
    return slot, torch.stack([leaps, year - leaps, -skipped.to(torch.int64)], dim=-1)


class CalendarSums(NamedTuple):
    """The calendar term, laid out for the sums over days that hazards need. See `calendar_sums`."""

    log_profile: torch.Tensor
    """`s` by slot, shape `(366, K)`."""
    prefix: torch.Tensor
    """`exp(s)` summed over the slots before each slot, shape `(367, K)`."""
    per_year: torch.Tensor
    """`exp(s)` summed over a leap year, a common year and February 29th, shape `(K, 3)`."""


def calendar_sums(log_calendar: torch.Tensor | None) -> CalendarSums | None:
    """Prepares the profiles for `cumulative_hazard`, `day_log_hazard` and `sample_piecewise`.

    Once per batch: the loss calls those once per chunk of positions, and the tables are
    as large as a chunk's hazards. Laid out by slot and contiguous, because they are looked
    up by slot, and the rows of a transposed table are strided.

    Args:
        log_calendar: The profiles `s`, shape `(K, 366)`, as `CalendarHazard` returns them,
            or `None` for no calendar term.

    Returns:
        The tables in float32, or `None` for `None`.
    """
    if log_calendar is None:
        return None
    log_calendar = log_calendar.float()
    prefix, per_year = _profile_sums(log_calendar.exp())
    return CalendarSums(log_calendar.T.contiguous(), prefix.T.contiguous(), per_year)


def calendar_exposure(calendar: CalendarSums, first_day: torch.Tensor, last_day: torch.Tensor) -> torch.Tensor:
    """Sum of `exp(s_k)` over the calendar days `first_day..last_day`, both included.

    The integral of the calendar term over a stretch of days, which multiplies `exp(a)`
    in the cumulative hazard. Computed in closed form rather than day by day: each whole
    year adds the sum over its slots, a common year skipping February 29th, and the part
    years at either end come from prefix sums over the slots. See `_year_position`.

    Args:
        calendar: `calendar_sums` of the profiles.
        first_day: Calendar days, int64 of any shape.
        last_day: Calendar days, int64 of the same shape.

    Returns:
        Shape `first_day.shape + (K,)`, float32. Zero where `last_day < first_day`.
    """
    slot, position = _year_position(torch.stack([first_day, last_day + 1], dim=-1))
    whole = position.diff(dim=-2).squeeze(-2).to(calendar.per_year.dtype) @ calendar.per_year.T
    total = (whole + calendar.prefix[slot].diff(dim=-2).squeeze(-2)).clamp(min=0.0)
    return torch.where((last_day >= first_day).unsqueeze(-1), total, 0.0)


def _bin_edges(first: torch.Tensor, stop: torch.Tensor) -> torch.Tensor:
    """Edges of the bins cut short before elapsed day `stop`.

    Args:
        first: The first day of each bin, as `bin_bounds` gives it.
        stop: Elapsed days, at least 1, int64 of shape `(N,)`.

    Returns:
        Shape `(N, nb + 1)`, non-decreasing: bin `b` holds the days `edges[:, b]` to
        `edges[:, b + 1] - 1`, none if they are equal.
    """
    stop = stop.unsqueeze(-1)
    return torch.cat([torch.minimum(first, stop), stop], dim=-1)


def _bin_totals(
    log_hazard: torch.Tensor,
    start_day: torch.Tensor,
    edges: torch.Tensor,
    calendar: CalendarSums | None,
) -> torch.Tensor:
    """Hazard summed over all types and over the elapsed days of each bin.

    With a calendar term, the sum of type `k` over a bin is `exp(a_k)` times its profile
    summed over the bin's days, `calendar_exposure`. That differs between types, but only
    in the parts of years at either end: whole years add the same sum per type each. So
    the whole years are dot products of `exp(a)` with the sums per year, and only the
    parts of years need the profile of each type, looked up at each edge once. The sum is
    over the types alone, never over days, so it costs the same for a bin of years as for
    one of days.

    Args:
        log_hazard: `a`, shape `(N, nb, K)`.
        start_day: Calendar day of the last token, int64 of shape `(N,)`. Ignored without
            a calendar term.
        edges: From `_bin_edges`, shape `(N, nb + 1)`.
        calendar: `calendar_sums` of the profiles, or `None` for none.

    Returns:
        Shape `(N, nb)`.
    """
    days = edges.diff(dim=-1)
    # Empty bins are masked rather than multiplied by an exposure of zero: a large `a`
    # would give `inf * 0`, and a NaN gradient even where it is masked out. By adding
    # `-inf` rather than by `masked_fill`, whose backward pass costs another pass over
    # the hazards: an addition passes the gradient on as it is.
    empty = torch.where(days == 0, -torch.inf, 0.0).to(log_hazard.dtype)
    rate = (log_hazard + empty.unsqueeze(-1)).exp()
    if calendar is None:
        return rate.sum(-1) * days.to(rate.dtype)
    slot, position = _year_position(start_day.unsqueeze(-1) + edges)
    whole = ((rate @ calendar.per_year) * position.diff(dim=-2).to(rate.dtype)).sum(-1)
    part = calendar.prefix[slot[:, 1:]] - calendar.prefix[slot[:, :-1]]  # (N, nb, K)
    return (whole + (rate * part).sum(-1)).clamp(min=0.0)


def cumulative_hazard(
    log_hazard: torch.Tensor,
    start_day: torch.Tensor,
    n_days: torch.Tensor,
    bins: tuple[torch.Tensor, torch.Tensor],
    calendar: CalendarSums | None = None,
) -> torch.Tensor:
    """`H(n)`, the hazard of all types summed over elapsed days `1..n`.

    Args:
        log_hazard: `a`, shape `(N, nb, K)`.
        start_day: Calendar day of the last token, int64 of shape `(N,)`. Ignored without
            a calendar term.
        n_days: `n`, int64 of shape `(N,)`. `0` gives `0`.
        bins: `bin_bounds(config.hazard_bins)`.
        calendar: `calendar_sums` of the profiles, or `None` for none.

    Returns:
        Shape `(N,)`.
    """
    return _bin_totals(log_hazard, start_day, _bin_edges(bins[0], n_days + 1), calendar).sum(-1)


def _bin_of(day: torch.Tensor, first: torch.Tensor) -> torch.Tensor:
    # Not `searchsorted`: a comparison against a handful of bins runs anywhere, the meta
    # device included, which is where FLOPs are counted.
    return ((day.unsqueeze(-1) >= first).sum(-1) - 1).clamp(min=0)


def day_log_hazard(
    log_hazard: torch.Tensor,
    start_day: torch.Tensor,
    day: torch.Tensor,
    bins: tuple[torch.Tensor, torch.Tensor],
    calendar: CalendarSums | None = None,
) -> torch.Tensor:
    """`log h_{k,day}`, the log hazard of each type on elapsed day `day`.

    Args:
        log_hazard: `a`, shape `(N, nb, K)`.
        start_day: Calendar day of the last token, int64 of shape `(N,)`.
        day: Elapsed day, at least 1, int64 of shape `(N,)`.
        bins: `bin_bounds(config.hazard_bins)`.
        calendar: `calendar_sums` of the profiles, or `None` for none.

    Returns:
        Shape `(N, K)`.
    """
    index = _bin_of(day, bins[0])
    out = log_hazard.gather(1, index[:, None, None].expand(-1, 1, log_hazard.size(-1))).squeeze(1)
    if calendar is not None:
        _, slot = civil_date(start_day + day)
        out = out + calendar.log_profile[slot]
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
    calendar: CalendarSums | None,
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
    binary search over days, of fixed length so that no step waits on the device. Within
    the bin, only the total over types matters: one rate without a calendar term, and with
    one, one total per day of the year, the bin's rates times the profiles. The search then
    sums that over days with no further work per type.

    Args:
        log_hazard: `a`, shape `(B, nb, K)`. `-inf` for types that cannot occur; every row
            needs at least one finite entry.
        start_day: Calendar day of the last token, int64 of shape `(B,)`. Ignored without
            a calendar term.
        bins: `bin_bounds(config.hazard_bins)`.
        calendar: `calendar_sums` of the profiles, or `None` for none.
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

    edges = _bin_edges(bins[0], torch.full((B,), max_wait + 1, dtype=torch.int64, device=log_hazard.device))
    totals = _bin_totals(log_hazard, start_day, edges, calendar)
    cumulative = totals.cumsum(-1)
    # Totals are non-negative, so this counts the bins that end before the draw is reached.
    index = (cumulative < exp_draw.unsqueeze(-1)).sum(-1)
    reached = index < nb
    index = index.clamp(max=nb - 1)
    before = (cumulative - totals).gather(-1, index.unsqueeze(-1)).squeeze(-1)
    rate = log_hazard.gather(1, index[:, None, None].expand(-1, 1, K)).squeeze(1).exp()
    bin_first = edges.gather(-1, index.unsqueeze(-1)).squeeze(-1)
    bin_last = (edges.gather(-1, index.unsqueeze(-1) + 1).squeeze(-1) - 1).clamp(min=bin_first)

    # `in_bin(stop)` is the hazard summed over the days `bin_first..stop - 1`.
    if calendar is None:
        daily = rate.sum(-1)

        def in_bin(stop: torch.Tensor) -> torch.Tensor:
            return (stop - bin_first).to(daily.dtype) * daily

    else:
        # Each row's total hazard on each day of the year, in place of a profile per type.
        prefix, per_year = _profile_sums(rate @ calendar.log_profile.exp().T)
        first_slot, first_position = _year_position(start_day + bin_first)
        first_prefix = prefix.gather(-1, first_slot.unsqueeze(-1)).squeeze(-1)

        def in_bin(stop: torch.Tensor) -> torch.Tensor:
            slot, position = _year_position(start_day + stop)
            whole = ((position - first_position).to(per_year.dtype) * per_year).sum(-1)
            return whole + prefix.gather(-1, slot.unsqueeze(-1)).squeeze(-1) - first_prefix

    # Enough halvings for the widest bin, which `max_wait` bounds: no step waits on the device.
    low, high = bin_first, bin_last
    for _ in range(max_wait.bit_length()):
        middle = (low + high) // 2
        crossed = before + in_bin(middle + 1) >= exp_draw
        high = torch.where(crossed, middle, high)
        low = torch.where(crossed, low, middle + 1)
    day = torch.where(reached, low, torch.full_like(low, max_wait))

    log_h = day_log_hazard(log_hazard, start_day, day, bins, calendar)
    token = torch.multinomial(torch.softmax(log_h, dim=-1), num_samples=1, generator=generator).squeeze(-1)
    return day, token
