# Partially generated and refined with Claude Code (Opus 5).
"""The competing-risks likelihoods `Delphi` and `PiecewiseHazardDelphi` are trained under."""

from collections.abc import Sequence

import torch

from litgpt.life_events.delphi.hazard import (
    bin_bounds,
    calendar_sums,
    cumulative_hazard,
    day_log_hazard,
    log1mexp_exp,
)
from litgpt.life_events.delphi.mask import last_visible_index

__all__ = ["chunked_constant_hazard_nll", "chunked_piecewise_hazard_nll"]


def chunked_constant_hazard_nll(
    logits: torch.Tensor | list[torch.Tensor],
    age: torch.Tensor,
    targets: torch.Tensor,
    targets_age: torch.Tensor,
    pad_mask: torch.Tensor,
    t_min: float = 0.0,
    chunk_size: int = 128,
    attn_mask: torch.Tensor | None = None,
    target_vocab_size: int | None = None,
) -> dict[str, torch.Tensor]:
    """Negative log-likelihood of competing risks with hazards that are constant between tokens.

    Delphi's time-to-event model. Logits are read as log hazards, or rates: event type `k`
    has the hazard `exp(logits[k])` per unit of age, and it stays constant from one token
    until the next. The time to the *next* event of any type is then exponential with the
    total rate `sum_k exp(logits[k])`, and the likelihood of observing event `j` after a
    wait of `dt` factorizes exactly:

        log(rate_j) - total_rate * dt
            = [log(rate_j) - log(total_rate)]  -> `loss_ce`, which event
            + [log(total_rate) - total_rate * dt]  -> `loss_dt`, when

    The first bracket is the usual cross entropy, because softmax and the normalized
    rates are the same thing. The second pins down the absolute scale of the logits,
    which cross entropy alone leaves free. Add the two with equal weight to recover the
    joint likelihood; any other weighting is no longer a likelihood.

    Time is continuous here, and a constant hazard cannot express a wait of a fixed length
    or an event on a fixed date. `chunked_piecewise_hazard_nll` lets the hazards vary with
    the days since the last token, and with the date. With a single bin and no calendar
    term, it is this model grouped to days.

    Both terms share the `logsumexp` over the vocabulary and are averaged over the same
    positions, so they are computed in one pass here rather than by calling
    `chunked_cross_entropy` separately.

    The total rate runs over the first `target_vocab_size` logits only. Entries that can never
    occur -- static person-level tokens, padding up to `padded_vocab_size` -- would
    otherwise add `exp(logit)` for impossible events: the model would have to learn to
    suppress them, which it only does slowly as they are never targets, and until it has,
    the fitted rate would disagree with the one `generate_trajectories` samples from.

    Args:
        logits: Log rates, shape `(B, T, V)`, or the list of chunks produced by
            `Delphi.forward` with `lm_head_chunk_size > 0`.
        age: Age of each input token, shape `(B, T)`, in the same unit as `targets_age`.
        targets: Index of the next event, shape `(B, T)`. Values at positions excluded
            by `pad_mask` are never read and may be an ignore index.
        targets_age: Age at which the next event occurs, shape `(B, T)`.
        pad_mask: `True` at positions that contribute to the loss, shape `(B, T)`.
            Both terms use it, which is what keeps their sum a likelihood over one and
            the same set of positions.
        t_min: Floor on the expected waiting time, in the unit of `age`. Caps the
            implied rate at `1 / t_min`, so ties and same-day events cannot push it to
            infinity. `0.0` disables it.
        chunk_size: Number of flattened positions per chunk. Chunking lets the backward
            pass free each chunk's gradient buffer as it goes, which caps the memory
            spike from the `(B * T, V)` intermediates on a large vocabulary. `0`
            computes the loss in a single chunk.
        attn_mask: Optional. The tie mask from `build_tie_mask`, shape `(B, 1, T, T)`.
            Pass it whenever the model was run with one. Hiding tied events from the
            attention without it leaves the loss measuring the wait from a position the
            model could not see, which for a run of same-day events is a wait of zero
            floored to one day -- exactly the degenerate signal the tie mask exists to
            remove. See `last_visible_index`.
        target_vocab_size: Number of leading logits that are possible outcomes, as
            `config.target_vocab_size`. `None` uses them all. Every target inside `pad_mask`
            must be one of them.

    Returns:
        `{"loss_ce": ..., "loss_dt": ...}`, each a scalar averaged over `pad_mask`.
    """
    # See `chunked_cross_entropy` for why chunking bounds the backward memory spike.
    if isinstance(logits, list):
        logits = torch.cat(logits, dim=1)
    if target_vocab_size is not None:
        # Sliced rather than filled with -inf: nothing impossible ever enters the sum.
        logits = logits[..., :target_vocab_size]

    logits = logits.reshape(-1, logits.size(-1))
    targets = targets.reshape(-1)
    pad_mask = pad_mask.reshape(-1)
    # The minimum difference in age is 1 because simultaneous events are masked out.
    waiting_time = torch.clamp(targets_age - age, min=1)
    if attn_mask is not None:
        # Measure from the last event the query can actually see. For a query whose own
        # target is tied to it, that is the last token before the tied run, and the
        # gathered wait spans the gap up to that run.
        waiting_time = torch.gather(waiting_time, -1, last_visible_index(attn_mask))
    # Promoted to float32 rather than to the logits' dtype: ages run into the tens of
    # thousands of days, which bf16 cannot resolve to better than a few hundred.
    waiting_time = waiting_time.reshape(-1).to(torch.float32)
    # Excluded positions may carry an ignore index, which `gather` cannot take.
    safe_targets = targets.clamp(min=0).unsqueeze(-1)

    if chunk_size <= 0:
        chunk_size = max(logits.size(0), 1)

    ce_chunks, dt_chunks = [], []
    for logit_chunk, target_chunk, wait_chunk, mask_chunk in zip(
        logits.split(chunk_size),
        safe_targets.split(chunk_size),
        waiting_time.split(chunk_size),
        pad_mask.split(chunk_size),
    ):
        log_total_rate = torch.logsumexp(logit_chunk, dim=-1)
        target_log_rate = logit_chunk.gather(-1, target_chunk).squeeze(-1)

        log_effective_rate = -torch.log(torch.exp(-log_total_rate) + t_min)
        # Kept in log space: `exp(log_rate) * waiting_time` overflows where the rate is
        # high, which is exactly where the loss is largest and matters most.
        rate_times_wait = torch.exp(log_effective_rate + torch.log(wait_chunk + t_min))

        # `where` rather than boolean indexing: it keeps shapes static and avoids the
        # device synchronization that a data-dependent index would force.
        zero = torch.zeros((), device=logits.device, dtype=log_total_rate.dtype)
        ce_chunks.append(torch.where(mask_chunk, log_total_rate - target_log_rate, zero))
        dt_chunks.append(torch.where(mask_chunk, rate_times_wait - log_effective_rate, zero))

    non_masked_elems = pad_mask.sum()
    # See [non_masked_elems div note] in `chunked_cross_entropy`.
    denominator = non_masked_elems.maximum(torch.ones_like(non_masked_elems))
    return {
        "loss_ce": torch.cat(ce_chunks).sum() / denominator,
        "loss_dt": torch.cat(dt_chunks).sum() / denominator,
    }


def chunked_piecewise_hazard_nll(
    log_hazard: torch.Tensor | list[torch.Tensor],
    age: torch.Tensor,
    targets: torch.Tensor,
    targets_age: torch.Tensor,
    pad_mask: torch.Tensor,
    hazard_bins: Sequence[int],
    chunk_size: int = 128,
    attn_mask: torch.Tensor | None = None,
    log_calendar: torch.Tensor | None = None,
    birthdate: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Negative log-likelihood of competing risks with piecewise-constant daily hazards.

    The head gives a log hazard `a_{b,k}` per event type `k` and bin `b` of days since the
    last token, optionally plus a calendar term `s_k`. See `litgpt.life_events.delphi.hazard`.
    On elapsed day `i`, type `k` has the hazard `h_{k,i}`, and all types together `h_i`.

    Dates resolve days and nothing finer, so the likelihood is that of the day an event
    falls on, grouped by day. Event `j` on day `tau` contributes

        H(tau - 1) - log(1 - exp(-h_tau))  -> `loss_dt`, when
        + log(h_tau) - log(h_{j,tau})       -> `loss_ce`, which

    where `H(n)` sums `h_i` over days `1..n`. With hazards constant within a day, the
    continuous-time density `h_{j,tau} exp(-H(tau))` would be the alternative. It is not
    the probability of the day, and it caps the probability of an event on any one day at
    `1 - 1/e`, which rules out the very regularity a calendar term is for: an event that
    always falls on January 1st. With a single bin and no calendar term this is Delphi's
    model, `chunked_constant_hazard_nll`, grouped to days.

    Args:
        log_hazard: The head's output, shape `(B, T, n_bins * K)` with bin-major entries
            (`b * K + k`), or the list of chunks `PiecewiseHazardDelphi.forward`
            returns with `lm_head_chunk_size > 0`. `K` is the number of types that can occur,
            `config.target_vocab_size`.
        age: Age of each input token in days, shape `(B, T)`.
        targets: Index of the next event, shape `(B, T)`. Values outside `pad_mask` are
            never read and may be an ignore index.
        targets_age: Age at which the next event occurs, shape `(B, T)`.
        pad_mask: `True` at positions whose target is a predicted event, shape `(B, T)`.
        hazard_bins: `config.hazard_bins`, the first day of every bin but the first.
        chunk_size: Number of flattened positions per chunk, to bound memory. `0`
            computes the loss in a single chunk.
        attn_mask: Optional. The tie mask from `build_tie_mask`, shape `(B, 1, T, T)`.
            The wait, and the day it starts from, are then taken from the last token the
            query can see, as in `chunked_constant_hazard_nll`.
        log_calendar: Optional. The calendar profiles `s`, shape `(K, 366)`, as
            `CalendarHazard` returns them. `None` means no calendar term.
        birthdate: Each sequence's birthdate in days since 1970-01-01, shape `(B,)`.
            Required with `log_calendar`, to put ages on the calendar.

    Returns:
        `{"loss_ce": ..., "loss_dt": ...}`, each a scalar averaged over `pad_mask`.
    """
    if isinstance(log_hazard, list):
        log_hazard = torch.cat(log_hazard, dim=1)
    n_bins = len(hazard_bins) + 1
    if log_hazard.size(-1) % n_bins:
        raise ValueError(f"The last dimension of log_hazard, {log_hazard.size(-1)}, is not a multiple of {n_bins} bins")
    if log_calendar is not None and birthdate is None:
        raise ValueError("A calendar term needs each sequence's birthdate to place its ages on the calendar")
    log_hazard = log_hazard.reshape(-1, n_bins, log_hazard.size(-1) // n_bins)

    targets = targets.reshape(-1)
    pad_mask = pad_mask.reshape(-1)
    # Whole days, at least one because simultaneous events are masked out.
    wait = targets_age - age
    if wait.is_floating_point():
        wait = wait.round()
    wait = wait.to(torch.int64).clamp(min=1)
    start = age.round() if age.is_floating_point() else age
    start = start.to(torch.int64)
    if attn_mask is not None:
        visible = last_visible_index(attn_mask)
        wait, start = torch.gather(wait, -1, visible), torch.gather(start, -1, visible)
    if log_calendar is not None:
        start = start + birthdate.to(torch.int64).unsqueeze(-1)
    wait, start = wait.reshape(-1), start.reshape(-1)
    safe_targets = targets.clamp(min=0).unsqueeze(-1)
    bins = bin_bounds(hazard_bins, device=log_hazard.device)
    calendar = calendar_sums(log_calendar)

    if chunk_size <= 0:
        chunk_size = max(log_hazard.size(0), 1)

    ce_chunks, dt_chunks = [], []
    for hazard_chunk, target_chunk, wait_chunk, start_chunk, mask_chunk in zip(
        log_hazard.split(chunk_size),
        safe_targets.split(chunk_size),
        wait.split(chunk_size),
        start.split(chunk_size),
        pad_mask.split(chunk_size),
    ):
        # float32 whatever the training precision: the hazard is summed over thousands of days.
        hazard_chunk = hazard_chunk.float()
        survival = cumulative_hazard(hazard_chunk, start_chunk, wait_chunk - 1, bins, calendar)
        day_hazard = day_log_hazard(hazard_chunk, start_chunk, wait_chunk, bins, calendar)
        log_total = torch.logsumexp(day_hazard, dim=-1)
        target_hazard = day_hazard.gather(-1, target_chunk).squeeze(-1)

        zero = torch.zeros((), device=log_hazard.device, dtype=log_total.dtype)
        ce_chunks.append(torch.where(mask_chunk, log_total - target_hazard, zero))
        dt_chunks.append(torch.where(mask_chunk, survival - log1mexp_exp(log_total), zero))

    non_masked_elems = pad_mask.sum()
    denominator = non_masked_elems.maximum(torch.ones_like(non_masked_elems))
    return {
        "loss_ce": torch.cat(ce_chunks).sum() / denominator,
        "loss_dt": torch.cat(dt_chunks).sum() / denominator,
    }
