# Copyright Netherlands eScience Center and Open Data Infrastructure for Social Science and Economic Innovations
# (ODISSEI). Licensed under the Apache License 2.0, see LICENSE file.
# Partially generated and refined with Claude Code (Opus 5.5).
"""Piecewise-constant hazards over days since the last event, and the calendar term."""

import calendar
import math
from datetime import date, timedelta

import lightning as L
import numpy as np
import pytest
import torch

from litgpt import pretrain
from litgpt.args import TrainArgs
from litgpt.config import Config
from litgpt.life_events.delphi.data import PAD_AGE, PAD_ID, DelphiLifeEvents
from litgpt.life_events.delphi.generate import generate_trajectories
from litgpt.life_events.delphi.hazard import (
    CALENDAR_SCALE,
    CalendarHazard,
    bin_bounds,
    calendar_exposure,
    calendar_sums,
    civil_date,
    cumulative_hazard,
    log1mexp_exp,
    sample_piecewise,
)
from litgpt.life_events.delphi.loss import chunked_piecewise_hazard_nll
from litgpt.life_events.delphi.mask import build_tie_mask, last_visible_index
from litgpt.life_events.delphi.model import Delphi, HazardOutput, PiecewiseHazardDelphi
from litgpt.model import model_class
from litgpt.pretrain import _unpack_batch, forward_loss

from . import helpers

EPOCH = date(1970, 1, 1)


def _day(iso: str) -> int:
    return (date.fromisoformat(iso) - EPOCH).days


def _slot(day: int) -> int:
    """Day-of-year slot by the standard library: February 29th is slot 59 in every year."""
    d = EPOCH + timedelta(days=day)
    doy = d.timetuple().tm_yday - 1
    return doy + 1 if not calendar.isleap(d.year) and doy >= 59 else doy


def _config(**kwargs):
    kwargs = (
        dict(
            model_class_name="PiecewiseHazardDelphi",
            block_size=16,
            vocab_size=6,
            padded_vocab_size=6,
            n_layer=1,
            n_head=2,
            n_embd=8,
            rotary_percentage=0.0,
            hazard_bins=[8, 31],
        )
        | kwargs
    )
    return Config(**kwargs)


def _profile(n_types=3, scale=1.5, seed=0):
    torch.manual_seed(seed)
    module = CalendarHazard(n_types)
    with torch.no_grad():
        module.weight.normal_(0.0, scale / module.scale)
    return module()


# ---- dates and the calendar term ----------------------------------------------------


def test_civil_date_matches_the_standard_library():
    days = torch.arange(_day("1890-01-01"), _day("2130-12-31"))
    year, slot = civil_date(days)
    dates = np.datetime64("1970-01-01") + days.numpy().astype("timedelta64[D]")
    assert (year.numpy() == dates.astype("datetime64[Y]").astype(int) + 1970).all()
    assert all(s == _slot(d) for s, d in zip(slot[::37].tolist(), days[::37].tolist()))
    for iso, expected in [("2024-01-01", 0), ("2024-02-29", 59), ("2023-03-01", 60), ("2100-03-01", 60)]:
        assert civil_date(torch.tensor(_day(iso)))[1].item() == expected
    # Common years skip the leap day's slot, leap years (2000, but not 1900 or 2100) use it.
    assert {int(s) for s in civil_date(torch.arange(_day("1900-01-01"), _day("1901-01-01")))[1]} == set(range(366)) - {
        59
    }
    assert civil_date(torch.arange(_day("2000-01-01"), _day("2001-01-01")))[1].unique().numel() == 366


def test_calendar_profile_starts_flat_and_stays_normalized():
    module = CalendarHazard(4)
    assert torch.equal(module(), torch.zeros(4, 366))
    with torch.no_grad():
        module.weight.normal_(0.0, 3.0 / module.scale)
    assert torch.allclose(module().exp().mean(-1), torch.ones(4))


@pytest.mark.parametrize(
    "first, last",
    [
        ("2024-02-27", "2024-03-02"),  # across February 29th
        ("2023-02-27", "2023-03-02"),  # where there is none
        ("1899-12-20", "1901-03-05"),  # 1900 is a common year
        ("1999-12-20", "2001-03-05"),  # 2000 is a leap year
        ("2023-12-31", "2024-01-01"),
        ("2010-05-05", "2010-05-05"),
        ("1987-07-01", "2026-01-01"),  # decades
        ("2020-01-02", "2020-01-01"),  # empty
    ],
)
def test_calendar_exposure_sums_the_profile_day_by_day(first, last):
    log_calendar = _profile()
    first, last = _day(first), _day(last)
    expected = sum(
        (log_calendar[:, _slot(d)].double().exp() for d in range(first, last + 1)), torch.zeros(3, dtype=torch.float64)
    )
    got = calendar_exposure(calendar_sums(log_calendar), torch.tensor([first]), torch.tensor([last]))[0]
    torch.testing.assert_close(got.double(), expected, rtol=1e-5, atol=1e-3)


def test_calendar_learns_a_certain_date_in_few_steps():
    # Adam moves each parameter by about the learning rate per step; unscaled, a table entry
    # would take thousands of steps to reach the peak of a date that is certain.
    module = CalendarHazard(1)
    optimizer = torch.optim.AdamW(module.parameters(), lr=6e-4, weight_decay=0.1)
    for _ in range(200):
        optimizer.zero_grad()
        (-module()[0, 0]).backward()  # the log-likelihood of an event on January 1st
        optimizer.step()
    assert module()[0, 0] > 0.9 * math.log(366)


def test_log1mexp_exp_is_accurate_with_finite_gradients():
    x = torch.linspace(-150.0, 150.0, 3001, requires_grad=True)
    y = log1mexp_exp(x)
    y.sum().backward()
    assert torch.isfinite(y).all() and torch.isfinite(x.grad).all()
    reference = torch.log(-torch.expm1(-x.detach().double().exp()))
    finite = torch.isfinite(reference)
    torch.testing.assert_close(y.detach().double()[finite], reference[finite], rtol=1e-6, atol=1e-6)


# ---- the likelihood -------------------------------------------------------------------


def _brute_force_nll(log_hazard, age, targets, targets_age, pad_mask, bins, log_calendar, birthdate, attn):
    """The grouped likelihood, summed day by day in float64."""
    B, T, width = log_hazard.shape
    a = log_hazard.double().reshape(B, T, len(bins) + 1, width // (len(bins) + 1))
    firsts = [1, *bins]
    visible = last_visible_index(attn) if attn is not None else torch.arange(T).expand(B, T)
    ce = dt = 0.0
    n = 0
    for b in range(B):
        for t in range(T):
            if not pad_mask[b, t]:
                continue
            n += 1
            j = int(visible[b, t])
            start, wait = int(age[b, j]), max(int(targets_age[b, j] - age[b, j]), 1)
            day0 = start + int(birthdate[b]) if log_calendar is not None else 0

            def hazard(i):
                log_h = a[b, t, max(k for k, first in enumerate(firsts) if i >= first)]
                if log_calendar is not None:
                    log_h = log_h + log_calendar.double()[:, _slot(day0 + i)]
                return log_h.exp()

            dt += sum(float(hazard(i).sum()) for i in range(1, wait))
            h = hazard(wait)
            dt -= math.log(1 - math.exp(-float(h.sum())))
            ce -= math.log(float(h[targets[b, t]] / h.sum()))
    return ce / n, dt / n


@pytest.mark.parametrize("with_calendar", [False, True])
def test_loss_matches_a_day_by_day_likelihood(with_calendar):
    torch.manual_seed(0)
    bins = [3, 10, 60]
    K = 3
    age = torch.tensor([[0, 5, 5, 40, 400, PAD_AGE], [0, 1, 300, 301, 1000, 1500]])
    targets_age = torch.cat([age[:, 1:], torch.tensor([[PAD_AGE], [1900]])], dim=1)
    targets_age[0, 4] = 950
    targets = torch.tensor([[1, 2, 0, 2, 1, -100], [2, -100, 1, 0, -100, 1]])
    pad_mask = targets != -100
    real = age != PAD_AGE
    attn = build_tie_mask(age, targets_age, real)
    log_hazard = torch.randn(2, 6, (len(bins) + 1) * K) - 4
    log_calendar = _profile(K) if with_calendar else None
    birthdate = torch.tensor([_day("1999-12-30"), _day("1987-02-28")])

    losses = chunked_piecewise_hazard_nll(
        log_hazard,
        age,
        targets,
        targets_age,
        pad_mask,
        bins,
        attn_mask=attn,
        log_calendar=log_calendar,
        birthdate=birthdate,
    )
    ce, dt = _brute_force_nll(log_hazard, age, targets, targets_age, pad_mask, bins, log_calendar, birthdate, attn)
    assert losses["loss_ce"].item() == pytest.approx(ce, rel=1e-5)
    assert losses["loss_dt"].item() == pytest.approx(dt, rel=1e-4)

    chunked = chunked_piecewise_hazard_nll(
        log_hazard,
        age,
        targets,
        targets_age,
        pad_mask,
        bins,
        chunk_size=1,
        attn_mask=attn,
        log_calendar=log_calendar,
        birthdate=birthdate,
    )
    assert all(torch.allclose(losses[k], chunked[k]) for k in losses)


def test_a_single_bin_without_calendar_is_delphi_grouped_to_days():
    # Rates (1, 2) per 100 days, total 0.03; event 1 after 10 days.
    log_hazard = torch.log(torch.tensor([[[0.01, 0.02]]]))
    losses = chunked_piecewise_hazard_nll(
        log_hazard, torch.tensor([[0]]), torch.tensor([[1]]), torch.tensor([[10]]), torch.tensor([[True]]), []
    )
    assert losses["loss_ce"].item() == pytest.approx(-math.log(2 / 3))
    assert losses["loss_dt"].item() == pytest.approx(0.03 * 9 - math.log(1 - math.exp(-0.03)))


def test_a_certain_date_has_a_likelihood_near_one():
    # The point of grouping by day: all hazard on a single date makes it nearly certain,
    # which a continuous density over a day of constant hazard could never express.
    module = CalendarHazard(2)
    with torch.no_grad():
        module.weight[1, 0] = 40.0 / module.scale  # January 1st
    log_hazard = torch.tensor([[[-30.0, -2.0]]])  # one bin; type 1 on Jan 1 has hazard 366 / e^2 ~ 50
    start, target = _day("2020-01-01"), _day("2021-01-01")
    losses = chunked_piecewise_hazard_nll(
        log_hazard,
        torch.tensor([[0]]),
        torch.tensor([[1]]),
        torch.tensor([[target - start]]),
        torch.tensor([[True]]),
        [],
        log_calendar=module(),
        birthdate=torch.tensor([start]),
    )
    assert losses["loss_ce"].item() + losses["loss_dt"].item() < 1e-6


def test_gradients_stay_finite_at_extremes():
    torch.manual_seed(0)
    bins = [2, 30]
    K = 4
    log_hazard = torch.empty(2, 5, 3 * K).uniform_(-100.0, 60.0).requires_grad_()
    module = CalendarHazard(K)
    with torch.no_grad():
        module.weight.uniform_(-30.0 / module.scale, 30.0 / module.scale)
    age = torch.tensor([[0, 1, 2, 2000, PAD_AGE], [0, 3, 4, PAD_AGE, PAD_AGE]])
    targets_age = torch.tensor([[1, 2, 2000, 2001, PAD_AGE], [3, 4, 10, PAD_AGE, PAD_AGE]])
    targets = torch.tensor([[1, 2, 3, 0, -100], [3, -100, 2, -100, -100]])
    pad_mask = targets != -100
    losses = chunked_piecewise_hazard_nll(
        log_hazard,
        age,
        targets,
        targets_age,
        pad_mask,
        bins,
        log_calendar=module(),
        birthdate=torch.full((age.size(0),), _day("1950-06-01")),
    )
    (losses["loss_ce"] + losses["loss_dt"]).backward()
    assert torch.isfinite(log_hazard.grad).all() and torch.isfinite(module.weight.grad).all()


def test_calendar_needs_birthdates():
    with pytest.raises(ValueError, match="birthdate"):
        chunked_piecewise_hazard_nll(
            torch.zeros(1, 1, 2),
            torch.tensor([[0]]),
            torch.tensor([[1]]),
            torch.tensor([[5]]),
            torch.tensor([[True]]),
            [],
            log_calendar=torch.zeros(2, 366),
        )


# ---- sampling -----------------------------------------------------------------------


@pytest.mark.parametrize("with_calendar", [False, True])
def test_sampled_day_is_the_first_to_reach_the_draw(with_calendar):
    torch.manual_seed(0)
    bins = bin_bounds([3, 10, 40])
    K = 3
    log_hazard = torch.randn(64, 4, K) - 4
    log_hazard[:5, :, 1] = -torch.inf  # types that cannot occur
    log_calendar = _profile(K, scale=0.5) if with_calendar else None
    start = torch.randint(_day("1990-01-01"), _day("2030-01-01"), (64,))
    max_wait = 3000
    draws = torch.empty(64).exponential_()
    draws[-1] = 1e6  # never reached

    calendar = calendar_sums(log_calendar)
    day, token = sample_piecewise(log_hazard, start, bins, calendar, max_wait, exp_draw=draws)
    for n in range(0, max_wait + 1, 97):
        cumulative = cumulative_hazard(log_hazard, start, torch.full((64,), n), bins, calendar)
        # The day reaches the draw, the day before does not.
        assert ((cumulative >= draws) == (day <= n)).float().mean() > 0.98  # float32 rounding at the boundary
    assert day[-1] == max_wait and (day >= 1).all()
    assert not (token[:5] == 1).any()


@pytest.mark.parametrize("with_calendar", [False, True])
def test_sampled_days_and_types_follow_the_likelihood(with_calendar):
    torch.manual_seed(0)
    hazard_bins = [3, 12]
    bins = bin_bounds(hazard_bins)
    log_hazard = torch.log(torch.tensor([[0.10, 0.05], [0.02, 0.08], [0.04, 0.04]]))
    log_calendar = None
    if with_calendar:
        module = CalendarHazard(2)
        with torch.no_grad():
            module.weight[0, 0] = 3.0 / module.scale  # type 0 peaks on January 1st
            module.weight[1, 59] = 2.0 / module.scale  # type 1 on February 29th
        log_calendar = module()
    start = _day("2023-12-20")
    N = 200_000
    day, token = sample_piecewise(
        log_hazard.expand(N, -1, -1),
        torch.full((N,), start),
        bins,
        calendar_sums(log_calendar),
        400,
        generator=torch.Generator().manual_seed(0),
    )

    survival = 1.0
    for n in range(1, 120):
        h = log_hazard[0 if n < 3 else 1 if n < 12 else 2].double().exp()
        if log_calendar is not None:
            h = h * log_calendar[:, _slot(start + n)].double().exp()
        p_day = survival * (1 - math.exp(-float(h.sum())))
        for k in range(2):
            p = p_day * float(h[k] / h.sum())
            observed = float(((day == n) & (token == k)).double().mean())
            assert abs(observed - p) < 5 * math.sqrt(p * (1 - p) / N) + 1e-4, (n, k, observed, p)
        survival *= math.exp(-float(h.sum()))


# ---- the model ----------------------------------------------------------------------


def test_head_and_calendar_follow_the_config():
    model = PiecewiseHazardDelphi(_config())
    assert model.lm_head.out_features == 3 * 6 and model.calendar is None
    assert "calendar.weight" not in model.state_dict()
    model = PiecewiseHazardDelphi(_config(hazard_bins=[], calendar_hazard_scale=CALENDAR_SCALE, target_vocab_size=4))
    assert model.lm_head.out_features == 4 and model.calendar.weight.shape == (4, 366)
    out = model(torch.tensor([[2, 3]]), age=torch.tensor([[0, 10]]))
    assert isinstance(out, HazardOutput)
    assert out.log_hazard.shape == (1, 2, 4) and out.log_calendar.shape == (4, 366)
    assert model.calendar.scale == CALENDAR_SCALE and Config().calendar_hazard_scale == 0
    model = PiecewiseHazardDelphi(_config(calendar_hazard_scale=10.0))
    assert model.calendar.scale == 10.0
    # Delphi itself keeps its vocabulary-sized head and plain logits.
    delphi = Delphi(_config(model_class_name="Delphi", hazard_bins=None))
    assert delphi.lm_head.out_features == 6 and not hasattr(delphi, "calendar")
    assert not isinstance(delphi(torch.tensor([[2]]), age=torch.tensor([[0]])), tuple)


def test_the_classes_are_selected_by_name():
    assert model_class(_config()) is PiecewiseHazardDelphi
    assert model_class(Config.from_name("delphi-2m-piecewise")) is PiecewiseHazardDelphi
    assert model_class(Config.from_name("delphi-2m")) is Delphi
    assert issubclass(PiecewiseHazardDelphi, Delphi)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(hazard_bins=None), "needs hazard_bins"),
        (dict(hazard_bins=None, calendar_hazard_scale=CALENDAR_SCALE), "needs hazard_bins"),
        (dict(hazard_bins=[10, 10]), "strictly increasing"),
        (dict(hazard_bins=[1, 10]), "strictly increasing"),
        (dict(t_min=1.0), "t_min"),
        (dict(calendar_hazard_scale=-1.0), "calendar_hazard_scale"),
        (dict(calendar_hazard_scale=float("inf")), "calendar_hazard_scale"),
        (dict(calendar_hazard_scale=float("nan")), "calendar_hazard_scale"),
    ],
)
def test_bad_hazard_configs_are_rejected(kwargs, match):
    with pytest.raises(ValueError, match=match):
        PiecewiseHazardDelphi(_config(**kwargs))


@pytest.mark.parametrize(
    "kwargs",
    [dict(hazard_bins=[]), dict(hazard_bins=[8, 31]), dict(hazard_bins=None, calendar_hazard_scale=CALENDAR_SCALE)],
)
def test_delphi_rejects_the_piecewise_options(kwargs):
    """A checkpoint labelled Delphi is always trained under Delphi's exponential waiting time."""
    with pytest.raises(ValueError, match="PiecewiseHazardDelphi"):
        Delphi(_config(model_class_name="Delphi", **kwargs))


@pytest.mark.parametrize("calendar_hazard_scale", [0.0, CALENDAR_SCALE])
def test_forward_loss_and_flop_measurement(calendar_hazard_scale):
    config = _config(calendar_hazard_scale=calendar_hazard_scale)
    torch.manual_seed(0)
    model = PiecewiseHazardDelphi(config)
    example = PiecewiseHazardDelphi.example_batch(2, 8, config)
    example["targets_age"] = example["age"] + 1
    losses = forward_loss(model, example)
    assert set(losses) == {"loss", "loss_ce", "loss_dt"} and torch.isfinite(losses["loss"])
    losses["loss"].backward()
    if calendar_hazard_scale:
        assert model.calendar.weight.grad is not None

    arch = model_class(config)
    with torch.device("meta"):
        meta = arch(config)
        example = arch.example_batch(2, meta.max_seq_length, config)
        loss = arch.compute_loss(meta(**arch.model_inputs(example)), example, config)["loss"]
    assert loss.device.type == "meta"


def test_training_batches_reach_the_calendar(tmp_path, dataset):
    data = helpers.prepared(tmp_path, dataset, cls=DelphiLifeEvents, no_event_mode="none")
    config = _config(
        vocab_size=data.vocab_size,
        padded_vocab_size=data.vocab_size,
        target_vocab_size=data.target_vocab_size,
        calendar_hazard_scale=CALENDAR_SCALE,
    )
    torch.manual_seed(0)
    model = PiecewiseHazardDelphi(config)
    with torch.no_grad():
        model.calendar.weight.normal_(0.0, 1.0 / model.calendar.scale)  # a flat profile ignores dates
    batch = _unpack_batch(next(iter(data.train_dataloader())), model.max_seq_length)
    losses = forward_loss(model, batch)
    assert torch.isfinite(losses["loss"])
    # The calendar term reads the birthdate: a different one moves the loss.
    batch["birthdate"] = batch["birthdate"] + 100
    assert forward_loss(model, batch)["loss"] != losses["loss"]


def test_kv_cache_matches_full_forward():
    torch.manual_seed(0)
    model = PiecewiseHazardDelphi(_config(calendar_hazard_scale=CALENDAR_SCALE)).eval()
    model.apply(model._init_weights)
    idx = torch.randint(1, 6, (2, 10))
    age = torch.randint(0, 30_000, (2, 10)).sort(dim=1).values
    with torch.inference_mode():
        expected = model(idx, age=age)
        model.set_kv_cache(batch_size=2, max_seq_length=10)
        chunks = [model(idx[:, :4], age=age[:, :4], input_pos=torch.arange(4), input_pos_maxp1=4)]
        for pos in range(4, 10):
            chunks.append(
                model(
                    idx[:, pos : pos + 1],
                    age=age[:, pos : pos + 1],
                    input_pos=torch.tensor([pos]),
                    input_pos_maxp1=pos + 1,
                )
            )
    torch.testing.assert_close(torch.cat([c.log_hazard for c in chunks], dim=1), expected.log_hazard)
    assert all(torch.equal(c.log_calendar, expected.log_calendar) for c in chunks)


def _fixed_model(log_hazards, calendar_weights=None, **config_kwargs):
    """A model whose head ignores its input: `log_hazards` per bin and type, flattened bin-major."""
    model = PiecewiseHazardDelphi(_config(lm_head_bias=True, **config_kwargs))
    with torch.no_grad():
        model.lm_head.weight.zero_()
        model.lm_head.bias.copy_(torch.tensor(log_hazards, dtype=torch.float32).flatten())
        if calendar_weights is not None:
            model.calendar.weight.copy_(calendar_weights)
    return model


def test_generated_events_fall_on_the_calendar_date():
    # Only type 2 occurs, and only on January 1st, where it is nearly certain.
    weights = torch.zeros(6, 366)
    weights[2, 0] = 40.0 / CALENDAR_SCALE
    model = _fixed_model(
        [[-50.0, -50.0, 0.0, -50.0, -50.0, -50.0]], weights, hazard_bins=[], calendar_hazard_scale=CALENDAR_SCALE
    )
    birthdate = torch.tensor([_day("1990-06-15"), _day("1983-02-28")])
    idx, age = torch.tensor([[2, 3], [3, PAD_ID]]), torch.tensor([[0, 7000], [0, 0]])
    with pytest.raises(ValueError, match="birthdate"):
        generate_trajectories(model, idx, age, max_new_tokens=6, max_age=float("inf"))
    new_idx, new_age = generate_trajectories(
        model,
        idx,
        age,
        max_new_tokens=6,
        max_age=float("inf"),
        birthdate=birthdate,
        generator=torch.Generator().manual_seed(0),
    )
    for row, start in ((0, 2), (1, 1)):
        # Six new events each; the shorter prompt leaves one slot of padding at the end.
        assert (new_idx[row, start : start + 6] == 2).all()
        dates = [EPOCH + timedelta(days=int(birthdate[row] + a)) for a in new_age[row, start : start + 6].tolist()]
        assert all((d.month, d.day) == (1, 1) for d in dates)
        assert [d.year for d in dates] == list(range(dates[0].year, dates[0].year + len(dates)))


def test_no_repeat_and_ignored_tokens_hold_with_bins():
    torch.manual_seed(0)
    model = PiecewiseHazardDelphi(_config())
    model.apply(model._init_weights)
    idx, age = torch.tensor([[2, 3]]), torch.tensor([[0, 100]])
    new_idx, new_age = generate_trajectories(
        model,
        idx,
        age,
        max_new_tokens=6,
        max_age=float("inf"),
        no_repeat=True,
        repeatable_tokens=(),
        generator=torch.Generator().manual_seed(0),
    )
    sampled = new_idx[0, 2:][new_idx[0, 2:] != PAD_ID].tolist()
    # Types 2 and 3 are in the prompt and padding is ignored: only 1, 4 and 5 remain, once each.
    assert sorted(sampled) == [1, 4, 5]
    assert (new_age[0, 1 : 2 + len(sampled)].diff() >= 1).all()


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(hazard_bins=[8, 31]),
        dict(hazard_bins=[], target_vocab_size=4),
        # Two bins of three event types: the head has the vocabulary's shape, not its rows.
        dict(hazard_bins=[8], target_vocab_size=3),
    ],
)
def test_tied_embeddings_are_refused(tmp_path, dataset, kwargs):
    data = helpers.make_module(tmp_path, dataset, cls=DelphiLifeEvents)
    train = TrainArgs(tie_embeddings=True, max_tokens=16, max_norm=1.0, micro_batch_size=1, global_batch_size=1)
    with pytest.raises(ValueError, match="tie_embeddings"):
        pretrain.setup("custom", model_config=_config(**kwargs), data=data, out_dir=tmp_path / "out", train=train)
    # Refused before the data is prepared or the run directory made.
    assert not (tmp_path / "cache").exists() and not (tmp_path / "out").exists()


def test_a_wrapped_model_is_sampled_with_its_bins():
    """A Fabric-wrapped model is no `PiecewiseHazardDelphi` instance, yet samples as one."""
    torch.manual_seed(0)
    model = PiecewiseHazardDelphi(_config())
    model.apply(model._init_weights)
    wrapped = L.Fabric(accelerator="cpu", devices=1).setup(model)
    assert not isinstance(wrapped, PiecewiseHazardDelphi)
    idx, age = torch.tensor([[2, 3]]), torch.tensor([[0, 100]])
    expected, got = (
        generate_trajectories(
            m, idx, age, max_new_tokens=6, max_age=float("inf"), generator=torch.Generator().manual_seed(0)
        )
        for m in (model, wrapped)
    )
    assert torch.equal(got[0], expected[0]) and torch.equal(got[1], expected[1])


def test_generate_cli_with_calendar_hazard(tmp_path, dataset):
    pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    from litgpt.generate import setup as generate

    from .test_generate_cli import _checkpoint

    config_kwargs = dict(
        model_class_name="PiecewiseHazardDelphi", hazard_bins=[30, 365], calendar_hazard_scale=CALENDAR_SCALE
    )
    checkpoint_dir, _ = _checkpoint(tmp_path, dataset, config_kwargs=config_kwargs)
    out_path = tmp_path / "trajectories.parquet"
    generate(checkpoint_dir, out_path=out_path, split="all", num_samples=2, max_new_tokens=4, max_age=100)
    rows = pq.read_table(out_path).to_pylist()
    assert any(row["GENERATED"] for row in rows)
