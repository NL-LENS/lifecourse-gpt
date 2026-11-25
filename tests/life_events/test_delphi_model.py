# Copyright Netherlands eScience Center and Open Data Infrastructure for Social Science and Economic Innovations
# (ODISSEI). Licensed under the Apache License 2.0, see LICENSE file.
# Partially generated and refined with Claude Code (Opus 5).
"""Delphi's model, tie mask and likelihood, and the hooks it plugs into."""

import math
import warnings

import numpy as np
import pytest
import torch

from litgpt.config import Config
from litgpt.life_events.delphi.data import NO_EVENT_ID, PAD_AGE, PAD_ID
from litgpt.life_events.delphi.generate import generate_trajectories
from litgpt.life_events.delphi.loss import chunked_cross_entropy_exp_waiting_time
from litgpt.life_events.delphi.mask import build_tie_mask, last_visible_index
from litgpt.life_events.delphi.model import (
    DAYS_PER_CALENDAR_YEAR,
    AgeEncoding,
    CalendarEncoding,
    Delphi,
    time_of_year,
    time_rope_cache,
)
from litgpt.model import GPT, apply_rope, batched_index_select, build_rope_cache, model_class
from litgpt.pretrain import _unpack_batch, forward_loss

EXTENSIONS = dict(calendar_encoding=True, time_rope=True, rotary_percentage=1.0)
"""Both optional extensions beyond Delphi, on a `_config` whose head has 4 dimensions."""

WITH_EXTENSIONS = pytest.mark.parametrize(
    "extensions", [pytest.param({}, id="delphi"), pytest.param(EXTENSIONS, id="calendar-time-rope")]
)


def _config(**kwargs):
    kwargs = (
        dict(
            model_class_name="Delphi",
            block_size=8,
            vocab_size=6,
            padded_vocab_size=6,
            n_layer=1,
            n_head=2,
            n_embd=8,
            rotary_percentage=0.0,
        )
        | kwargs
    )
    return Config(**kwargs)


def test_model_class_resolution():
    assert model_class(Config()) is GPT
    assert model_class(Config.from_name("delphi-2m")) is Delphi
    assert model_class(_config(model_class_name="litgpt.life_events.delphi.model.Delphi")) is Delphi
    with pytest.raises(ValueError, match="Unknown model_class_name"):
        model_class(_config(model_class_name="Nope"))
    with pytest.raises(TypeError, match="not a subclass"):
        model_class(_config(model_class_name="litgpt.config.Config"))


def test_plain_gpt_carries_no_delphi_modules():
    """Text checkpoints must keep loading: nothing Delphi-specific in a plain GPT."""
    keys = GPT(_config(model_class_name="GPT")).state_dict()
    assert not any(".wae." in key or "token_drop" in key for key in keys)
    delphi_keys = Delphi(_config()).state_dict()
    assert "transformer.wae.linear.weight" in delphi_keys
    assert set(delphi_keys) - set(keys) == {"transformer.wae.linear.weight", "transformer.wae.div_term"}


def test_plain_gpt_rejects_ages():
    model = GPT(_config(model_class_name="GPT"))
    idx = torch.zeros(1, 3, dtype=torch.int64)
    with pytest.raises(TypeError, match="age"):
        model(idx, age=idx)


def test_delphi_warns_about_rope():
    with pytest.warns(UserWarning, match="rotary_percentage"):
        Delphi(_config(rotary_percentage=0.25))


def test_delphi_forward_uses_age():
    torch.manual_seed(0)
    model = Delphi(_config())
    model.apply(model._init_weights)
    model.eval()
    idx = torch.tensor([[2, 3, 4]])
    young, old = torch.tensor([[0, 100, 200]]), torch.tensor([[0, 10000, 20000]])
    assert model(idx, age=young).shape == (1, 3, 6)
    assert not torch.allclose(model(idx, age=young), model(idx, age=old))
    with pytest.raises(ValueError, match="equal shape"):
        model(idx, age=young[:, :2])


def test_age_unit_rescales_the_age_encoding():
    """An age in months encodes like twelve times that age in years."""
    years, months = AgeEncoding(_config(age_unit="years")), AgeEncoding(_config(age_unit="months"))
    months.linear.load_state_dict(years.linear.state_dict())
    age = torch.tensor([[[0.0], [400.0], [9000.0]]])
    torch.testing.assert_close(months(age), years(age * 12))
    with pytest.raises(ValueError, match="age_unit"):
        AgeEncoding(_config(age_unit="decades"))


def test_tie_mask_hides_keys_at_the_target_age():
    age = torch.tensor([[0, 10, 10, 20]])
    targets_age = torch.tensor([[10, 10, 20, 30]])
    mask = build_tie_mask(age, targets_age)
    expected = torch.tensor(
        [
            # Query 0 predicts an event at age 10: it may only see itself (age 0).
            [1, 0, 0, 0],
            # Query 1 sits at its own target's age, so it has to hide itself as well.
            [1, 0, 0, 0],
            # Query 2 predicts age 20: both age-10 events are fair game now.
            [1, 1, 1, 0],
            # Query 3 predicts age 30: nothing is tied, so this is plain causal attention.
            [1, 1, 1, 1],
        ],
        dtype=torch.bool,
    )
    assert torch.equal(mask, expected[None, None])
    # The waiting time for query 1 is measured from the last event it can see.
    assert last_visible_index(mask).tolist() == [[0, 0, 2, 3]]

    # A first query tied to its own target has nothing left to see, and falls back to
    # itself rather than attending to nothing, otherwise softmax is ill-defined
    lone = build_tie_mask(torch.tensor([[10, 10]]), torch.tensor([[10, 20]]))
    assert torch.equal(lone, torch.tensor([[[[1, 0], [1, 1]]]], dtype=torch.bool))


def test_tie_mask_drops_padding():
    age = torch.tensor([[0, 5, -1]])
    targets_age = torch.tensor([[5, 9, -1]])
    mask = build_tie_mask(age, targets_age, pad_mask=torch.tensor([[True, True, False]]))[0, 0]
    assert not mask[:2, 2].any()
    assert mask[2].tolist() == [False, False, True]


def test_waiting_time_loss_matches_a_hand_computation():
    logits = torch.tensor([[[0.0, math.log(2.0)], [math.log(3.0), 0.0]]])
    age = torch.tensor([[0, 10]])
    targets = torch.tensor([[1, 0]])
    targets_age = torch.tensor([[10, 15]])
    pad_mask = torch.tensor([[True, True]])
    losses = chunked_cross_entropy_exp_waiting_time(logits, age, targets, targets_age, pad_mask)

    # Position 0: rates (1, 2), total 3, target 1 after 10 days.
    # Position 1: rates (3, 1), total 4, target 0 after 5 days.
    ce = [-math.log(2 / 3), -math.log(3 / 4)]
    dt = [3 * 10 - math.log(3), 4 * 5 - math.log(4)]
    assert losses["loss_ce"].item() == pytest.approx(sum(ce) / 2)
    assert losses["loss_dt"].item() == pytest.approx(sum(dt) / 2)

    # Chunking changes memory use, not the result.
    chunked = chunked_cross_entropy_exp_waiting_time(logits, age, targets, targets_age, pad_mask, chunk_size=1)
    assert all(torch.allclose(losses[k], chunked[k]) for k in losses)


def test_unpack_batch_only_truncates_dict_batches():
    b, t = 2, 5
    batch = {
        "input_ids": torch.zeros(b, t, dtype=torch.int32),
        "labels": torch.ones(b, t, dtype=torch.int32),
        "pad_mask": torch.ones(b, t, dtype=torch.bool),
        "note_x": torch.zeros(b, t, dtype=torch.float32),
        "birthdate": torch.arange(b, dtype=torch.int32),
        "attn_mask": torch.ones(b, 1, t, t, dtype=torch.bool),
    }
    unpacked = _unpack_batch(batch, max_seq_length=3)
    assert set(unpacked) == {"input_ids", "targets", "pad_mask", "note_x", "birthdate", "attn_mask"}
    # One value per sequence, so there is no sequence axis to cut.
    assert unpacked["birthdate"].shape == (b,) and unpacked["birthdate"].dtype == torch.int64
    assert unpacked["input_ids"].shape == (b, 3) and unpacked["input_ids"].dtype == torch.int64
    assert unpacked["targets"].dtype == torch.int64
    assert unpacked["pad_mask"].dtype == torch.bool and unpacked["note_x"].dtype == torch.float32
    assert unpacked["attn_mask"].shape == (b, 1, 3, 3)


def test_forward_loss_dispatches_on_the_model_class():
    torch.manual_seed(0)
    gpt = GPT(_config(model_class_name="GPT"))
    text = _unpack_batch(torch.randint(0, 6, (2, 9)), gpt.max_seq_length)
    assert set(forward_loss(gpt, text)) == {"loss"}

    delphi = Delphi(_config())
    example = Delphi.example_batch(2, 8, delphi.config)
    example["targets_age"] = example["age"] + 1
    assert set(forward_loss(delphi, example)) == {"loss", "loss_ce", "loss_dt"}


def test_example_batches_measure_on_the_meta_device():
    for config in (_config(model_class_name="GPT"), _config(), _config(**EXTENSIONS)):
        arch = model_class(config)
        with torch.device("meta"):
            model = arch(config)
            example = arch.example_batch(2, model.max_seq_length, config)
            loss = arch.compute_loss(model(**arch.model_inputs(example)), example, config)["loss"]
        assert loss.device.type == "meta"


def test_generate_trajectories():
    torch.manual_seed(0)
    model = Delphi(_config(block_size=16))
    model.apply(model._init_weights)
    idx, age = torch.tensor([[2, 3]]), torch.tensor([[0, 100]])
    # Nothing terminates a trajectory here, so every step must append a sampled event.
    new_idx, new_age = generate_trajectories(
        model, idx, age, max_new_tokens=4, max_age=float("inf"), generator=torch.Generator().manual_seed(0)
    )
    assert new_idx.shape == new_age.shape == (1, 6)
    assert torch.equal(new_idx[:, :2], idx)
    # Ages never go backwards, and the padding token is never sampled.
    assert (new_age.diff(dim=1) >= 0).all()
    assert not (new_idx[:, 2:] == 0).any()


@WITH_EXTENSIONS
def test_kv_cache_matches_full_forward(extensions):
    # Ages enter through the input embedding and, with `time_rope`, the rotation of a
    # token's own key, so an event's keys and values never change once appended and the
    # cache must reproduce a full re-run of the sequence.
    torch.manual_seed(0)
    model = Delphi(_config(block_size=16, **extensions)).eval()
    model.apply(model._init_weights)
    idx = torch.randint(1, 6, (3, 12))
    age = torch.randint(0, 30_000, (3, 12)).sort(dim=1).values
    birthdate = torch.tensor([-12_000, 0, 9_000])

    with torch.inference_mode():
        expected = model(idx, age=age, birthdate=birthdate)
        model.set_kv_cache(batch_size=3, max_seq_length=12)
        chunks = [model(idx[:, :5], age=age[:, :5], birthdate=birthdate, input_pos=torch.arange(5), input_pos_maxp1=5)]
        for pos in range(5, 12):
            chunks.append(
                model(
                    idx[:, pos : pos + 1],
                    age=age[:, pos : pos + 1],
                    birthdate=birthdate,
                    input_pos=torch.tensor([pos]),
                    input_pos_maxp1=pos + 1,
                )
            )
    torch.testing.assert_close(torch.cat(chunks, dim=1), expected)


def test_generate_trajectories_leaves_no_kv_cache_behind():
    model = Delphi(_config(block_size=16)).train()
    idx, age = torch.tensor([[2, 3]]), torch.tensor([[0, 100]])
    generate_trajectories(model, idx, age, max_new_tokens=3, max_age=float("inf"))
    assert model.mask_cache is None
    assert all(block.attn.kv_cache is None for block in model.transformer.h)
    assert model.training

    # Also when sampling fails partway, here by running past the model's context.
    with pytest.raises(ValueError, match="max seq length"):
        generate_trajectories(model, idx, age, max_new_tokens=20, max_age=float("inf"))
    assert model.mask_cache is None
    assert model.training


def test_batched_index_select_handles_empty_tensors():
    # Delphi has no rotary dims, so the RoPE cache it indexes by position is empty.
    t = torch.empty(16, 0)
    assert batched_index_select(t, 0, torch.tensor([[3], [5]])).shape == (2, 1, 0)
    t = torch.arange(32.0).view(16, 2)
    torch.testing.assert_close(batched_index_select(t, 0, torch.tensor([[3], [5]])), t[torch.tensor([[3], [5]])])


@WITH_EXTENSIONS
def test_generate_continues_each_row_from_its_last_real_event(extensions):
    torch.manual_seed(0)
    model = Delphi(_config(block_size=16, **extensions))
    model.apply(model._init_weights)
    lengths = [2, 5, 3]
    idx = torch.tensor([[2, 3, 0, 0, 0], [4, 2, 5, 3, 2], [5, 5, 4, 0, 0]])
    age = torch.tensor([[10, 400, -1, -1, -1], [0, 50, 90, 300, 800], [5, 6, 700, -1, -1]])
    # Each row keeps its own birthdate: dating it with another row's would change its logits.
    birthdate = torch.tensor([-5_000, 3_000, 11_000])

    # Record the logits each step samples from: the prefill covers the whole prompt,
    # every later forward a single event per row.
    seen = []
    hook = model.register_forward_hook(lambda module, args, out: seen.append(out.detach().clone()))
    n = 4
    new_idx, new_age = generate_trajectories(
        model, idx, age, max_new_tokens=n, birthdate=birthdate, max_age=float("inf")
    )
    assert new_idx.shape == new_age.shape == (3, 5 + n)
    hook.remove()
    assert len(seen) == n

    for b, L in enumerate(lengths):
        assert torch.equal(new_idx[b, :L], idx[b, :L])
        assert not (new_idx[b, L : L + n] == 0).any()
        assert (new_idx[b, L + n :] == 0).all()
        assert (new_age[b, L - 1 : L + n].diff() >= 0).all()
        assert (new_age[b, L + n :] == PAD_AGE).all()
        # Each step saw exactly the logits of running this row alone and unpadded.
        with torch.inference_mode():
            expected = model(
                new_idx[b : b + 1, : L + n], age=new_age[b : b + 1, : L + n], birthdate=birthdate[b : b + 1]
            )[0, L - 1 : L + n - 1]
        actual = torch.stack([seen[0][b, L - 1]] + [out[b, 0] for out in seen[1:]])
        torch.testing.assert_close(actual, expected)


def test_generate_pads_rows_that_stop_early():
    model = Delphi(_config(block_size=16))
    idx = torch.tensor([[2, 3, 0], [4, 5, 2]])
    # The first row is already past `max_age`, so only the second one advances.
    age = torch.tensor([[10, 1_000, -1], [0, 50, 90]])
    new_idx, new_age = generate_trajectories(model, idx, age, max_new_tokens=3, max_age=500)
    assert new_idx.shape == new_age.shape == (2, 6)
    assert torch.equal(new_idx[0, :2], idx[0, :2])
    assert torch.equal(new_age[0, :2], age[0, :2])
    assert (new_idx[0, 2:] == 0).all()
    assert (new_age[0, 2:] == PAD_AGE).all()


def test_generate_output_has_a_fixed_width():
    model = Delphi(_config(block_size=16))
    idx, age = torch.tensor([[2, 3]]), torch.tensor([[0, 100]])
    # Stops before sampling anything, and still returns the full width.
    new_idx, new_age = generate_trajectories(model, idx, age, max_new_tokens=5, max_age=50)
    assert new_idx.shape == new_age.shape == (1, 7)
    assert (new_idx[:, 2:] == 0).all()
    assert (new_age[:, 2:] == PAD_AGE).all()


def test_generate_writes_a_custom_pad_age():
    model = Delphi(_config(block_size=16))
    idx, age = torch.tensor([[2, 3, 0]]), torch.tensor([[0, 100, -1]])
    _, new_age = generate_trajectories(model, idx, age, max_new_tokens=2, max_age=50, pad_age=-999)
    assert torch.equal(new_age, torch.tensor([[0, 100, -999, -999, -999]]))


@pytest.mark.parametrize(
    "idx",
    [
        pytest.param([[0, 2, 3], [2, 3, 4]], id="left-padded"),
        pytest.param([[2, 0, 3], [2, 3, 4]], id="padding-in-the-middle"),
        pytest.param([[0, 0, 0], [2, 3, 4]], id="empty-row"),
    ],
)
def test_generate_rejects_prompts_that_are_not_right_padded(idx):
    model = Delphi(_config(block_size=16))
    idx = torch.tensor(idx)
    with pytest.raises(ValueError, match="right-padded|at least one"):
        generate_trajectories(model, idx, torch.zeros_like(idx), max_new_tokens=2)


def _model_preferring(token: int) -> Delphi:
    """A model whose logits ignore the input and put nearly all mass on `token`."""
    model = Delphi(_config(block_size=16, lm_head_bias=True))
    with torch.no_grad():
        model.lm_head.weight.zero_()
        model.lm_head.bias.fill_(-10.0)
        model.lm_head.bias[token] = 10.0
    return model


def test_no_repeat_lets_no_event_tokens_recur():
    model = _model_preferring(NO_EVENT_ID)
    idx, age = torch.tensor([[2, NO_EVENT_ID, 3]]), torch.tensor([[0, 100, 200]])
    new_idx, _ = generate_trajectories(model, idx, age, max_new_tokens=4, max_age=float("inf"), no_repeat=True)
    assert (new_idx[0, 3:] == NO_EVENT_ID).all()


def test_no_repeat_blocks_everything_not_repeatable():
    model = _model_preferring(NO_EVENT_ID)
    idx, age = torch.tensor([[2, NO_EVENT_ID, 3]]), torch.tensor([[0, 100, 200]])
    new_idx, _ = generate_trajectories(
        model, idx, age, max_new_tokens=4, max_age=float("inf"), no_repeat=True, repeatable_tokens=()
    )
    # Only events 4 and 5 are left to sample, once each; then nothing admissible remains.
    assert sorted(new_idx[0, 3:5].tolist()) == [4, 5]
    assert (new_idx[0, 5:] == PAD_ID).all()


def test_target_vocab_size_defaults_to_the_vocabulary_and_is_bounded():
    assert _config().target_vocab_size == 6
    assert _config(target_vocab_size=4).target_vocab_size == 4
    with pytest.raises(ValueError, match="target_vocab_size must be in"):
        _config(target_vocab_size=7)


def test_logits_past_target_vocab_size_do_not_enter_the_loss():
    torch.manual_seed(0)
    logits = torch.randn(2, 3, 4)
    age = torch.tensor([[0, 10, 20], [0, 5, 5]])
    targets = torch.tensor([[1, 2, 3], [0, 3, -100]])
    targets_age = torch.tensor([[10, 20, 30], [5, 5, -1]])
    pad_mask = targets != -100
    args = (age, targets, targets_age, pad_mask)
    expected = chunked_cross_entropy_exp_waiting_time(logits, *args)
    # Two more entries, huge, as statics or padding could be: sliced away, they change nothing.
    padded = torch.cat([logits, torch.full((2, 3, 2), 50.0)], dim=-1)
    actual = chunked_cross_entropy_exp_waiting_time(padded, *args, target_vocab_size=4)
    assert all(torch.allclose(expected[k], actual[k]) for k in expected)
    unmasked = chunked_cross_entropy_exp_waiting_time(padded, *args)
    assert unmasked["loss_ce"] > expected["loss_ce"] + 10


def test_compute_loss_reads_target_vocab_size_from_the_config():
    model = Delphi(_config(target_vocab_size=4, lm_head_bias=True))
    model.apply(model._init_weights)
    x = torch.tensor([[2, 3, 1, 2]])
    batch = {
        "input_ids": x,
        "labels": torch.tensor([[3, 1, 2, 3]]),
        "age": torch.tensor([[0, 10, 20, 30]]),
        "targets_age": torch.tensor([[10, 20, 30, 40]]),
        "pad_mask": torch.ones_like(x, dtype=torch.bool),
    }
    before = forward_loss(model, _unpack_batch(batch, model.max_seq_length))
    with torch.no_grad():
        model.lm_head.bias[4:] = 50.0
    after = forward_loss(model, _unpack_batch(batch, model.max_seq_length))
    assert all(torch.allclose(before[k], after[k]) for k in before)


def test_generate_never_samples_past_target_vocab_size():
    # Tokens 4 and 5 are statics: by far the likeliest logits, and in the prompt too.
    model = Delphi(_config(block_size=16, lm_head_bias=True, target_vocab_size=4))
    with torch.no_grad():
        model.lm_head.weight.zero_()
        model.lm_head.bias.fill_(0.0)
        model.lm_head.bias[4:] = 50.0
    idx, age = torch.tensor([[4, 5, 2]]), torch.tensor([[0, 0, 100]])
    # `ignore_tokens` and `repeatable_tokens` may name ids past `target_vocab_size` harmlessly.
    new_idx, _ = generate_trajectories(
        model,
        idx,
        age,
        max_new_tokens=8,
        max_age=float("inf"),
        no_repeat=True,
        ignore_tokens=(PAD_ID, 5),
        repeatable_tokens=(NO_EVENT_ID, 4),
    )
    sampled = new_idx[0, 3:]
    assert not (sampled >= 4).any()
    # Only 1 (repeatable) and 3 remain, and 2 is blocked by `no_repeat`.
    assert set(sampled[sampled != PAD_ID].tolist()) <= {NO_EVENT_ID, 3}


def _days(iso: str) -> int:
    return int(np.datetime64(iso, "D").astype(np.int64))


def test_time_of_year_follows_the_calendar():
    """Day counts alone place a date in its year to within 1.2 days, over any span."""
    dates = np.arange(np.datetime64("1900-01-01"), np.datetime64("2101-01-01"))
    day_of_year = (dates - dates.astype("datetime64[Y]")).astype(np.int64)
    fraction = time_of_year(torch.from_numpy((dates - np.datetime64("1970-01-01")).astype(np.int64)))
    assert ((fraction >= 0) & (fraction < 1)).all()
    error = fraction.double().numpy() * DAYS_PER_CALENDAR_YEAR - day_of_year
    # On the circle: Dec 31 and Jan 1 are a day apart, not a year.
    error = (error + DAYS_PER_CALENDAR_YEAR / 2) % DAYS_PER_CALENDAR_YEAR - DAYS_PER_CALENDAR_YEAR / 2
    assert np.abs(error).max() < 1.21
    # The Gregorian calendar repeats every 400 years, and so does the error. Compared on
    # the circle, since a fraction of 0.99999 is as close to New Year as one of 0.
    fraction = time_of_year(torch.tensor([-146_097, 0, 146_097]))
    assert torch.minimum(fraction, 1 - fraction).max() < 1e-5


def test_calendar_encoding_repeats_every_year():
    torch.manual_seed(0)
    encoding = CalendarEncoding(_config(calendar_harmonics=4))
    assert encoding.linear.in_features == 2 * 4 + 8
    with torch.no_grad():
        encoding.linear.weight.normal_()
    season = CalendarEncoding(_config(calendar_harmonics=4))
    with torch.no_grad():
        season.linear.weight.copy_(encoding.linear.weight)
        season.linear.weight[:, 2 * 4 :] = 0.0  # Only the harmonics of the year are left.

    september = torch.tensor([[_days("1975-09-01"), _days("2003-09-01"), _days("2024-09-01")]])
    march = torch.tensor([[_days("1975-03-01"), _days("2003-03-01"), _days("2024-03-01")]])
    same_day = season(september)
    torch.testing.assert_close(same_day, same_day[:, :1].expand_as(same_day), atol=0.2, rtol=0)
    assert (season(march) - same_day).abs().amax(-1).min() > 1.0
    # The trend tells the years apart, though: the full encoding does not repeat.
    full = encoding(september)
    assert (full[:, 1:] - full[:, :1]).abs().amax(-1).min() > 1.0


def test_calendar_encoding_dates_events_by_birthdate():
    torch.manual_seed(0)
    model = Delphi(_config(calendar_encoding=True)).eval()
    model.apply(model._init_weights)
    idx, age = torch.tensor([[2, 3, 4]]), torch.tensor([[0, 3_000, 9_000]])
    early, late = torch.tensor([_days("1950-01-01")]), torch.tensor([_days("1950-07-01")])
    assert not torch.allclose(model(idx, age=age, birthdate=early), model(idx, age=age, birthdate=late))
    with pytest.raises(ValueError, match="birthdate"):
        model(idx, age=age)
    with pytest.raises(ValueError, match="birthdate"):
        model(idx, age=age, birthdate=torch.tensor([0, 0]))
    # Without ages there is no timing at all, so nothing to date either.
    assert model(idx).shape == (1, 3, 6)

    # Delphi itself takes no notice of the birthdate.
    delphi = Delphi(_config()).eval()
    torch.testing.assert_close(delphi(idx, age=age, birthdate=early), delphi(idx, age=age, birthdate=late))
    with pytest.raises(ValueError, match="one per row"):
        generate_trajectories(delphi, idx, age, max_new_tokens=1, birthdate=torch.tensor([[0]]))


def test_calendar_encoding_needs_a_harmonic():
    with pytest.raises(ValueError, match="calendar_harmonics"):
        Delphi(_config(calendar_encoding=True, calendar_harmonics=0))


def test_time_rope_scores_depend_only_on_the_time_between_events():
    torch.manual_seed(0)
    q, k = torch.randn(2, 1, 2, 5, 8).unbind(0)  # (B, n_head, T, rope_n_elem)
    age = torch.tensor([[0, 400, 2_920, 10_000, 25_000], [100, 500, 3_020, 10_100, 25_100]])

    def scores(age):
        cos, sin = time_rope_cache(age, n_elem=8, min_period=0.25, max_period=200.0)
        return apply_rope(q, cos, sin) @ apply_rope(k, cos, sin).transpose(-1, -2)

    # The second row is the first one, 100 days later: the same gaps between events.
    same_gaps = scores(age)
    torch.testing.assert_close(same_gaps[0], same_gaps[1], atol=1e-3, rtol=1e-4)
    stretched = scores(age * torch.tensor([[1], [2]]))
    assert (stretched[0] - stretched[1]).abs().max() > 0.1


def test_time_rope_is_laid_out_like_index_rope():
    """At integer ages and with the matching periods, it is litgpt's RoPE cache exactly."""
    n_elem, base = 4, 10_000
    # Index RoPE turns by 1 and by base**-0.5 radians per position.
    periods = [2 * math.pi / theta / 365.25 for theta in (1.0, base**-0.5)]
    cos, sin = time_rope_cache(torch.arange(12)[None], n_elem, *periods)
    expected_cos, expected_sin = build_rope_cache(12, n_elem, base=base)
    torch.testing.assert_close(cos[0], expected_cos)
    torch.testing.assert_close(sin[0], expected_sin)


def test_time_rope_replaces_index_rope():
    torch.manual_seed(0)
    model = Delphi(_config(time_rope=True, rotary_percentage=1.0)).eval()
    model.apply(model._init_weights)
    idx = torch.tensor([[2, 3, 4, 5]])
    age = torch.tensor([[0, 100, 3_000, 9_000]])
    cos, sin = model.rope(4, age=age)
    assert cos.shape == sin.shape == (1, 4, 4)
    # Index RoPE would be identical for both rows, rotating by position.
    assert not torch.allclose(model(idx, age=age), model(idx, age=age * 2))
    # Without ages, the identity rotation: no timing at all.
    cos, sin = model.rope(4)
    assert (cos == 1).all() and (sin == 0).all()


def test_time_rope_validates_its_settings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # The index-RoPE warning does not apply to it.
        Delphi(_config(time_rope=True, rotary_percentage=0.5))
    with pytest.raises(ValueError, match="positive even number"):
        Delphi(_config(time_rope=True, rotary_percentage=0.0))
    with pytest.raises(ValueError, match="positive even number"):
        Delphi(_config(time_rope=True, rotary_percentage=0.25))
    with pytest.raises(ValueError, match="time_rope_min_period"):
        Delphi(_config(**EXTENSIONS, time_rope_min_period=10.0, time_rope_max_period=1.0))


def test_calendar_encoding_adds_only_its_projection():
    """Old Delphi checkpoints keep loading; time RoPE has no weights at all."""
    delphi = set(Delphi(_config()).state_dict())
    assert set(Delphi(_config(time_rope=True, rotary_percentage=1.0)).state_dict()) == delphi
    assert set(Delphi(_config(calendar_encoding=True)).state_dict()) - delphi == {"transformer.wce.linear.weight"}


def test_calendar_encoding_takes_the_dtype_of_its_weights():
    """Dates are resolved in float32 whatever the weights are in, e.g. under `bf16-true`."""
    encoding = CalendarEncoding(_config()).to(torch.bfloat16)
    assert encoding(torch.tensor([[-20_000, 0, 20_000]])).dtype == torch.bfloat16
