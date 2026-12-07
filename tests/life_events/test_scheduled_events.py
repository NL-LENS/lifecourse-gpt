# Copyright Netherlands eScience Center and Open Data Infrastructure for Social Science and Economic Innovations
# (ODISSEI). Licensed under the Apache License 2.0, see LICENSE file.
# Partially generated and refined with Claude Code (Opus 5.5).
"""Scheduled events: read as inputs, never predicted, and inserted by their rule when sampling."""

import json
import math
from datetime import date, timedelta
from functools import partial
from unittest import mock
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from litgpt.config import Config
from litgpt.life_events.data import EventVocab, ScheduledEvent
from litgpt.life_events.delphi.data import PAD_ID, DelphiDataset, DelphiLifeEvents, delphi_collate_fn
from litgpt.life_events.delphi.generate import generate_trajectories
from litgpt.life_events.delphi.loss import chunked_cross_entropy_exp_waiting_time
from litgpt.life_events.delphi.model import Delphi

from . import helpers
from .helpers import BIRTHDATES, STATICS, write_parquet, write_persons

INCOME = {"event": "INCOME", "month": 1, "day": 1, "min_age": 18}

prepared = partial(helpers.prepared, cls=DelphiLifeEvents, no_event_mode="none")


def _days(person, iso):
    return (date.fromisoformat(iso) - date.fromisoformat(BIRTHDATES[person])).days


@pytest.fixture()
def income_dataset(tmp_path):
    """`INCOME` every January 1st from age 18, as `INCOME` declares, plus ordinary events.

    a: born 2000-01-01, so the first `INCOME` falls on the 18th birthday itself.
    b: born 1990-06-15, so the first one is the January 1st after the 18th birthday.
    c: dies in 2010, and has no `INCOME` after that.
    """
    pytest.importorskip("duckdb")
    rows = [("a", f"{year}-01-01", "INCOME") for year in range(2018, 2025)]
    rows += [("b", f"{year}-01-01", "INCOME") for year in range(2009, 2025)]
    rows += [("c", f"{year}-01-01", "INCOME") for year in range(2004, 2011)]
    rows += [("a", "2019-05-01", "job"), ("a", "2021-03-03", "move"), ("b", "2010-02-02", "job")]
    rows += [("c", "2008-08-08", "marriage"), ("c", "2010-06-01", "death")]
    events = write_parquet(tmp_path / "income.parquet", rows, notes_sql="{'a': 1}")
    return [str(events)], str(write_persons(tmp_path / "persons.parquet"))


# ---- the rule ------------------------------------------------------------------------


def _iso_dates(spec, born, until_years=100):
    birth = (date.fromisoformat(born) - date(1970, 1, 1)).days
    ages = spec.ages(birth, round(until_years * 365.25))
    return [(date.fromisoformat(born) + timedelta(days=int(age))).isoformat() for age in ages]


def test_ages_start_on_or_after_the_min_age_birthday():
    spec = ScheduledEvent(**INCOME)
    # Born on January 1st: the 18th birthday is itself a January 1st.
    assert _iso_dates(spec, "2001-01-01", until_years=20)[:2] == ["2019-01-01", "2020-01-01"]
    # Born a day later: that January 1st is still before the birthday.
    assert _iso_dates(spec, "2001-01-02", until_years=20)[:1] == ["2020-01-01"]
    # Ages, not dates: the gaps follow the calendar, 366 days across a leap year.
    birth = (date(2001, 1, 1) - date(1970, 1, 1)).days
    assert np.diff(spec.ages(birth, 365 * 30)).tolist()[:3] == [365, 366, 365]


def test_ages_include_until_and_stop_there():
    spec = ScheduledEvent("X", month=6, day=30)
    birth = (date(2000, 6, 30) - date(1970, 1, 1)).days
    # 2001-06-30 and 2002-06-30; the next leap day is not until 2004.
    assert spec.ages(birth, 730).tolist() == [0, 365, 730]
    assert spec.ages(birth, 729).tolist() == [0, 365]
    assert spec.ages(birth, -1).size == 0


def test_a_february_29th_birthday_falls_on_march_1st_in_a_common_year():
    spec = ScheduledEvent("X", month=3, day=1, min_age=1)
    assert _iso_dates(spec, "2000-02-29", until_years=3) == ["2001-03-01", "2002-03-01", "2003-03-01"]


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(month=2, day=29), "occurs every year"),
        (dict(month=13, day=1), "occurs every year"),
        (dict(min_age=-1), "non-negative"),
    ],
)
def test_invalid_rules_are_rejected(kwargs, match):
    with pytest.raises(ValueError, match=match):
        ScheduledEvent("X", **kwargs)


# ---- the vocabulary and the cache -----------------------------------------------------


def test_vocab_places_scheduled_events_between_events_and_statics(tmp_path):
    vocab = EventVocab(["a", "b"], ("<pad>",), statics=["G=F"], scheduled=["S"])
    assert vocab.itos == ["<pad>", "a", "b", "S", "G=F"]
    assert vocab.target_vocab_size == vocab.first_scheduled_id == 3
    assert vocab.first_static_id == 4
    assert vocab.events == ["a", "b", "S"] and vocab.target_events == ["a", "b"]
    assert vocab.scheduled == ["S"] and vocab.scheduled_ids == [3]

    vocab.save(tmp_path / "vocab.json")
    assert EventVocab.load(tmp_path / "vocab.json").itos == vocab.itos
    with pytest.raises(ValueError, match="duplicates"):
        EventVocab(["a", "S"], scheduled=["S"])


def test_a_vocab_saved_before_scheduled_events_still_loads(tmp_path):
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps({"version": 1, "specials": ["<pad>"], "events": ["a"], "statics": []}))
    vocab = EventVocab.load(path)
    assert vocab.scheduled == [] and vocab.target_vocab_size == vocab.first_static_id == 2


def test_cache_puts_scheduled_events_past_target_vocab_size(tmp_path, income_dataset):
    data = prepared(tmp_path, income_dataset, scheduled_events=[INCOME])
    vocab = data.vocab
    assert vocab.target_events == ["death", "job", "marriage", "move"]
    assert vocab.scheduled == ["INCOME"]
    assert data.target_vocab_size == vocab.stoi["INCOME"] == vocab.vocab_size - 1
    meta = helpers.meta(data)
    assert meta["scheduled"] == ["INCOME"] and meta["target_vocab_size"] == data.target_vocab_size


def test_scheduled_events_and_statics_together(tmp_path, income_dataset):
    event_paths, _ = income_dataset
    persons = str(write_persons(tmp_path / "persons_static.parquet", statics=STATICS))
    data = prepared(tmp_path, (event_paths, persons), scheduled_events=[INCOME], static_fields=["GENDER"])
    vocab = data.vocab
    assert vocab.itos[vocab.first_scheduled_id : vocab.first_static_id] == ["INCOME"]
    assert all(label.startswith("GENDER=") for label in vocab.statics)
    assert data.target_vocab_size == vocab.first_scheduled_id


def test_a_scheduled_event_absent_from_the_data_is_rejected(tmp_path, income_dataset):
    with pytest.raises(ValueError, match="do not occur in the data"):
        prepared(tmp_path, income_dataset, scheduled_events=[{"event": "income"}])


def test_a_cache_built_with_other_scheduled_events_is_rejected(tmp_path, income_dataset):
    prepared(tmp_path, income_dataset)
    data = helpers.make_module(tmp_path, income_dataset, cls=DelphiLifeEvents, scheduled_events=[INCOME])
    with pytest.raises(ValueError, match="scheduled events"):
        data.setup()


def test_a_loaded_vocab_must_schedule_the_same_events(tmp_path, income_dataset):
    vocab_path = tmp_path / "vocab.json"
    prepared(tmp_path, income_dataset, vocab_path=vocab_path)
    with pytest.raises(ValueError, match="schedules"):
        prepared(tmp_path / "other", income_dataset, vocab_path=vocab_path, scheduled_events=[INCOME])


def test_the_same_event_cannot_be_scheduled_twice(tmp_path, income_dataset):
    with pytest.raises(ValueError, match="more than once"):
        helpers.make_module(tmp_path, income_dataset, cls=DelphiLifeEvents, scheduled_events=[INCOME, INCOME])


# ---- training batches and the loss ------------------------------------------------------


def _sample(data, person, **kwargs):
    store = data.train_dataset.store
    i = int(np.flatnonzero(store.ids == person)[0])
    kwargs = dict(max_seq_length=-1, no_event_mode="none", select="left") | kwargs
    return DelphiDataset(store, np.array([i]), **kwargs)[0]


def test_scheduled_targets_are_censored_not_predicted(tmp_path, income_dataset):
    data = prepared(tmp_path, income_dataset, scheduled_events=[INCOME])
    income = data.vocab.stoi["INCOME"]
    sample = _sample(data, "a")
    # Still read: every `INCOME` is an input.
    assert (sample["input_ids"] == income).sum() == 7 - 1  # the last one is only ever a target
    # Never predicted: wherever one is next, the label is ignored and the position censored.
    next_is_income = torch.cat([sample["input_ids"][1:], sample["input_ids"].new_tensor([income])]) == income
    assert torch.equal(sample["censored"], next_is_income)
    assert (sample["labels"][sample["censored"]] == data.ignore_index).all()
    assert (sample["labels"][~sample["censored"]] != data.ignore_index).all()
    # The censored position still knows when the scheduled event came, for the survival term.
    first = int(torch.nonzero(sample["censored"])[0])
    assert sample["targets_age"][first] == _days("a", "2019-01-01")

    batch = delphi_collate_fn([sample, _sample(data, "b")])
    assert not (batch["pad_mask"] & batch["censored"]).any()
    assert not batch["censored"][batch["input_ids"] == PAD_ID].any()


def test_a_label_ignored_at_the_window_start_is_not_censored_either(tmp_path, income_dataset):
    event_paths, _ = income_dataset
    persons = str(write_persons(tmp_path / "persons_static.parquet", statics=STATICS))
    data = prepared(tmp_path, (event_paths, persons), scheduled_events=[INCOME], static_fields=["GENDER"])
    # A window that does not start at birth: the first windowed event is a target with
    # an untrue wait from age 0, scheduled or not, and must stay out of both terms.
    sample = _sample(data, "b", max_seq_length=6, select="right")
    assert sample["input_ids"][1] == data.vocab.stoi["INCOME"]
    assert sample["labels"][0] == data.ignore_index and not sample["censored"][0]
    assert sample["censored"][1:].any()


def test_censored_positions_add_only_the_survival_term():
    logits = torch.tensor([[[0.0, math.log(2.0)], [math.log(3.0), 0.0], [0.0, 0.0]]])
    age = torch.tensor([[0, 10, 17]])
    targets = torch.tensor([[1, -100, 0]])
    targets_age = torch.tensor([[10, 17, 20]])
    pad_mask = torch.tensor([[True, False, True]])
    censored = torch.tensor([[False, True, False]])
    losses = chunked_cross_entropy_exp_waiting_time(logits, age, targets, targets_age, pad_mask, censored=censored)

    # Position 0: rates (1, 2), event 1 after 10 days. Position 2: rates (1, 1), event 0 after 3.
    # Position 1: rates (3, 1), and a scheduled event after 7 days: only `-total * dt`.
    ce = [-math.log(2 / 3), -math.log(1 / 2)]
    dt = [3 * 10 - math.log(3), 4 * 7, 2 * 3 - math.log(2)]
    # Averaged over all three positions in the likelihood, the censored one included.
    assert losses["loss_ce"].item() == pytest.approx(sum(ce) / 3)
    assert losses["loss_dt"].item() == pytest.approx(sum(dt) / 3)

    chunked = chunked_cross_entropy_exp_waiting_time(
        logits, age, targets, targets_age, pad_mask, chunk_size=1, censored=censored
    )
    assert all(torch.allclose(losses[k], chunked[k]) for k in losses)
    # Without `censored` the evidence that nothing happened for 7 days is simply lost.
    dropped = chunked_cross_entropy_exp_waiting_time(logits, age, targets, targets_age, pad_mask)
    assert dropped["loss_dt"].item() == pytest.approx((dt[0] + dt[2]) / 2)


def test_end_to_end_through_delphi(tmp_path, income_dataset):
    from litgpt.pretrain import _unpack_batch, forward_loss

    data = prepared(tmp_path, income_dataset, scheduled_events=[INCOME], max_seq_length=16)
    batch = next(iter(data.train_dataloader()))
    assert batch["censored"].any()
    config = Config(
        model_class_name="Delphi",
        block_size=16,
        vocab_size=data.vocab_size,
        padded_vocab_size=data.vocab_size,
        target_vocab_size=data.target_vocab_size,
        n_layer=1,
        n_head=2,
        n_embd=8,
        rotary_percentage=0.0,
    )
    model = Delphi(config)
    model.apply(model._init_weights)
    unpacked = _unpack_batch(batch, model.max_seq_length)
    losses = forward_loss(model, unpacked)
    assert all(torch.isfinite(value) for value in losses.values())
    assert torch.allclose(losses["loss"], losses["loss_ce"] + losses["loss_dt"])
    # The survival terms reach the loss, and the censored positions count towards its average.
    without = forward_loss(model, unpacked | {"censored": torch.zeros_like(unpacked["censored"])})
    n_predicted = unpacked["pad_mask"].sum()
    n_terms = (unpacked["pad_mask"] | unpacked["censored"]).sum()
    assert torch.allclose(losses["loss_ce"] * n_terms, without["loss_ce"] * n_predicted)
    assert not torch.allclose(losses["loss_dt"] * n_terms, without["loss_dt"] * n_predicted)
    losses["loss"].backward()


# ---- sampling ------------------------------------------------------------------------


def _model(log_rates, target_vocab_size=4, vocab_size=6):
    """A Delphi whose log rates are `log_rates` (per day) whatever the input."""
    config = Config(
        model_class_name="Delphi",
        block_size=32,
        vocab_size=vocab_size,
        padded_vocab_size=vocab_size,
        target_vocab_size=target_vocab_size,
        n_layer=1,
        n_head=2,
        n_embd=8,
        rotary_percentage=0.0,
        lm_head_bias=True,
    )
    model = Delphi(config)
    with torch.no_grad():
        model.lm_head.weight.zero_()
        model.lm_head.bias.copy_(torch.tensor(log_rates, dtype=torch.float32))
    return model


def test_scheduled_events_are_inserted_at_their_ages():
    # Sampled events are so rare that every scheduled one comes first.
    model = _model([-50.0, -50.0, -50.0, math.log(1e-6), 0.0, 0.0])
    idx, age = torch.tensor([[2, 3], [2, PAD_ID]]), torch.tensor([[0, 100], [0, 0]])
    scheduled_idx = torch.tensor([[4, 4, 4], [5, 4, PAD_ID]])
    scheduled_age = torch.tensor([[365, 730, 1096], [10, 20, 0]])
    new_idx, new_age = generate_trajectories(
        model,
        idx,
        age,
        max_new_tokens=4,
        max_age=float("inf"),
        scheduled_idx=scheduled_idx,
        scheduled_age=scheduled_age,
        generator=torch.Generator().manual_seed(0),
    )
    assert new_idx[0, 2:5].tolist() == [4, 4, 4] and new_age[0, 2:5].tolist() == [365, 730, 1096]
    assert new_idx[1, 1:3].tolist() == [5, 4] and new_age[1, 1:3].tolist() == [10, 20]
    # Once the schedule runs out, events are sampled again, from the model's own targets.
    assert new_idx[0, 5] == 3 and new_idx[1, 3] == 3


def test_scheduled_events_stop_at_termination():
    # Only event 2 is ever sampled, every ~100 days, and it terminates the trajectory.
    model = _model([-50.0, -50.0, math.log(1e-2), -50.0, 0.0, 0.0])
    rows = 256
    idx, age = torch.full((rows, 1), 3), torch.zeros(rows, 1, dtype=torch.int64)
    schedule = torch.tensor([50, 100, 150, 200, 250])
    new_idx, new_age = generate_trajectories(
        model,
        idx,
        age,
        max_new_tokens=8,
        max_age=float("inf"),
        termination_tokens=[2],
        scheduled_idx=torch.full((rows, 5), 4),
        scheduled_age=schedule.expand(rows, 5),
        generator=torch.Generator().manual_seed(0),
    )
    terminated_at = []
    for tokens, ages in zip(new_idx[:, 1:].tolist(), new_age[:, 1:].tolist()):
        end = tokens.index(2) if 2 in tokens else len(tokens)
        assert all(token == PAD_ID for token in tokens[end + 1 :])
        inserted = [a for t, a in zip(tokens[:end], ages[:end]) if t == 4]
        # In order, at their exact ages, none skipped, and none after the termination.
        assert inserted == schedule[: len(inserted)].tolist()
        if end < len(tokens):
            death = ages[end]
            assert all(a <= death for a in inserted)
            assert [a for a in schedule.tolist() if a < death] == [a for a in inserted if a < death]
            terminated_at.append(death)
    # Both orders occurred: some died before any scheduled event, some after several.
    assert min(terminated_at) < 50 and max(terminated_at) > 100


@pytest.mark.parametrize(
    "scheduled_idx, scheduled_age, match",
    [
        ([[3, 4]], [[200, 300]], "at least target_vocab_size"),
        ([[4, 4]], [[50, 300]], "into the past"),
        ([[4, 4]], [[300, 200]], "ascending"),
        ([[PAD_ID, 4]], [[0, 300]], "right-padded"),
        ([[4]], [[200, 300]], "equal shape"),
    ],
)
def test_bad_schedules_are_rejected(scheduled_idx, scheduled_age, match):
    model = _model([0.0] * 6)
    with pytest.raises(ValueError, match=match):
        generate_trajectories(
            model,
            torch.tensor([[2, 3]]),
            torch.tensor([[0, 100]]),
            max_new_tokens=2,
            scheduled_idx=torch.tensor(scheduled_idx),
            scheduled_age=torch.tensor(scheduled_age),
        )


def test_generate_cli_inserts_scheduled_events_by_rule(tmp_path, income_dataset):
    pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    from litgpt.generate import setup as generate

    from .test_generate_cli import _checkpoint

    checkpoint_dir, data = _checkpoint(
        tmp_path, income_dataset, config_kwargs=dict(lm_head_bias=True), scheduled_events=[INCOME]
    )
    # Predicted events about once every few years, so several January 1sts pass in between.
    state = torch.load(checkpoint_dir / "lit_model.pth")
    state["model"]["lm_head.weight"].zero_()
    state["model"]["lm_head.bias"].fill_(math.log(1 / 2000))
    torch.save(state, checkpoint_dir / "lit_model.pth")

    def check(out_path, **kwargs):
        generate(
            checkpoint_dir,
            out_path=out_path,
            max_new_tokens=8,
            max_age=60,
            num_samples=4,
            termination_events=["death"],
            **kwargs,
        )
        n_inserted = 0
        by_trajectory = {}
        for row in pq.read_table(out_path).to_pylist():
            by_trajectory.setdefault((row["ID"], row["SAMPLE"]), []).append(row)
        for rows in by_trajectory.values():
            prompt_income = [r["TIME"] for r in rows if not r["GENERATED"] and r["EVENT"] == "INCOME"]
            generated = [r for r in rows if r["GENERATED"]]
            income = [r["TIME"] for r in generated if r["EVENT"] == "INCOME"]
            # Every January 1st after the prompt, in sequence, until death or the end.
            assert all((t.month, t.day) == (1, 1) for t in income)
            years = [t.year for t in (prompt_income[-1:] + income)]
            assert years == list(range(years[0], years[0] + len(years)))
            events = [r["EVENT"] for r in generated]
            if "death" in events:
                assert "INCOME" not in events[events.index("death") :]
            n_inserted += len(income)
        assert n_inserted > 0

    check(tmp_path / "cached.parquet", split="all")

    event_paths, person_path = income_dataset
    check(tmp_path / "prompts.parquet", prompt_paths=event_paths, prompt_person_path=person_path)


def test_scheduled_events_parse_from_the_command_line(tmp_path, monkeypatch):
    import litgpt.pretrain as pretrain
    from litgpt.utils import CLI

    from .test_config_hub import CONFIG

    captured = {}
    monkeypatch.setattr(pretrain, "main", Mock(side_effect=lambda *a, **kw: captured.update(kw)))
    argv = [
        "pretrain",
        "--config",
        str(CONFIG),
        "--devices",
        "1",
        "--out_dir",
        str(tmp_path),
        "--data.init_args.scheduled_events",
        "[{event: INCOME, month: 1, day: 1, min_age: 18}]",
    ]
    with mock.patch("sys.argv", argv):
        CLI(pretrain.setup)
    assert captured["data"].scheduled_events == [ScheduledEvent("INCOME", month=1, day=1, min_age=18)]
