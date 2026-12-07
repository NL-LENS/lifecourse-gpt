# Copyright Netherlands eScience Center and Open Data Infrastructure for Social Science and Economic Innovations
# (ODISSEI). Licensed under the Apache License 2.0, see LICENSE file.
# Partially generated and refined with Claude Code (Opus 5.5).
"""`select="tile"`: every interval of every sequence in exactly one window per epoch."""

from functools import partial

import numpy as np
import pytest
import torch

from litgpt.config import Config
from litgpt.life_events.delphi.data import PAD_ID, DelphiDataset, DelphiLifeEvents, _tile, delphi_collate_fn
from litgpt.life_events.delphi.model import Delphi

from . import helpers
from .helpers import STATICS, write_parquet, write_persons

INCOME = {"event": "INCOME", "month": 1, "day": 1, "min_age": 18}

prepared = partial(helpers.prepared, cls=DelphiLifeEvents, no_event_mode="none", scheduled_events=[INCOME])


@pytest.fixture()
def long_dataset(tmp_path):
    """Sequences of 9 to 17 events: a yearly, scheduled `INCOME` and a few others."""
    pytest.importorskip("duckdb")
    rows = [("a", f"{year}-01-01", "INCOME") for year in range(2018, 2025)]
    rows += [("b", f"{year}-01-01", "INCOME") for year in range(2009, 2025)]
    rows += [("c", f"{year}-01-01", "INCOME") for year in range(2004, 2011)]
    rows += [("a", "2019-05-01", "job"), ("a", "2021-03-03", "move"), ("b", "2010-02-02", "job")]
    rows += [("c", "2008-08-08", "marriage"), ("c", "2010-06-01", "death")]
    events = write_parquet(tmp_path / "long.parquet", rows, notes_sql="{'a': 1}")
    return [str(events)], str(write_persons(tmp_path / "persons.parquet", statics=STATICS))


def _terms(samples):
    """Every loss term of `samples`, as sorted `(age, targets_age, label, censored)` rows."""
    batch = delphi_collate_fn(samples)
    keep = batch["pad_mask"] | batch["censored"]
    columns = (batch["age"], batch["targets_age"], batch["labels"], batch["censored"].long())
    return sorted(map(tuple, torch.stack([column[keep] for column in columns], 1).tolist()))


def _windows(store, person, max_seq_length, **kwargs):
    dataset = DelphiDataset(store, np.array([person]), max_seq_length, **kwargs)
    return [dataset[j] for j in range(len(dataset))]


@pytest.mark.parametrize("statics", [[], ["GENDER"]])
@pytest.mark.parametrize("no_event_mode", ["none", "regular", "random"])
def test_windows_hold_every_loss_term_exactly_once(tmp_path, long_dataset, no_event_mode, statics):
    data = prepared(tmp_path, long_dataset, static_fields=statics)
    store = data.train_dataset.store
    kwargs = dict(no_event_mode=no_event_mode, seed=7)
    split = []
    for person in range(len(store)):
        whole = _windows(store, person, -1, **kwargs)
        windows = _windows(store, person, 5, **kwargs)
        assert len(whole) == 1 and all(len(window["input_ids"]) <= 5 for window in windows)
        # The same no-event draw, cut up: nothing lost, nothing counted twice. Censored
        # survival terms and, with statics, the wait from birth to the first event included.
        assert _terms(windows) == _terms(whole)
        if statics:
            assert all(window["input_ids"][0] in data.vocab.static_ids for window in windows)
        split.append(len(windows) > 1)
    assert all(split), "fixture must be long enough to actually tile"


def test_windows_start_at_fixed_steps_from_a_random_offset(tmp_path, long_dataset):
    data = prepared(tmp_path, long_dataset)
    store = data.train_dataset.store
    b = int(np.flatnonzero(store.ids == "b")[0])
    ages = store.times[store.offsets[b] : store.offsets[b + 1]]
    dataset = DelphiDataset(store, np.array([b]), 5, no_event_mode="none")
    windows = [dataset[j] for j in range(len(dataset))]
    # 17 events, 16 intervals: `offset` of them, then windows of 5 until they run out.
    offset = int(dataset._offsets[0])
    lengths = [len(window["input_ids"]) for window in windows]
    assert lengths[0] == offset and all(length == 5 for length in lengths[1:-1])
    assert sum(lengths) == len(ages) - 1
    assert windows[0]["age"][0] == ages[0] and windows[-1]["targets_age"][-1] == ages[-1]
    for before, after in zip(windows, windows[1:]):
        assert before["targets_age"][-1] == after["age"][0]


def test_empty_windows_are_padding_and_add_nothing(tmp_path, long_dataset):
    data = prepared(tmp_path, long_dataset)
    store = data.train_dataset.store
    # Room for 100 random no-event tokens in windows of 2: most of them never come.
    kwargs = dict(no_event_mode="random", no_event_rate=1.0, seed=7)
    windows = _windows(store, 0, 2, **kwargs)
    empty = [window for window in windows if torch.equal(window["input_ids"], torch.tensor([PAD_ID]))]
    assert empty and len(empty) < len(windows)
    assert _terms(windows) == _terms(_windows(store, 0, -1, **kwargs))

    config = Config(
        model_class_name="Delphi",
        block_size=2,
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
    from litgpt.pretrain import _unpack_batch, forward_loss

    batch = _unpack_batch(delphi_collate_fn(windows, pad_to_length=2), model.max_seq_length)
    losses = forward_loss(model, batch)
    assert all(torch.isfinite(value) for value in losses.values())
    losses["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def _needed(length, width, offset):
    return 1 + -(-max(length - 1 - offset, 0) // (width - 1))


@pytest.mark.parametrize("width", range(2, 7))
def test_tile_partitions_the_intervals_without_looking_at_the_end(width):
    for offset in range(1, width):
        longest = [_tile(k, _needed(40, width, offset), 40, width, offset) for k in range(_needed(40, width, offset))]
        for length in range(1, 30):
            needed = _needed(length, width, offset)
            if needed > 1:
                with pytest.raises(RuntimeError, match="too few windows"):
                    _tile(needed - 2, needed - 1, length, width, offset)
            # Any more windows than needed are empty, and come last.
            for pieces in range(needed, needed + 3):
                windows = [_tile(k, pieces, length, width, offset) for k in range(pieces)]
                # Consecutive, sharing their boundary event, from the first event to the last.
                assert windows[0][0] == 0 and windows[-1][1] == length
                assert all(before[1] - 1 == after[0] for before, after in zip(windows, windows[1:]))
                assert all(stop - start <= width for start, stop in windows)
                assert windows[0][1] == min(offset + 1, length)
                sizes = [stop - start for start, stop in windows]
                if length > 1:
                    assert sizes[:needed] == [size for size in sizes if size > 1] and set(sizes[needed:]) <= {1}
                # Where a window starts does not depend on how long the sequence is.
                for k in range(needed):
                    assert windows[k][0] == longest[k][0]


def test_the_data_module_tiles_training_and_validation(tmp_path, long_dataset):
    tiled = prepared(tmp_path / "tile", long_dataset, max_seq_length=5)
    assert tiled.select == "tile"
    assert len(tiled.train_dataset) > len(tiled.train_dataset.indices)
    assert len(tiled.val_dataset) > len(tiled.val_dataset.indices)
    assert tiled.val_dataset.select == "tile"
    batches = list(tiled.train_dataloader())
    assert sum(len(batch["input_ids"]) for batch in batches) == len(tiled.train_dataset)

    legacy = prepared(tmp_path / "random", long_dataset, max_seq_length=5, select="random")
    assert len(legacy.train_dataset) == len(legacy.train_dataset.indices)


def test_unknown_select_is_rejected(tmp_path, long_dataset):
    store = prepared(tmp_path, long_dataset).train_dataset.store
    with pytest.raises(ValueError, match="select must be one of"):
        DelphiDataset(store, np.arange(len(store)), 5, select="middle")
