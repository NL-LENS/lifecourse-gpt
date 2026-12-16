# Life event sequence modelling

This repository is a fork from [Lightning-AI/litgpt](https://github.com/Lightning-AI/litgpt) that adds GPT-style
sequence models for life-course event data.

## Input data

The input data for training the model comes from a "silver" data layer (Databricks terminology; see https://github.com/NL-LENS/data-pipeline).
The life events will come from different life event dataset files in Parquet format. The schema of these datasets will always be the same:

```
ID | TIME       | EVENT       | NOTES
------------------------------------------------
0  | 2026-01-01 | EVENT_LABEL | {str: Any} 
1  | 2026-01-01 | EVENT_LABEL | {str: Any} 
.. | ...        | ...         | ... 
```

The `ID` column corresponds to the ID of a person to which the sequence belongs. The `TIME` column contains the event time stamp in ISO data format standard (daily resolution). The `EVENT` column contains the labels of the different events. The `NOTES` column contains event attributes (ignored for now).

Time-invariate person attributes are stored in a separate dataset (also in Parquet format).

## Quickstart

From the repository root, install the project dependencies and activate the virtual
environment. Include the `extra` dependencies for Parquet processing and training logging:

```bash
uv sync --extra extra
source .venv/bin/activate
```

To also install the testing dependencies, use `uv sync --extra extra --extra test`.

Next, create dummy silver layer event datasets in the expected format to try out the pipeline end-to-end:

```bash
litgpt dummy_data --out_dir data/dummy_life_events
```

It writes two event datasets with deliberately different `NOTES` schemas
(`work_education.parquet`, `civil_registry.parquet`) and a `persons.parquet` with
`BIRTHDATE`. By default, they contain 2000 invented people, ~27k events, 13 event types. You can pass `--n_persons` to create
larger datasets. It is made up, so nothing trained on it means anything.

Then pretrain Delphi on it:

```bash
litgpt pretrain --config config_hub/pretrain/delphi-2m.yaml
```

The first run preprocesses the Parquet files into `data/dummy_life_events/cache` and
prints what it kept. Later runs reuse that cache, so the cache should be deleted after changing
the source data. Training reports `loss` as the sum of `loss_ce` (which event) and
`loss_dt` (time difference between events), and writes checkpoints to `out/pretrain/delphi-2m`.

To only build the cache, without training, add `--prepare_data_only`:

```bash
litgpt pretrain --config config_hub/pretrain/delphi-2m.yaml --prepare_data_only true
```

It reads the data settings from the same config, prints the summary and exits before any
model, logger, run directory or device is touched. This can run anywhere, including on a
machine with no GPU. The training run afterwards finds the cache and skips the rebuild.
Preparation is worth separating when it is slow, when it belongs on a different machine
than training, or when several runs should share one cache.

To train on real data, `data.init_args.event_paths` and `person_path` should point to 
Parquet files (a directory or a glob works too). The model's `vocab_size`, `padded_vocab_size`
and `target_vocab_size` are read from the cache, so they never need to be set in the config.

Static person-level attributes such as gender or migration background are columns of the
person dataset, named in `data.init_args.static_fields` (e.g. `--data.init_args.static_fields '[GENDER]'`).
Each value becomes a token `GENDER=F`, and a missing value becomes `GENDER=<unknown>`. These tokens
come last in the vocabulary, so they count towards `vocab_size`. As in Delphi, they open every
sequence at age 0 and are only read by the model: they survive windowing, are never prediction
targets and are shuffled in training (`shuffle_statics`). The model's `target_vocab_size` is the
vocabulary without the static tokens: only those logits count as event rates, in the loss and when
sampling, so static tokens never add to the total event rate and `litgpt generate` never samples them.

Events that have to be predicted can still be regular in time. Delphi's model gives each event
type one constant rate until the next event, so it cannot express "about a year after the last
one", let alone "on January 1st". `PiecewiseHazardDelphi` can (see
`docs/waiting_time_losses.md`). It reads the same data as Delphi through the same network, but
replaces Delphi's time-to-event model, so it is a model of its own rather than a Delphi option:

```bash
litgpt pretrain --config config_hub/pretrain/delphi-2m-piecewise.yaml
```

Its `hazard_bins` make each rate piecewise constant over the days since the last event, in bins
that start on day 1 and on each day listed. With a positive `calendar_hazard_scale`, as in that
config, each event type's rate is also multiplied by a learned day-of-year profile, which needs each person's
birthdate to place ages on the calendar: the batches carry it, and `litgpt generate` passes it on.
The likelihood is that of the day an event falls on, and `litgpt generate` samples whole days from
it. `Delphi` refuses both options, so a checkpoint's `model_class_name` always says which
time-to-event model it was trained under.

A sequence longer than the context (`max_seq_length` events, less the static tokens) is cut into
windows, each a training item of its own (`data.init_args.select: tile`, the default). Consecutive
windows share one event, which is the last target of one window and the first input of the next.
Every epoch then holds every interval of every sequence exactly once. Each person's first window
holds a random number of intervals, from 1 to the context length, and every later window a full
context. So where a window starts never depends on where its sequence ends. For example, with a
context of 6 and a sequence of 9 events `e0` to `e8`, the first window might hold 2 intervals:

```
e0 e1 e2
      e2 e3 e4 e5 e6 e7 e8
```

or 5:

```
e0 e1 e2 e3 e4 e5
               e5 e6 e7 e8
```

Each of the 6 lengths is equally likely. This makes many windows short, and even a sequence that
fits is usually cut. That does not bias the model. It cannot see that its window is short, because
attention is causal and the cut never depends on what follows it. Short windows do cost padding
and context, and slightly change the weight of each target in the loss.

Validation is always tiled. Delphi's own `select: random`, one random window per person, is still
available but biased: a window always ends before its sequence does, so the model learns that the
first positions of a context are never followed by the end of a sequence.

To sample trajectories from a trained checkpoint:

```bash
litgpt generate out/pretrain/delphi-2m/final --cutoff_age 50 --num_samples 10 --termination_events '[death]'
```

It conditions each held-out person (`--split val`, the default) on what they experienced
up to age 50 and simulates the rest of their life course. The model, the vocabulary and
the persons all come from the checkpoint directory and the cache its config points at.
To simulate other people, pass their silver-layer datasets as `--prompt_paths '[...]'`
and `--prompt_person_path`, which get encoded with the checkpoint's vocabulary. The result,
`out/generate/trajectories.parquet` by default, has the silver-layer columns
`ID | TIME | EVENT`, plus `SAMPLE` and `GENERATED` (prompt or sampled). `<no_event>` rows
are kept, so filter them out before feeding the file back into the data pipeline.
`litgpt generate --help` lists all options.

Or, from Python:

```python
import torch
from litgpt import Config
from litgpt.life_events.data import EventVocab
from litgpt.life_events.delphi import generate_trajectories
from litgpt.life_events.delphi.data import SPECIALS
from litgpt.model import model_class

out = "out/pretrain/delphi-2m/final"
config = Config.from_file(f"{out}/model_config.yaml")
model = model_class(config)(config)  # -> Delphi, per `model_class_name`
model.load_state_dict(torch.load(f"{out}/lit_model.pth", weights_only=False)["model"])

# The cache holds the vocabulary the checkpoint was trained with.
vocab = EventVocab.load("data/dummy_life_events/cache/vocab.json", SPECIALS)
idx = torch.tensor([vocab.encode(["birth", "school_start"])])
age = torch.tensor([[0, 2200]])  # in days, as the model was trained
events, ages = generate_trajectories(
    model, idx, age, max_new_tokens=10, termination_tokens=vocab.encode(["death"]),
    # Only read by a model with `calendar_encoding`: days since 1970-01-01, one per row.
    birthdate=torch.tensor([10957]),  # 2000-01-01
    # `<no_event>` is a real outcome the model was trained on, so it gets sampled too.
    # Add it here to draw only actual events: ignore_tokens=(vocab.pad_id, 1).
)
for event, days in zip(vocab.decode(events[0].tolist()), ages[0].tolist()):
    print(f"{days / 365.25:6.1f} years  {event}")
```

## Code layout

All life-event related code lives in `litgpt/life_events/`. The module is split into a model-agnostic data layer and one package per architecture:

```
litgpt/life_events/
  data/                  # knows nothing about any model
    source.py            # silver layer -> cache (DuckDB): merge, time axis, filters, NOTES fields
    store.py             # SequenceStore: memory-mapped tokens, times and note features per individual
    vocab.py             # EventVocab with architecture-defined special tokens
    datamodule.py        # LifeEventsDataModule: prepare_data / split by individual / dataloaders
  delphi/                # everything specific to Delphi
    data.py              # DelphiLifeEvents: <no_event> insertion, windowing, shift, tie-mask collate
    model.py             # Delphi(GPT): age encoding + token dropout, optional calendar encoding + time RoPE
                         # PiecewiseHazardDelphi(Delphi): piecewise-constant hazards instead
    mask.py              # build_tie_mask, last_visible_index
    loss.py              # competing-risks likelihoods (loss_ce + loss_dt)
    hazard.py            # piecewise-constant hazards, the calendar term and their sampler
    generate.py          # generate_trajectories
```

`litgpt/generate.py` wires `generate_trajectories` into the `litgpt generate` command.

Training: `litgpt pretrain delphi-2m --data DelphiLifeEvents --data.event_paths '[...]' --data.person_path ...`. The `delphi-2m` config sets `model_class_name: Delphi`, which is how `litgpt.pretrain` picks the model class and its loss; `delphi-2m-piecewise` sets `PiecewiseHazardDelphi`. Note that `--model_config.*` replaces the named config entirely, so when using it also pass `--model_config.model_class_name Delphi` (or `PiecewiseHazardDelphi`). `pretrain` refuses to pair `DelphiLifeEvents` with a model class other than `Delphi` or a subclass of it.

### Adding an architecture

1. Subclass `litgpt.model.GPT`. Override `embed(idx, **inputs)` to change the input embedding, `rope(T, input_pos, **inputs)` to rotate queries and keys by something other than the token index, and the static methods `model_inputs(batch)`, `compute_loss(logits, batch, config)` and `example_batch(...)` to define what the model reads from a batch and which loss it trains under.
2. Register it in `litgpt.model._MODEL_CLASSES`, or set `model_class_name` to its dotted import path.
3. Subclass `LifeEventsDataModule`: set `specials` (reserved tokens, padding first) and implement `make_dataset(store, indices, train)` and `collate_fn()`. Batches are dicts of `(B, T)` tensors (and `(B, 1, T, T)` masks). They must already be shifted, with the targets under `labels`.
4. If the model only works on one time axis, restrict `time_origins` (Delphi sets `("birth",)`); the base class rejects any other.

### Data module options

Every field of the data module is settable from the CLI as `--data.<field>` or under
`data.init_args` in a YAML config. `litgpt pretrain --data DelphiLifeEvents --print_config`
lists them all with their defaults (`--data.help DelphiLifeEvents` shows descriptions, but
only for the fields a subclass declares itself, not the inherited ones).

When the event datasets exceed the available memory resources, settings that control DuckDB, which does the
merging, joining and sorting in `prepare_data`, can be tuned as follows:

| Field | Default | What it does |
| --- | --- | --- |
| `duckdb_threads` | all cores | Threads for the cache build. Lower it to leave room for other work. |
| `duckdb_memory_limit` | ~80% of RAM | e.g. `8GB`. **Should be paired with a temp directory**. |
| `duckdb_temp_directory` | none | Where DuckDB spills to disk, which is what lets the sort and the join exceed the memory limit. |

For example:

```bash
litgpt pretrain --config config_hub/pretrain/delphi-2m.yaml --prepare_data_only true \
  --data.duckdb_threads 8 --data.duckdb_memory_limit 8GB --data.duckdb_temp_directory /scratch/duckdb
```

### The time axis

The cache gives every event an integer time coordinate in whole days, but *what it is measured from* differs between model architectures, set by `time_origin`:

| `time_origin` | `store.times` holds | needs `person_path` |
| --- | --- | --- |
| `birth` (default) | age in days | yes, for `BIRTHDATE` |
| `epoch` | days since 1970-01-01 | no |
| an ISO date, e.g. `2000-01-01` | days since that date | no |

Without a person dataset the individuals are simply whoever appears in the events. `min_time` drops events before a given coordinate; it defaults to `0` for `birth` (dropping events dated before birth) and to `None` otherwise, where a negative number just means earlier than the reference date.

A dataset should read `store.time_origin` rather than assume one because the numbers look the same on any axis. Delphi accepts only `birth`, because its `<no_event>` tokens are drawn over a 100-year lifetime and `AgeEncoding` encodes age since birth.

**Models that need more than one axis** (say age *and* calendar time) do not need a second cache, and nothing is stored twice. Every origin is a date, so the axes differ by one constant per individual, which the cache keeps in `time_offsets`:

```python
sequence = store.sequence(i)
age = sequence["times"]                             # the stored axis
calendar = store.times_from(i, age, "epoch")        # days since 1970-01-01
since_2000 = store.times_from(i, age, "2000-01-01")
```

Build such a cache with `time_origin="birth"`: that is the only origin that records each individual's birthdate, so it is the only one from which every other axis is reachable. The dataset then puts both arrays in the batch under whatever names its model reads. Delphi's calendar encoding, below, works like this: its batches carry each person's `birthdate` (their time offset), and the model dates every token at `birthdate + age`.

### Calendar time and the time between events

Delphi only encodes each event's age. Two optional extensions give the model more temporal information:

```yaml
model_config:
  # The calendar date of each event: the time of year, for events that recur
  # annually (the school year, tax returns), and the year itself, for period effects.
  calendar_encoding: true
  calendar_harmonics: 12     # harmonics of the yearly cycle: ~2-week resolution
  # Attention that depends on the time between two events, e.g. "8 years since
  # school_start", by rotating queries and keys by age instead of by index.
  time_rope: true
  rotary_percentage: 1.0     # share of each head's dimensions to rotate; must give an even number
  time_rope_min_period: 0.25 # years: the fastest rotation
  time_rope_max_period: 200.0
```

- **`calendar_encoding`** adds a second sinusoidal encoding to the input embedding, next to the age encoding. This encoding stacks two temporal effects: Seasonal effects captured by the number of `calendar_harmonics` harmonics of the year and absolute time effects by sinusoids of the calendar year at the age encoding's frequencies. The static tokens are dated at birth, so they also tell the model the person's birth cohort and birth season. Generation needs the birthdates (`generate_trajectories(..., birthdate=...)`) which `litgpt generate` passes.
- **`time_rope`** is RoPE with the age in place of the token index. The attention score between two events then depends exactly on the time between them. The absolute age stays in the embedding. The periods are spaced geometrically between the minimum and the maximum. Keep the maximum at about twice the longest interval to tell apart, because a rotation starts coming back after half a period. It adds no weights, and like index RoPE it keeps KV-cached sampling exact.

### Using NOTES attributes (**experimental; will likely be changed soon**)

`NOTES` is not read unless requested. `notes_fields` maps a attribute name to the field to extract:

```yaml
data:
  class_path: DelphiLifeEvents
  init_args:
    notes_fields:
      income: {field: income, dtype: DOUBLE, fill: 0.0}
```

It works whether `NOTES` is stored as a struct, a map or a JSON string. Each dataset is read against its own schema. An event whose dataset lacks the field, or whose value is null, gets `fill`. Only numeric types are supported for now. Every note field is added as another sequence parallel to the event token and age/time sequences to the model input. Thus, if a note field occurs only for rare events, its sequence will be dominated by its `fill` value. This is only feasible for a few note fields and not memory efficient. For example, dataset 1 has the following silver layer layout:

```
ID | TIME       | EVENT       | NOTES
------------------------------------------------
0  | 2026-01-01 | tax_declaration | {taxable_income: 15.000} 
0  | 2027-01-01 | tax_declaration | {taxable_income: 16.000} 
.. | ...        | ...         | ... 
```

Another dataset 2 has a different layout:

```
ID | TIME       | EVENT       | NOTES
------------------------------------------------
0  | 2026-02-15 | address_change | {new_address: Amsterdam}
0  | 2028-02-15 | address_change | {new_address: Rotterdam}
.. | ...        | ...         | ... 
```

The joined dataset with `fill=0.0` for `taxable_income` will then look like:

```
event: tax_declaration, address_change, tax_declaration, address_change
taxable_income: 15.000, 0.0, 16.000, 0.0

```

The values are cached as `note_<name>.npy` and appear in batches as `note_<name>`, aligned with `input_ids`. Delphi ignores them; a new architecture can consume them in its `embed`.

The current implementation is not very efficient and will be changed soon.

## Testing

Run tests from the repository root. The `--extra test` option includes the testing
dependencies declared in `pyproject.toml`; `uv run` prepares and uses the project's
virtual environment automatically.

During development, run the tests relevant to your changes. For example, after
changing data preprocessing:

```bash
uv run --extra test pytest tests/life_events/test_source.py -q
```

Before opening a pull request or merging changes, run the full suite:

```bash
uv run --extra test pytest tests/ -q
```

Replace `-q` with `-v` to see individual test names and results.

## Generative AI usage

The code has been partially generated and refined with Claude Code (Opus 5). The authors have manually checked and
validated the code for correctness.
