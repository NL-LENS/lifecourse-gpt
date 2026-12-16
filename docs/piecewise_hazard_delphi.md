# `PiecewiseHazardDelphi`: Piecewise-constant hazards with a calendar term

`PiecewiseHazardDelphi` is Delphi with a different model of *when* the next event happens. It
reads the same batches through the same network. Only its head and its time-to-event model
differ. Each event type gets a hazard that is piecewise constant over the days since the last
event, and can also follow a learned day-of-year profile. The model can therefore place an
event a fixed time after another, or on a fixed calendar date. Delphi's exponential waiting
time can do neither.

This page describes how the model is built, trained and sampled.

## At a glance

| | `Delphi` | `PiecewiseHazardDelphi` |
|---|---|---|
| Network, inputs, data module | Delphi's | The same |
| Head outputs | One log rate per vocabulary entry | One log hazard per event type and bin: `n_bins × target_vocab_size` |
| Hazard during a wait | Constant | Piecewise constant over the days since the last event, times an optional calendar profile |
| Time | Continuous | Whole days |
| `forward` returns | Logits | `HazardOutput(log_hazard, log_calendar)` |
| Loss | `chunked_constant_hazard_nll` | `chunked_piecewise_hazard_nll` |
| Sampling | Type from the softmax, wait from Exponential(total rate) | Day by inverting the cumulative hazard, then the type in proportion to that day's hazards |
| Config | `model_class_name: Delphi` | `model_class_name: PiecewiseHazardDelphi`, `hazard_bins`, `calendar_hazard_scale` |

```mermaid
flowchart LR
    batch["DelphiLifeEvents batch<br/>input_ids, age, birthdate, attn_mask"] --> net["Delphi's network<br/>(unchanged)"]
    net --> head["lm_head<br/>a: n_bins × K log hazards per position"]
    cal["CalendarHazard<br/>s: K × 366 log profile"]
    head --> out["HazardOutput"]
    cal --> out
    out --> loss["chunked_piecewise_hazard_nll<br/>(training)"]
    out --> sample["sample_piecewise<br/>(generate_trajectories)"]
```

## The hazard

On elapsed day $i \ge 1$ after a token on calendar day $t_0$, event type $k$ has the hazard

$$
\log h_{k,i} = a_{k,b(i)} + s_k\bigl(\mathrm{slot}(t_0 + i)\bigr),
$$

where:

- $a_{k,b}$ is the head's output for type $k$ and bin $b$ at the token. Like Delphi's rates,
  it depends on the whole history the token can see.
- $b(i)$ is the bin that holds day $i$.
- $s_k$ is type $k$'s calendar profile, and is $0$ with `calendar_hazard_scale: 0`.

Hazards are constant within a day, because the data's dates resolve nothing finer. The event
types are the first $K$ = `target_vocab_size` vocabulary entries. Static tokens and vocabulary
padding get no hazard, so they are never predicted and never sampled.

### Bins

`hazard_bins` lists the first day of every bin except the first, which starts on day 1. The last
bin is open-ended. `[8, 31]` gives the bins 1–7, 8–30 and 31 onwards, and `[]` a single bin.
The list must hold whole numbers that strictly increase, starting from 2 or later.

The `delphi-2m-piecewise` config uses 13 bins:

```yaml
hazard_bins: [8, 15, 31, 61, 92, 183, 274, 366, 731, 1096, 1827, 3653]
```

Those are weekly for the first two weeks, then the rest of the first month, the second and
third months, the remaining quarters of the first year, years 2 and 3, years 4–5 and 6–10,
and the rest after ten years.

`bin_bounds` (`hazard.py`) turns the list into the first and last day of each bin.

### Head

`lm_head` is `nn.Linear(n_embd, n_bins * K)` and replaces Delphi's vocabulary-sized head. Its
outputs are bin-major: entry `b * K + k` is $a_{k,b}$. The rest of the network is Delphi's,
including the age encoding, `calendar_encoding`, `time_rope`, token dropout, the tie mask and
the static tokens.

### Calendar term

With a positive `calendar_hazard_scale`, `CalendarHazard` (`hazard.py`) adds a learned table $s$ of shape
`(K, 366)`, one entry per event type and day-of-year slot.

- **Slots** count the days of a leap year: January 1st is 0, February 29th is 59, March 1st is
  60 and December 31st is 365. A date therefore has the same slot in every year, and common
  years skip slot 59. `civil_date` maps days since 1970-01-01 to `(year, slot)`.
- **Calendar days** are a person's birthdate plus an age. `DelphiLifeEvents` batches carry each
  person's `birthdate` in days since 1970-01-01, from `SequenceStore.time_offsets`.
- **Normalized:** $\operatorname{mean}_{\text{slots}}(e^{s_k}) = 1$. Without this, a constant
  could move freely between $a$ and $s$. With it, $e^{a_{k,b}}$ stays the average hazard per day
  in bin $b$.
- **Scaled** by `calendar_hazard_scale`, 100 in `delphi-2m-piecewise` (`CALENDAR_SCALE`): the
  profile is `calendar_hazard_scale * weight`, normalized. AdamW moves each parameter by about the
  learning rate per step, so an unscaled table would need thousands of steps to build the peak of a
  certain date. The factor amounts to a larger learning rate for this table alone. It assumes
  an Adam-type optimizer: with SGD the gradient grows by the same factor, so the step grows by
  its square, and `1` leaves the learning rate unchanged. The factor is part of the model, so changing it
  for a trained checkpoint changes its profiles. A factor of `0` would leave the profile flat
  whatever its weights, so `0`, the default, means no calendar term and no table at all.
- **Starts flat:** the weights are initialized to zero, so a fresh model's hazards are its
  head's alone.
- **Shared by all persons.** The head sets each person's level of hazard and the profile sets
  how that hazard is spread over the year: a proportional-hazards model with a seasonal
  covariate. The profile depends on the slot only, so it is the same in every year.

`calendar_hazard_scale` and `calendar_encoding` are independent of each other. The encoding is an
input feature: it tells the network the date of each *past* event. The calendar term puts
hazard on dates during the *coming* wait, which is what makes an event on a fixed date
possible. `delphi-2m-piecewise` uses only the calendar term.

### `forward`

`forward` returns `HazardOutput(log_hazard, log_calendar)`:

- `log_hazard` has shape `(B, T, n_bins * K)`. It is a list of chunks with
  `lm_head_chunk_size > 0`.
- `log_calendar` is the normalized profile $s$, shape `(K, 366)`, or `None` with
  `calendar_hazard_scale: 0`.

The profile leaves the model through `forward` instead of being read off the module by the loss.
Under FSDP, parameters are only whole during the forward pass.

## Training: the likelihood of the day

Write $h_i = \sum_k h_{k,i}$ for the total hazard on day $i$, and $H(n) = \sum_{i \le n} h_i$
for the cumulative hazard. The dates resolve whole days, so the likelihood of event $j$ on
elapsed day $\tau$ is the probability of that day:

$$
e^{-H(\tau - 1)}\,\bigl(1 - e^{-h_\tau}\bigr)\,\frac{h_{j,\tau}}{h_\tau}.
$$

`PiecewiseHazardDelphi.compute_loss` reports it in the same two parts as Delphi, and `loss` is
their unweighted sum, the negative log-likelihood:

- **`loss_ce`** $= -\log(h_{j,\tau} / h_\tau)$: which event.
- **`loss_dt`** $= H(\tau - 1) - \log(1 - e^{-h_\tau})$: when.

The continuous-time density with day-constant hazards would cap the probability of an event on
any single day at $1 - e^{-1} \approx 63\%$. That rules out exactly the certain dates the
calendar term is for. See Section 6.1 of `waiting_time_losses.md`.

`chunked_piecewise_hazard_nll` (`loss.py`) computes the likelihood as follows:

- **Waits** are `targets_age - age` in whole days, at least 1. Same-day events are tie-masked,
  as in Delphi. With the tie mask, the wait and the day it starts from are those of the last
  token the query can see (`last_visible_index`).
- **Precision and memory:** it runs in float32 whatever the training precision, because the
  hazard is summed over thousands of days. Positions are processed in chunks (`chunk_size`,
  default 128).
- **The cumulative hazard is in closed form**, so its cost depends on neither the length of the
  wait nor the width of a bin. Without the calendar term, a bin contributes $e^{a_{k,b}}$ times
  its number of days. With it, $e^{a_{k,b}}$ multiplies the sum of $e^{s_k}$ over the bin's
  calendar days. Each whole year adds the sum over a year's 366 or 365 slots, and the part years
  at either end come from prefix sums over the slots (`calendar_exposure`, `_bin_totals`). No
  range of dates needs to be precomputed.
- **Numerics:** $\log(1 - e^{-h})$ goes through `log1mexp_exp`, which is accurate with finite
  gradients for tiny and huge $h$ alike. Empty bins are masked by adding $-\infty$ to $a$, so a
  large $a$ cannot produce `inf * 0`, or a NaN gradient.

With a single bin and no calendar term, this is Delphi's model grouped to days. It is not
Delphi's loss. The loss values of the two models are not comparable, because one is discrete
and the other continuous.

## Sampling

`generate_trajectories` (`generate.py`), and with it `litgpt generate`, samples each next event
with `sample_piecewise` (`hazard.py`):

1. Draw $E \sim \mathrm{Exponential}(1)$.
2. Find the bin in which $H$ first reaches $E$, from the totals of whole bins.
3. Find the day $n$ within that bin by a binary search over its days. The search takes a fixed
   number of steps, the bit length of `max_wait`, so that no step waits on the device. With a
   calendar term, the types' profiles are first combined into one total profile per row, so the
   search does no extra work per type.
4. Draw the type with probability $h_{k,n} / h_n$.

Then $P(n) = e^{-H(n-1)} - e^{-H(n)}$, and the pair (day, type) follows the training likelihood
exactly.

- **Waits are whole days**, at least 1, so sampled ages are exact.
- **`max_wait`** (default 80 × 365.25 days, rounded down to whole days) caps a wait. If $H$ has
  not reached $E$ by then, the event falls on day `max_wait`.
- **Birthdates:** each wait starts on the calendar day of the last event, birthdate plus age.
  With a calendar term, `generate_trajectories` raises an error without `birthdate`.
  `litgpt generate` passes it from the cache.
- **`ignore_tokens` and `no_repeat`** block a type in every bin.
- **`t_min`** does not apply.

The KV cache and prompt handling are Delphi's.

## Configuration

`config_hub/pretrain/delphi-2m-piecewise.yaml` is `delphi-2m.yaml` with this time-to-event
model:

```yaml
model_config:
  model_class_name: PiecewiseHazardDelphi
  hazard_bins: [8, 15, 31, 61, 92, 183, 274, 366, 731, 1096, 1827, 3653]
  calendar_hazard_scale: 100.0
  t_min: 0.0
```

```bash
litgpt pretrain --config config_hub/pretrain/delphi-2m-piecewise.yaml
litgpt generate out/pretrain/delphi-2m-piecewise/final --cutoff_age 50 --max_new_tokens 40
```

| Option | Default | Meaning |
|---|---|---|
| `model_class_name` | | `PiecewiseHazardDelphi` selects this model |
| `hazard_bins` | `None` | First day of every bin but the first. Required here, and `Delphi` refuses it |
| `calendar_hazard_scale` | `0.0` | A positive value adds the learned day-of-year profile, with this learning rate multiplier for it under Adam-type optimizers; `0` adds none. `Delphi` refuses anything but `0` |
| `t_min` | `0.0` | Must stay 0: the likelihood is over whole days and needs no floor |

Every other `Delphi` option works unchanged. The model and `litgpt pretrain` refuse the
following:

- **`PiecewiseHazardDelphi` without valid `hazard_bins`**, with `t_min > 0`, or with
  a `calendar_hazard_scale` that is negative or not finite.
- **`Delphi` with `hazard_bins` or a nonzero `calendar_hazard_scale`.** A checkpoint's
  `model_class_name` therefore always says which time-to-event model it was trained under.
- **`--train.tie_embeddings true`.** Tying shares row $i$ of the head with token $i$'s
  embedding, but this head's rows are pairs of bin and event type.

`--model_config.*` replaces the named config wholesale, so pass
`--model_config.model_class_name PiecewiseHazardDelphi` with it. `litgpt pretrain` accepts
`DelphiLifeEvents` for `Delphi` and its subclasses, and `litgpt generate` loads any subclass of
`Delphi`.

### Choosing bins

- **Cost:** every bin adds `K` outputs to the head.
- **Within a bin, the hazard changes only with the calendar term.** Make the bins fine where the
  hazard changes quickly with the time since the last event, and coarse where it does not.

## Limitations

- **No censoring at the end of observation.** As with Delphi's loss, a sequence ends at its last
  event. A final censored interval would need an observation end date in the data module.
- **One seasonal shape per event type,** shared by all persons and the same in every year. The
  history only scales it.
- **Day resolution.** Events on the same day are tie-masked, as in Delphi.
