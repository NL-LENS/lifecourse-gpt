# Modelling *what* and *when* for seasonal life events

Alternatives to Delphi's exponential waiting-time likelihood.

## Summary

Delphi models the time to the next event as exponential, with a rate that stays constant
until the next token. Such a model cannot reproduce an event that recurs on a fixed
calendar date, however well it is trained and whatever time embeddings it is given. Dense
no-event tokens help, at a large cost in tokens, but even in the best case about 27% of
years still miss the date. An absolute (calendar) time embedding tells the model where the
date is, but does not let it express "exactly then".

This note explains why, lists statistically grounded likelihoods that can represent such
regularities, and recommends one: **a competing-risks model whose hazards are piecewise
constant over time since the last event and are multiplied by an explicit calendar term**.
Delphi's model, grouped to days, is the special case with a single bin and no calendar term.
This repository implements it (Section 6.1). In the experiment of Section 6.2, every
predicted `INCOME` fell on January 1st, once a year. Without the calendar term, the model
places each `INCOME` about one year after the last, but it drifts off the date.

Hard-coding the dates of such events, instead of predicting them, was tried and dropped
(Section 6.3). In registry data, whether such an event happens usually depends on other
events, and the calendar term models that while placing the date just as exactly.

Training Delphi itself on dummy data with deaths (Section 8) uncovered a bias in its
random training windows, which nearly stopped the model from generating deaths. Tiling the
sequences into windows whose placement does not depend on where a sequence ends removes it
(Section 9).

## 1. The problem

`scripts/dummy_income.py` writes a silver layer with a single event type, `INCOME`. For each
of 5 million persons, it falls on every January 1st from the first one on or after the
person's 18th birthday through 2026-01-01. Every gap is exactly one calendar year (365 or
366 days). The goal is a model whose sampled trajectories have about one `INCOME` at the
start of each year.

Delphi's loss (`chunked_constant_hazard_nll` in
`litgpt/life_events/delphi/loss.py`) reads the model's logits as log rates
$\log\lambda_k$. For the next event $j$ after a wait $\tau$, with
$\Lambda = \sum_k \lambda_k$, the log-likelihood is

$$
\log\lambda_j - \Lambda\tau
= \underbrace{\log\frac{\lambda_j}{\Lambda}}_{-\,\texttt{loss\_ce}}
+ \underbrace{\log\Lambda - \Lambda\tau}_{-\,\texttt{loss\_dt}} .
$$

`generate_trajectories` (`litgpt/life_events/delphi/generate.py`) samples from the same
model: the event type from $\mathrm{softmax}(\log\lambda)$ and the wait from
$\mathrm{Exponential}(\Lambda)$, independently of each other.

## 2. Why Delphi cannot reproduce a fixed date

### 2.1 Event tokens only

An exponential wait has its mode at zero and a standard deviation equal to its mean, so it
cannot express "in exactly 365 days". Take an oracle model that knows the next `INCOME` is
due in exactly $D = 365$ days. Its best constant rate is still $1/D$. The sampled
trajectories are then essentially a Poisson process with one event per year on average.
After an `INCOME`, 37% of calendar years get none, 37% get one and 26% get two or more. At
most 3% of sampled `INCOME` events land within ±15 days of the right date
($\max_\lambda\, e^{-350\lambda} - e^{-380\lambda}$).

### 2.2 With no-event tokens

Each token lets the model set a new rate, so with no-event tokens the hazard becomes
piecewise constant between tokens. Suppose the no-event tokens are random, roughly a
Poisson process with rate $\nu$, and the oracle knows the number of days $r$ left until the
next January 1st. The maximum-likelihood rates at a token are then

$$
\lambda_{\text{no-event}} = \nu, \qquad
\lambda_{\text{INCOME}} = \frac{\nu}{e^{\nu r} - 1}.
$$

The appendix simulates sampling from this oracle, starting just after an `INCOME` on
January 1st and running until the next `INCOME`:

| Setup | Tokens per year | Within ±3 days | Within ±15 days | More than 15 days early | Past Jan 1 without `INCOME` |
|---|---|---|---|---|---|
| `INCOME` only | 1 | 0.6% | 3.0% | 61.8% | 35% (more than 15 days late) |
| No-event about monthly | 12 | 12.4% | 36.7% | 32.2% | 26.7% |
| No-event about weekly | 52 | 33.8% | 66.8% | 5.9% | 27.0% |
| No-event about daily | 365 | 70.7% | 73.3% | 0.0% | 26.7% |

These are upper bounds: a trained model only has to approximate the oracle. Four further
points matter in practice:

- **About 27% of years run past January 1st without an `INCOME`, however dense the
  no-event tokens.** In the last interval before the date, the maximum-likelihood hazard is
  about $1/r$, which overshoots with a fixed probability. The model then faces a state it
  never saw in training: more than a year since the last `INCOME`. Whether it fires late,
  skips a year or fires twice depends on how it extrapolates.
- **The no-event tokens must be random (`no_event_mode: random`).** During generation,
  no-event tokens are sampled like any other event, so their times are exponential too. A
  model trained on a regular grid learns a clock that sampling cannot reproduce, and the
  sampled trajectories drift off the grid into inputs it never saw.
- **Dense no-event tokens are expensive.** With weekly tokens, a `block_size` of 48 covers
  less than a year, so the window often lacks the previous `INCOME`. Since no-event tokens
  start at age 0, every person also contributes about 18 years of childhood made of
  no-event tokens only.
- **`age_unit: years` is too coarse.** The fastest sinusoid of the age encoding has a
  period of $2\pi$ units, so with years the model can barely tell December 20 from
  January 1. Use `days` or `weeks`.

### 2.3 With an absolute (calendar) time embedding

A calendar time embedding is worth adding for this data:

- **It locates the date.** Without it, the model can only find January 1st from the ages of
  earlier `INCOME` events in the window. That fails for the first `INCOME`: whether it
  comes at age 18 or 19 depends on the birthday. It also fails whenever the previous
  `INCOME` falls outside the window.
- **It stops drift during generation.** Without an anchor, an `INCOME` sampled 10 days early
  shifts where the model places January 1st in every following year, so errors accumulate.
  The calendar corrects this every year.
- **It is cheap to add.** The cache stores each person's birthdate as an offset from the
  epoch (`SequenceStore.time_offsets`), so the calendar date is age plus offset, in
  training and in sampling alike. A sine/cosine pair with a period of exactly one year
  gives the model the days until January 1st directly.

It does not change the shape of the exponential distribution, though. It brings a trained
model closer to the limits in the table above but does not raise them.

## 3. Two kinds of regularity

The right choice of likelihood depends on which regularity matters:

- **Elapsed-time regularity**, such as "about 365 days after the last `INCOME`". A model of
  the gap since the last event can capture this directly.
- **Calendar regularity**, such as "on January 1st". The hazard must depend on the calendar
  date of the candidate time $t$, not only on the date of the last event. A gap model can
  reach this only indirectly, by conditioning its parameters on the date of the last event.
  That works for a single event type. It cannot place `INCOME` on January 1st and, say,
  school start on September 1st with one unimodal gap distribution.

In the dummy data the two mostly coincide. They differ for the first `INCOME` after the 18th
birthday, which only the calendar view can place, and for 365- versus 366-day years.

## 4. Alternatives

### 4.1 Competing risks with hazards that vary between events

Each event type $k$ has a hazard $\lambda_k(\tau)$ that may vary with the time $\tau$ since
the last token, with cumulative hazard $\Lambda_k(\tau) = \int_0^\tau \lambda_k(s)\,ds$.
Observing event $j$ after a wait $\tau$ has log-likelihood

$$
\log\lambda_j(\tau) - \sum_k \Lambda_k(\tau),
$$

and a right-censored interval of length $\tau_c$ at the end of observation contributes
$-\sum_k \Lambda_k(\tau_c)$. To sample, invert the total cumulative hazard
$\sum_k\Lambda_k$ at an $\mathrm{Exponential}(1)$ draw, then pick the type with probability
proportional to $\lambda_k(\tau)$ at that time. The type now depends on the time, which a
model of several seasonal events needs. Delphi is the special case of constant
$\lambda_k$.

- **One parametric hazard per type** (Weibull, log-logistic, log-normal, Gompertz). The
  network outputs each type's parameters, and the cumulative hazards have closed forms.
  Sampling stays exact through latent failure times (Crowder, 2001): draw one time per
  type and keep the earliest, as the original Delphi already does with exponentials. A
  Weibull with shape 100 and scale of about 367 days gives gaps of 365 ± 5 days (one
  standard deviation). Limits: it only sees elapsed time, and each type gets a single peak.
- **Piecewise-constant hazards over bins of elapsed time.** This is the piecewise
  exponential model, whose likelihood is that of a Poisson regression (Holford, 1980;
  Laird & Olivier, 1981). PC-Hazard (Kvamme & Borgan, 2021) is its neural form. The head
  outputs one log-hazard per event type per bin. Dense no-event tokens approximate exactly
  this, while here it comes from a single output and is fitted exactly. The bins can be
  aligned to calendar dates.
- **Continuous neural intensities**: the Neural Hawkes Process (Mei & Eisner, 2017), the
  Transformer Hawkes Process (Zuo et al., 2020) and AttNHP (Yang et al., 2022). Here
  $\lambda_k(t) = \mathrm{softplus}(f(\text{history}, t - t_{\text{last}}, \text{calendar}(t)))$.
  This is the most flexible option, and calendar seasonality enters directly as Fourier
  features of $t$. The cost: the integral of $\lambda$ needs Monte Carlo, sampling needs
  thinning (Ogata, 1981), and training is slower and less stable. FullyNN (Omi et al.,
  2019) avoids the integral by modelling the cumulative hazard with a monotone network.

### 4.2 Intensity-free: the waiting-time density directly

- **Log-normal mixture** (LogNormMix; Shchur, Biloš & Günnemann, 2020). The head outputs
  mixture weights, locations and scales. The likelihood, the survival function (for
  censoring) and sampling all have closed forms, and sharp components fit "365 ± 1 days"
  well. Normalizing flows (Shchur, Gao et al., 2020) are a heavier alternative.
- **Couple the event type and the time.** Delphi treats which event happens and when it
  happens as independent given the history. That only holds for constant hazards. Use
  $p(\tau \mid H)\,p(k \mid \tau, H)$, feeding the wait into the type softmax, or
  $p(k \mid H)\,p(\tau \mid k, H)$, with one mixture per type.
- These models capture elapsed time naturally, and calendar time only through conditioning
  on the date of the last event.

### 4.3 Discrete time: probability mass on days

The timestamps are dates, so a distribution over days is the exact likelihood. Delphi
treats the dates as continuous and floors waits at one day.

- **Discrete-time competing-risks hazards**: discrete-time survival analysis
  (Allison, 1982), and the logistic hazard of Gensheimer & Narasimhan (2019) and
  Kvamme & Borgan (2021). Each bin has a softmax over every event type plus "nothing", and
  censoring is the product of the "nothing" terms.
- **A joint distribution over (type, bin)**: DeepHit (Lee et al., 2018).
- **Keeping the number of outputs down.** One bin per day over several years means
  thousands of outputs. Either use calendar-aligned bins, fine where events concentrate and
  coarse elsewhere, or split the date into (years ahead) × (day of year), which makes
  January 1st a single class.

### 4.4 An explicit calendar term in the hazard

$$
\log\lambda_k(t) = f_k(\text{history},\, t - t_{\text{last}}) + s_k(\text{day of year}(t))
$$

The calendar term $s_k$ can be a Fourier series, a cyclic spline, a von Mises bump or a
learned table of 366 entries per event type. This is the classical inhomogeneous Poisson
(or proportional-hazards) model with a seasonal covariate, and $s_k$ can be read off
directly as each event type's seasonal profile.

Combined with piecewise-constant hazards $a_{k,b}$ over the elapsed-time bins $b$ of
Section 4.1, and with $s_k$ shared across persons, the cumulative hazard over the part
$[u, v)$ of the gap that falls in bin $b$ is exact and cheap:

$$
\Lambda_k[u, v) = e^{a_{k,b}}\,\bigl(C_k(v) - C_k(u)\bigr),
\qquad C_k(t) = \sum_{d < t} e^{s_k(\text{day of year}(d))},
$$

where $d$ runs over calendar days and $C_k$ is precomputed over the dates the data covers.

## 5. Comparison

| Approach | Elapsed-time regularity | Calendar regularity | Likelihood | Sampling | Main cost |
|---|---|---|---|---|---|
| Delphi (constant hazard) | Only via dense no-event tokens | Only via dense no-event tokens | Closed form | Closed form | Tokens; structural miss rate |
| Parametric hazard per type | Yes, one peak per type | Through conditioning only | Closed form | Earliest latent time | Unimodal |
| Piecewise-constant hazard | Yes, at bin resolution | If bins are calendar-aligned | Closed form (Poisson) | Invert cumulative hazard | Types × bins outputs |
| Neural intensity (NHP, THP, AttNHP) | Yes | Yes, via calendar features of $t$ | Monte Carlo integral | Thinning | Slow, less stable |
| FullyNN | Yes | Through conditioning only | Closed form | Numerical inversion | Monotone network |
| Log-normal mixture | Yes, multimodal | Through conditioning only | Closed form | Closed form | Type–time coupling needs care |
| Discrete-time hazard, DeepHit | Yes, at bin resolution | If bins are calendar-aligned | Exact for dates | Exact | Many bins at day resolution |
| Calendar term $s_k$ | No (pair it with one of the above) | Yes, explicit and interpretable | Exact on a day grid | Exact | Seasonality shared across persons |

## 6. Recommendation

For exact calendar seasonality with daily dates, competing risks and generation, combine
**piecewise-constant hazards over elapsed time (Section 4.1) with the calendar term
(Section 4.4)**:

- **It keeps Delphi's interpretation.** Delphi's constant hazard is the special case of a
  single bin with $s_k = 0$, and the loss can still be reported as *which* plus *when*.
- **Everything stays exact**: the likelihood, censoring at the end of observation and
  sampling.
- **It fits `INCOME` directly.** The calendar term puts the `INCOME` hazard on January 1st
  itself, including the first one after the 18th birthday. The elapsed-time bins rule out a
  second `INCOME` soon after.
- **No no-event tokens are needed.** Censoring at the end of observation enters the
  likelihood directly instead.

An implementation sketch:

1. **Head.** For each position, output $a_{k,b}$ for every target event type $k$ and
   elapsed-time bin $b$. For example: daily bins for the first weeks, then weekly and
   monthly bins up to a horizon of 5–10 years, with an open-ended last bin.
2. **Calendar term.** A learned $s_k \in \mathbb{R}^{366}$ per event type, and the prefix
   sums $C_k$ of $e^{s_k}$ over calendar days. The calendar date of a token is its age plus
   `SequenceStore.time_offsets`.
3. **Loss.** Replace `loss_ce + loss_dt` with the likelihood of the *day* the event falls
   on, with the hazards constant within each day (Section 6.1). The end of observation
   contributes $\sum_k \Lambda_k(\tau_c)$.
4. **Sampling.** In `generate_trajectories`, replace the exponential wait: accumulate the
   total hazard over the horizon, find the day it first exceeds an
   $\mathrm{Exponential}(1)$ draw, and draw the type in proportion to the hazards on that
   day.

The smallest change to try first is a log-normal mixture with $p(k \mid \tau, H)$ plus a
calendar input embedding. It is strong for elapsed-time regularities and weaker for
calendar ones.

### 6.1 In this repository

`PiecewiseHazardDelphi` (`litgpt/life_events/delphi/model.py`) implements the recommendation,
with and without the calendar term. It is Delphi's network and data with this likelihood in place
of the exponential one, and `config_hub/pretrain/delphi-2m-piecewise.yaml` trains it with:

```yaml
model_config:
  model_class_name: PiecewiseHazardDelphi
  hazard_bins: [8, 15, 31, 61, 92, 183, 274, 366, 731, 1096, 1827, 3653]
  calendar_hazard_scale: 100.0
```

- **Bins.** `hazard_bins` lists the first day of every bin but the first, which starts on
  day 1. The example gives bins for days 1–7, 8–14, 15–30, and so on, up to an open-ended
  bin from day 3653. `[]` gives a single bin. `PiecewiseHazardDelphi` requires the list,
  and `Delphi` refuses it.
- **Head.** The head outputs $a_{k,b}$, one log hazard per day for each event type that
  can occur and each bin: `n_bins * target_vocab_size` outputs instead of the vocabulary
  size.
- **Calendar.** A positive `calendar_hazard_scale` adds a learned table $s_k$ of 366 entries
  per event type (`CalendarHazard` in `litgpt/life_events/delphi/hazard.py`).
  - February 29th has its own entry, which common years skip.
  - The table is normalized so that $\operatorname{mean}(e^{s_k}) = 1$. Without that, a
    constant could move freely between $a$ and $s$, and with it $e^{a_{k,b}}$ stays the
    average hazard per day.
  - The table's parameters are multiplied by 100 (`CALENDAR_SCALE`), which amounts to a
    larger learning rate for this table alone.
    - AdamW moves each parameter by about the learning rate per step, whatever its gradient.
      An unscaled table therefore needs thousands of steps to build the peak of a certain
      date, $\log 366$ and more, while the head's log hazards, sums over `n_embd` weights,
      move about a hundred times faster.
    - Trained unscaled as in Section 6.2, the `INCOME` profile rose by only 0.26 on
      January 1st.
  - The batches carry each person's birthdate (`SequenceStore.time_offsets`), so an age
    becomes a calendar day. `litgpt generate` passes the birthdates on.
- **Cumulative hazard.** The sums $C_k(v) - C_k(u)$ of Section 4.4 are computed in closed
  form, with no precomputed range of dates. Whole years add the sum over a year's 366 or
  365 entries, and the part years at either end come from prefix sums over the table.

**The likelihood is grouped by day.** Write $h_{k,i}$ for the hazard of type $k$ on day
$i$ after the last token, $h_i = \sum_k h_{k,i}$, and $H(n) = \sum_{i \le n} h_i$. The
dates resolve days and nothing finer, so the exact likelihood of event $j$ on day $\tau$ is
that of the day:

$$
e^{-H(\tau - 1)} \bigl(1 - e^{-h_\tau}\bigr) \frac{h_{j,\tau}}{h_\tau},
$$

reported as `loss_ce` $= -\log(h_{j,\tau}/h_\tau)$ (which) and
`loss_dt` $= H(\tau - 1) - \log(1 - e^{-h_\tau})$ (when).

- **Why not the continuous form.** The continuous-time density with day-constant hazards,
  $h_{j,\tau}\, e^{-H(\tau)}$ as in step 3 above, is not the probability of the day. For a
  single day it is largest at $h_\tau = 1$, so it caps the chance of an event on any one day
  at $1 - e^{-1} = 63\%$. That is the ~37% overshoot of Section 2.2 again.
- **Relation to Delphi.** With one bin and no calendar term, this is Delphi's model grouped
  to days, rather than Delphi's loss itself.
- **Sampling.** `generate_trajectories` inverts $H$ at an $\mathrm{Exponential}(1)$ draw,
  first over whole bins and then by a binary search over days. It then draws the type in
  proportion to $h_{k,n}$ on that day, which is exactly the likelihood above.
- **Not used:** `t_min`. Ties are still masked, so waits are at least one day.

**Not implemented yet: censoring at the end of observation.** A sequence still ends at its
last event, as with the exponential loss. Adding a final censored interval needs an
observation end date and the events that end a trajectory (death) in the data module, and
would apply to both likelihoods.

### 6.2 Experiment

**Setup.** The data and training are those of Section 8: the `cache_plain` cache,
`delphi-2m`, no no-event tokens and 2 million tokens. Two models were trained with these
bins:

- **Piecewise only:** single-day bins at days 365 and 366, so that an elapsed-time model can
  place a gap of one year.
- **Piecewise with calendar:** coarse bins plus the calendar term.

```bash
D=data/dummy_income_death
train() {
  litgpt pretrain --config config_hub/pretrain/delphi-2m.yaml \
    --data.init_args.event_paths "[$D/income.parquet, $D/death.parquet]" \
    --data.init_args.person_path $D/persons.parquet --data.init_args.no_event_mode none \
    --data.init_args.cache_dir $D/cache_plain "$@"
}
train --out_dir out/pretrain/income-hazard --model_config.model_class_name PiecewiseHazardDelphi \
  --model_config.hazard_bins "[8, 31, 92, 183, 274, 335, 358, 365, 366, 367, 374, 397, 731, 1827, 3653]"
train --out_dir out/pretrain/income-hazard-calendar --model_config.model_class_name PiecewiseHazardDelphi \
  --model_config.calendar_hazard_scale 100 \
  --model_config.hazard_bins "[8, 15, 31, 61, 92, 183, 274, 366, 731, 1096, 1827, 3653]"
```

Trajectories were generated as in Section 8: 2,500 validation persons, four samples each,
from age 50 until `DEATH`, age 100 or 40 new events.

**Timing of `INCOME`.**

| `INCOME` | On January 1st | Within ±3 days | Calendar years with none / one / two or more |
|---|---|---|---|
| Exponential (Section 8) | 0.3% | 1.9% | 37.5% / 36.7% / 25.8% |
| Piecewise | 25.2% | 92.9% | 4.1% / 91.0% / 4.9% |
| Piecewise with calendar | 100% | 100% | 0% / 100% / 0% |

With the calendar term, all 319,334 sampled `INCOME` events fall on January 1st, one in
every calendar year.

The piecewise model alone shows the two regularities of Section 3 apart.

- **It learned the gap.** After an `INCOME` on January 1st, 2011, it puts 74% of the next
  one on day 365 and 25% on day 366, and none anywhere else. That is right for a gap
  whose length depends only on whether the coming year is a leap year, three times in
  four not.
- **It cannot see the calendar, so it drifts.** It does not know which kind of year comes
  next. Each `INCOME` it places on January 2nd moves the next one a day later, the drift
  of Section 2.3.

The validation losses of the two piecewise models are comparable: 0.623 without the
calendar term, 0.063 with it. Section 7 explains why neither compares with the
exponential model's 6.92.

**Timing of `DEATH`.** Kaplan–Meier estimates as in Section 8:

| Dead by age, given alive at 50 | 60 | 70 | 80 | 90 |
|---|---|---|---|---|
| True, `DEATH` at N(80, 12) years | 4.2% | 19.7% | 49.7% | 79.6% |
| Exponential (Section 8) | 3.5% | 17.7% | 48.0% | 78.2% |
| Piecewise | 3.7% | 18.0% | 48.8% | 78.1% |
| Piecewise with calendar | 3.8% | 17.3% | 47.2% | 77.0%* |

\* No trajectory reaches 90 within its 40 new events, so this is the estimate at the last
death before.

### 6.3 Not adopted: hard-coding events whose date is known

An event whose date follows from a fixed rule, such as `INCOME` every January 1st from age
18 while the person is alive, need not be predicted at all. A model can read it as an input,
and a generator can insert it by its rule. The likelihood stays valid: all that remains of
such an event is the interval before it, $-\sum_k \Lambda_k(s - t)$, the evidence that no
other event happened first. This is the distinction between *external* time-varying
covariates, whose path may be conditioned on, and *internal* ones, which have to be
modelled (Kalbfleisch & Prentice, 2002, §6.3; Andersen et al., 1993).

An earlier version of this repository implemented this as `scheduled_events`. On the data of
Section 8, it placed every generated `INCOME` on January 1st, once a year. It was removed
for four reasons:

- **The rule rarely holds in registry data.** Whether a yearly `INCOME` record exists
  depends on employment, benefits, retirement and emigration. Even being resident on
  January 1st depends on migration. Only the date is fixed. Whether the event happens is
  random, and depends on other events.
- **Where the rule does hold, the event carries no information.** If birthdate and survival
  decide every occurrence, the model learns nothing from the event happening. All that is
  left is its content, such as an amount, which is not predicted, and a yearly clock tick,
  which the calendar term makes unnecessary.
- **Where the rule does not hold, generation goes wrong.** Training only conditions on the
  observed events, which is valid either way. But the generator inserts the event for
  everyone, every year. A person without income gets an `INCOME` in every year after the
  prompt, and every predicted event is conditioned on it.
- **The calendar term already places the date exactly** (Section 6.2), and it also models
  whether the event happens. On its day, given the history, an event has probability
  $1 - e^{-h}$, which can be anything between 0 and 1: a yes/no outcome at each known date.
  Amounts can be modelled the same way, as bracket tokens, one event type per bracket.

**Not tested yet.** In the experiment of Section 6.2, every person has `INCOME` from age 18
on. Whether the calendar term also learns an `INCOME` that starts and stops with other
events, such as jobs, is still open.

## 7. Evaluation

- Log-likelihoods of continuous and discrete models are not directly comparable. Compare
  them at day resolution, or on the generated trajectories.
- For the `INCOME` data, useful generation metrics are: the fraction of sampled `INCOME`
  events within ±3 and ±15 days of January 1st, the distribution of `INCOME` counts per
  calendar year, and the age at the first `INCOME`. Section 2.2 gives the best case for
  Delphi on the first.
- EasyTPP (Xue et al., 2024) implements NHP, THP, AttNHP and the intensity-free model, and
  [`pycox`](https://github.com/havakv/pycox) implements PC-Hazard, the logistic hazard and
  DeepHit. Both are useful as reference implementations and baselines.

## 8. Experiment: Delphi's exponential loss

**Setup.** The data comes from
`python scripts/dummy_income.py --out_dir data/dummy_income_death --n_persons 50000 --death true`:
1,889,762 `INCOME` and 10,911 `DEATH` events. `--death true` draws each person's age at
death from a normal distribution with mean 80 and standard deviation 12 years, and `INCOME`
stops at death. A model with the `delphi-2m` architecture (2.1 million parameters, a context
of 48 events, `config_hub/pretrain/delphi-2m.yaml`) was trained for 2 million tokens on CPU,
without no-event tokens (`no_event_mode: none`):

```bash
D=data/dummy_income_death
litgpt pretrain --config config_hub/pretrain/delphi-2m.yaml \
  --data.init_args.event_paths "[$D/income.parquet, $D/death.parquet]" \
  --data.init_args.person_path $D/persons.parquet --data.init_args.no_event_mode none \
  --data.init_args.cache_dir $D/cache_plain --out_dir out/pretrain/income-plain
litgpt generate out/pretrain/income-plain/final --cutoff_age 50 --termination_events '[DEATH]' \
  --max_age 100 --max_new_tokens 40 --num_samples 4
```

It generated trajectories for the 2,500 validation persons, four samples each, conditioned
on their events up to age 50, until `DEATH`, age 100 or 40 new events.

**Timing of `INCOME`.**

| `INCOME` | On January 1st | Calendar years with none / one / two or more | After `DEATH` |
|---|---|---|---|
| Exponential | 0.3% | 37.5% / 36.7% / 25.8% | 0 |

The model reproduces the Poisson counts of Section 2.1 (37% / 37% / 26%).

**Timing of `DEATH`.** The model does generate deaths at the right ages. These are
Kaplan–Meier estimates over the trajectories alive at 50, censored where a trajectory runs
out of new events:

| Dead by age, given alive at 50 | 60 | 70 | 80 | 90 |
|---|---|---|---|---|
| True, `DEATH` at N(80, 12) years | 4.2% | 19.7% | 49.7% | 79.6% |
| Exponential | 3.5% | 17.7% | 48.0% | 78.2% |

This needed a fix to how long sequences are cut into training windows. With Delphi's
random windows, the same model hardly generated any deaths: fewer than 3% of those alive
at 50 were dead by 70. Section 9 explains why.

## 9. Windowing long sequences

A model with a context of `max_seq_length` events is trained on windows of the sequences
that are longer. Where those windows lie matters as much as the loss.

### 9.1 Delphi's random windows are biased

Delphi takes one window per person per epoch, at a random position among those where it
fits. That position depends on where the sequence ends, which biases the model in two ways:

- **Weighting.** An interval in the middle of a long sequence is in many of the possible
  windows, one at either end in few. The last interval of a sequence that ends in death is
  in exactly one. In the training data of Section 8, the death rate at ages 70–74 is 37.7
  per 1,000 person-years over all intervals, but 9.7 when the intervals are weighted as
  random windows include them.
- **Leakage.** A window always ends before its sequence does, so at least 47 − p events
  follow position p of a 48-event window. The model can tell how far into its context a
  position is (causal attention reveals it, even without positional embeddings), and learns
  that early positions are never followed by a death.

The second matters most for generation. `litgpt generate` keeps only the most recent
`max_seq_length − max_new_tokens` events of a prompt, 8 here, to make room for the new
ones. It therefore starts from exactly the positions at which training never showed a
death:

| Age | True death rate | Random windows, after `INCOME` from 43 | Tiled, after `INCOME` from 43 | Random windows, after `INCOME` from 18 | Tiled, after `INCOME` from 18 |
|---|---|---|---|---|---|
| 50 | 1.5 | 0.1 | 2.1 | 8.0 | 1.7 |
| 60 | 8.7 | 0.1 | 9.8 | 28.4 | 9.8 |
| 70 | 29.5 | 0.2 | 28.8 | 38.3 | 29.3 |
| 80 | 66.5 | 17.1 | 70.3 | 23.8 | 71.2 |

The rates are deaths per 1,000 person-years for the model with predicted `INCOME`, after an
`INCOME` every year from the age given, at most the 48 most recent. The first context is
the one `litgpt generate` uses here, the second the whole history.

### 9.2 Tiling

The fix (`select: tile`, now the default) cuts every sequence into consecutive windows
that share their boundary event, one training item each. Every interval is in exactly one
window per epoch, so the loss is the likelihood of the whole data, as long as it is
normalized as described in Section 9.3. Two rules keep the placement of the windows from
leaking:

1. **The boundaries do not depend on where the sequence ends.** They lie at fixed steps
   from the first event, at `o`, `o + w`, `o + 2w`, and so on, where `w` is the number of
   intervals a window holds. Windows that would start past the end of a sequence are
   empty. Aligning the windows to the end of the sequence instead, the first version of
   this fix, leaks the other way. The last position of every full window then predicts a
   sequence's last event, and a model trained that way learned a death rate at 70 of 658
   per 1,000 person-years, against 29.5. Leaving whole a sequence that fits would also
   leak, because a window that starts later would then imply a long sequence.
2. **Windows start at every position.** The offset `o`, from 1 to `w`, is drawn once per
   person, so that contexts that start mid-sequence, like those of `litgpt generate`,
   occur in training at every age. It cannot be redrawn every epoch, because the number
   of windows depends on it.

**Example.** Take `max_seq_length = 6` and no static tokens. A window then holds 7 events,
6 inputs and one final target, so `w = 6` intervals. A sequence of 9 events, `e0` to
`e8`, has 8 intervals, just over that. Here is how it is cut for each offset, one window
per line. Each offset has probability 1/6:

```
         e0 e1 e2 e3 e4 e5 e6 e7 e8
o = 1    e0 e1
            e1 e2 e3 e4 e5 e6 e7
                              e7 e8
o = 2    e0 e1 e2
               e2 e3 e4 e5 e6 e7 e8
o = 3    e0 e1 e2 e3
                  e3 e4 e5 e6 e7 e8
o = 4    e0 e1 e2 e3 e4
                     e4 e5 e6 e7 e8
o = 5    e0 e1 e2 e3 e4 e5
                        e5 e6 e7 e8
o = 6    e0 e1 e2 e3 e4 e5 e6
                           e6 e7 e8
```

Consecutive windows share one event. At `o = 2`, `e2` is the last target of the first
window, predicted from `e0` and `e1`, and the first input of the second. The interval from
`e2` to `e3` belongs to the second window only, so each of the 8 intervals is in exactly
one window. The sequence is not cut into a full window and a short remainder: the cut can
fall anywhere, and at `o = 1` there are three windows. A sequence that fits is cut too,
unless `o` is at least its number of intervals. A sequence of 5 events, `e0` to `e4`
(4 intervals), stays whole only for `o = 4, 5, 6`:

```
         e0 e1 e2 e3 e4
o = 1    e0 e1
            e1 e2 e3 e4
o = 2    e0 e1 e2
               e2 e3 e4
o = 3    e0 e1 e2 e3
                  e3 e4
o = 4-6  e0 e1 e2 e3 e4
```

In general, a sequence of `n ≤ w` intervals is cut with probability `(n − 1) / w`. The
events include the no-event tokens, which are inserted before the sequence is cut. Static
tokens are prepended to every window afterwards and take their share of the context: with
`s` of them, `w = max_seq_length − s`. In a window that does not start at birth, the first
event is then read but not predicted, because its wait from the static tokens at age 0
would claim that nothing happened in between.

The cost is more training items: 83,268 windows for the 47,500 training persons here,
where random windows take one per person. Validation is tiled too, so the validation loss
is now the likelihood of every held-out interval.

The model in Section 8 is tiled, and differs from the random-window one only in its
windows.

### 9.3 Short windows

The cut can fall anywhere, so many windows are much shorter than the context. A first
window holds `o` intervals, and a last window holds whatever remains after the full ones.
In the training data of Section 8, with `w = 48`, 32,566 of the 47,500 persons are cut.
79,368 of the 83,268 windows are shorter than the context, and 12,165 (14.6%) hold 5
intervals or fewer. This does not bias what the model learns:

- **Every interval still counts once.** A short window holds fewer intervals. It does not
  drop or repeat any.
- **The model cannot see that its window is short.** A last window is short because the
  sequence ended soon after the cut. But attention is causal and the padding comes after
  the last event, so no position can see how many events follow it in its window. And
  because the cuts do not depend on where the sequence ends, the chance that the next
  event ends the sequence, given the history and the position in the window, is the same
  as without windows. End-aligned windows (rule 1) and random windows (Section 9.1) break
  exactly this.
- **Less history means less information, not a bias.** An event just after a cut is
  predicted from its own window only. At `o = 2` above, `e3` is predicted from `e2` alone,
  not from `e0` to `e2`. The cut does not depend on what follows it, so the model still
  learns the right prediction given what it sees, only a less informed one. The random
  offset spreads these short contexts evenly over all ages. `litgpt generate`, which keeps
  only the most recent events of a prompt, relies on the model having seen them. The price
  is somewhat less sharp predictions, and a validation loss somewhat higher than it would
  be with whole sequences.

Short windows also vary the number of targets in a micro-batch, which matters for how the
loss is normalized, and they cost padding:

- **Normalization by a fixed number.** Dividing each micro-batch's summed loss by its own
  number of targets, and averaging the micro-batches, gives a target more weight when it
  shares its micro-batch with short windows. Short windows are mostly first and last
  windows, so the start and the end of a sequence, where a death is, would weigh a little
  more than its middle. In the training data of Section 8, shuffled into micro-batches of
  16 windows, a target in a full middle window would weigh 5.3% less than the average
  target, and one in a first or last window 0.3% more: the ends of a sequence about 6% more
  than its middle. This is not specific to tiling, since sequences of different lengths
  are weighted the same way. Tiling only makes more short windows.
  - `litgpt pretrain` therefore divides each micro-batch's summed loss by a fixed number
    (`training_loss` in `litgpt/pretrain.py`), and every target weighs the same.
    Normalizing per optimizer step instead, by the step's total number of targets, would
    only shrink the weighting: a step's own windows would still set its denominator.
  - The number is the expected count of targets in a micro-batch, estimated once from
    4,096 training windows (`DelphiLifeEvents.targets_per_batch`). On the data of
    Section 8 that is 339.2 per micro-batch of 16, against 337.7 over all 83,268 windows.
  - Any fixed number removes the weighting. The expected count keeps the loss and the
    gradient norm on the scale of a per-target mean, so the learning rate and `max_norm`
    mean what they did. AdamW's update hardly depends on that scale, but clipping does:
    `micro_batch_size × max_seq_length` would make the gradients about 0.44 times as large.
  - The reported training and validation losses are means over all of their targets, not
    means of per-batch means. The validation loss is therefore the per-interval negative
    log-likelihood of the windows it covers.
- **Padding.** With `pad_to_max_seq_length` (the default), a short window takes as many
  positions as a full one. In the training data of Section 8, 56.0% of the positions
  carry no target, against 30.3% with random windows. `max_tokens` counts padded
  positions, so the same budget covers fewer targets: 44% of the positions with tiling,
  70% with random windows. Packing several windows into one row, with an attention mask
  that keeps them apart, would recover this.

## References

- Allison, P. D. (1982). Discrete-time methods for the analysis of event histories.
  *Sociological Methodology*, 13, 61–98.
- Andersen, P. K., Borgan, Ø., Gill, R. D., & Keiding, N. (1993). *Statistical Models
  Based on Counting Processes*. Springer.
- Crowder, M. J. (2001). *Classical Competing Risks*. Chapman & Hall/CRC.
- Gensheimer, M. F., & Narasimhan, B. (2019). A scalable discrete-time survival model for
  neural networks. *PeerJ*, 7, e6257.
- Holford, T. R. (1980). The analysis of rates and of survivorship using log-linear models.
  *Biometrics*, 36(2), 299–305.
- Kalbfleisch, J. D., & Prentice, R. L. (2002). *The Statistical Analysis of Failure Time
  Data* (2nd ed.). Wiley.
- Kvamme, H., & Borgan, Ø. (2021). Continuous and discrete-time survival prediction with
  neural networks. *Lifetime Data Analysis*, 27, 710–736.
- Laird, N., & Olivier, D. (1981). Covariance analysis of censored survival data using
  log-linear analysis techniques. *Journal of the American Statistical Association*,
  76(374), 231–240.
- Lee, C., Zame, W. R., Yoon, J., & van der Schaar, M. (2018). DeepHit: A deep learning
  approach to survival analysis with competing risks. *AAAI*.
- Mei, H., & Eisner, J. (2017). The neural Hawkes process: A neurally self-modulating
  multivariate point process. *NeurIPS*.
- Ogata, Y. (1981). On Lewis' simulation method for point processes. *IEEE Transactions on
  Information Theory*, 27(1), 23–31.
- Omi, T., Ueda, N., & Aihara, K. (2019). Fully neural network based model for general
  temporal point processes. *NeurIPS*.
- Shchur, O., Biloš, M., & Günnemann, S. (2020). Intensity-free learning of temporal point
  processes. *ICLR*.
- Shchur, O., Gao, N., Biloš, M., & Günnemann, S. (2020). Fast and flexible temporal point
  processes with triangular maps. *NeurIPS*.
- Shchur, O., Türkmen, A. C., Januschowski, T., & Günnemann, S. (2021). Neural temporal
  point processes: A review. *IJCAI*.
- Shmatko, A., et al. (2025). Learning the natural history of human disease with generative
  transformers. *Nature*.
- Xue, S., et al. (2024). EasyTPP: Towards open benchmarking temporal point processes.
  *ICLR*.
- Yang, C., Mei, H., & Eisner, J. (2022). Transformer embeddings of irregularly spaced
  events and their participants. *ICLR*.
- Zuo, S., Jiang, H., Li, Z., Zhao, T., & Zha, H. (2020). Transformer Hawkes process.
  *ICML*.

## Appendix: simulation behind the table in Section 2.2

The best case for Delphi: an oracle that knows the exact number of days until the next
January 1st and outputs the maximum-likelihood rates. Each trajectory starts just after an
`INCOME` on January 1st and is sampled, as `generate_trajectories` does, until the next
`INCOME`. A trajectory that passes January 1st without one has left the training
distribution and is counted as missed.

```python
import numpy as np

rng = np.random.default_rng(0)
N, D = 200_000, 365.0


def report(name, err, missed):
    ok = ~missed
    print(
        f"{name:34s} within ±3d {np.mean(ok & (np.abs(err) <= 3)):6.1%}  "
        f"±15d {np.mean(ok & (np.abs(err) <= 15)):6.1%}  "
        f">15d early {np.mean(ok & (err < -15)):6.1%}  missed Jan 1 {np.mean(missed):6.1%}"
    )


# Event tokens only: one constant rate per token. The MLE for a known gap D is 1/D.
w = rng.exponential(D, N)
report("INCOME only", w - D, w > D + 15)

# Random no-event tokens at rate nu per day. The MLE rates at a token with r days to go:
#     lambda_NE = nu, lambda_INCOME = nu / (exp(nu r) - 1)
for per_year in (12, 52, 365):
    nu = per_year / D
    t = np.zeros(N)
    fired = np.full(N, np.nan)
    live = np.ones(N, bool)
    while live.any():
        r = D - t[live]
        lam_i = nu / np.expm1(nu * r)
        wait = rng.exponential(1 / (nu + lam_i))
        is_income = rng.random(live.sum()) < lam_i / (nu + lam_i)
        idx = np.flatnonzero(live)
        t[idx] += wait
        fired[idx[is_income]] = t[idx[is_income]]
        # Past January 1st without an INCOME: a state never seen in training.
        live[idx[is_income | (t[idx] > D)]] = False
    report(f"no-event ~{per_year}/yr (random)", fired - D, np.isnan(fired))
```
