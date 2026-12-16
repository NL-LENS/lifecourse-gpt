# Event attributes: using `NOTES` in the model

Every silver-layer event has a `NOTES` column next to `ID | TIME | EVENT`. It is a struct, a
map or a JSON string, and its fields differ from one registry to the next: an income amount,
a detail of a diagnosis, the source of a record. The data pipeline can already read numeric
`NOTES` fields into the cache and put them in every batch, but no model reads them yet.

This note lists the ways a model can use event attributes and what each costs, and
recommends one.

## Summary

There are two separate questions. Should the model **condition** on the attributes of past
events (attributes as inputs)? Should it **predict** the attributes of the next event
(attributes as outputs)? Four designs cover the sensible answers:

| | Reads attributes | Predicts attributes | What changes | Vocabulary |
|---|---|---|---|---|
| 3.1 Attribute in the event label | Yes | Yes, binned | Cache only | Multiplied by the levels |
| 3.2 Separate attribute tokens | Yes | No | Cache, dataset, vocabulary | Plus the levels |
| 3.3 Attribute embedding | Yes | No | Model, presence feature | Unchanged |
| 3.4 Mark head | Only with 3.3 | Yes | Model, loss, dataset, sampler | Unchanged |

**Recommendation:** start with 3.3 for numeric fields, with an explicit indicator of whether
a value is present. Add 3.4 when generated trajectories have to carry attributes. Use 3.1
for a few categorical attributes with few levels. Skip 3.2.

A model that reads attributes but does not predict them (3.2, 3.3) has no attributes to feed
back for the events it generates. Section 5 covers what to do about that.

## 1. What exists today

`LifeEventsDataModule.notes_fields` names the fields to read, each as a
`NoteField(field, dtype, fill)` (`litgpt/life_events/data/source.py`). When the cache is
built, `_note_expr`:

- reads only the named fields, whether `NOTES` is a struct, a map or a JSON string;
- casts each to one of the numeric SQL types in `NOTE_DTYPES` (integers, `FLOAT`, `DOUBLE`);
- gives `fill` to null values and to every event of a dataset without the field.

Each field becomes one array, `note_<name>.npy`, aligned with `tokens.npy`. From there the
values travel with their events. `DelphiDataset` gives no-event and static tokens the `fill`
value, windows and shifts the arrays with the tokens, and emits `note_<name>` aligned with
`input_ids` (`litgpt/life_events/delphi/data.py`). `delphi_collate_fn` pads them with `fill`,
and `_unpack_batch` in `litgpt/pretrain.py` passes them on to the model.

```mermaid
flowchart LR
    notes["NOTES<br/>struct, map or JSON"] --> expr["_note_expr<br/>cast, fill"]
    expr --> npy["note_*.npy"]
    npy --> ds["DelphiDataset<br/>no-events, statics, windows"]
    ds --> collate["delphi_collate_fn<br/>pad with fill"]
    collate --> unpack["_unpack_batch"]
    unpack -. "not passed" .-> model["Delphi.model_inputs"]
```

What is missing:

| Where | Missing |
|---|---|
| `Delphi.model_inputs` | Does not pass `note_*` to `forward`, so `embed` never sees them. |
| `DelphiDataset.__getitem__` | Emits each token's own attributes (`array[:-1]`) but not its target's (`array[1:]`), which a loss on attributes needs. |
| `NoteField` | Reads numeric types only, so a text field such as a diagnosis code cannot be read. |
| `fill` | Looks like a real value. A `NaN` fill would mark absence but breaks the SQL: `_note_expr` writes it with `repr`, and DuckDB reads `CAST(nan AS DOUBLE)` as a reference to a column named `nan`. |
| `litgpt generate` | `_build_prompt` reads `tokens` and `times` only, and `generate_trajectories` takes no attributes and returns none. |

Keep one side effect in mind when comparing models: attributes take part in
`distinct_events`. When two otherwise identical events from overlapping registries disagree
on a field that is read, both are kept. Turning on `notes_fields` can therefore change the
set of events. Compare models with and without attributes on the same cache.

## 2. Inputs, outputs and the likelihood

Write $k$ for the type of the next event, $t$ for its time, $m$ for its attributes (its
*mark*) and $H$ for the history. Any model of marked events factorizes as

$$
p(k, t, m \mid H) = \underbrace{p(k, t \mid H)}_{\text{hazards}} \cdot \underbrace{p(m \mid k, t, H)}_{\text{mark model}} .
$$

`Delphi` and `PiecewiseHazardDelphi` fit the first factor and have no second. The two
questions map onto the two factors:

- **Inputs.** $H$ includes the attributes of past events, so a past income can change the
  hazard of a later job loss. The loss stays $-\log p(k, t \mid H)$, only with a richer $H$.
- **Outputs.** The model also fits $p(m \mid k, t, H)$. The loss gains the term
  $-\log p(m \mid k, t, H)$. The sum is still the negative log-likelihood of the marked
  process, so the argument for equal weights in `Delphi.compute_loss` carries over.

The two are independent: a model can read attributes without predicting them, predict them
without reading them, or do both.

## 3. The options

### 3.1 The attribute in the event label

Bin the attribute while building the cache and make it part of the label, so that `INCOME`
becomes `INCOME|q1` to `INCOME|q5`. In `_event_relation` this replaces the event label
expression, `CAST(EVENT AS VARCHAR)`, for the datasets that have the field. The bin edges are
set per event type, for example as quantiles of the training split. They need a pass over the
data before the vocabulary is built, and are stored with the vocabulary.

Under competing risks this is exactly a categorical mark. Split type $k$ into subtypes
$(k, c)$ with hazards $\lambda_{k,c}$, so that $\lambda_k = \sum_c \lambda_{k,c}$. The
likelihood of subtype $c$ after a wait $\tau$, with total rate $\Lambda$, is then

$$
\lambda_{k,c}\, e^{-\Lambda \tau}
= \underbrace{\lambda_k\, e^{-\Lambda \tau}}_{\text{type and time}}
\cdot \underbrace{\frac{\lambda_{k,c}}{\lambda_k}}_{p(c \mid k, H)} .
$$

This is the factorization of Section 2, with the head itself as the mark model, and the total
rate is unchanged. The same holds day by day for `PiecewiseHazardDelphi`, whose mark
probabilities can then differ between hazard bins: $p(c \mid k, t, H)$.

**For:**

- Nothing outside the cache changes.
- The model reads, predicts and generates attributes, with either time model.
- With a positive `calendar_hazard_scale`, every subtype gets its own calendar profile.

**Against:**

- The vocabulary grows by the number of levels minus one for every binned event type, and
  the levels multiply when one event has several binned attributes. Rare combinations get
  little data.
- Subtypes share nothing. `INCOME|q3` and `INCOME|q4` have unrelated embeddings and head
  rows, and the model has to learn from data that they are neighbours. A factorized input
  embedding, $E[k] + E_f[c]$, restores sharing on the input side, at the price of a model
  change.
- Continuous values are rounded to bins. The bins are fixed with the cache and the
  vocabulary, and changing them renumbers tokens under a trained checkpoint (see
  `vocab_path`).

**Good for:** a few categorical attributes with few levels that should also be predicted.

### 3.2 Separate attribute tokens

Follow each event with one token per attribute on the same day: `INCOME`, then `income=q3`.
This is how life2vec (Savcisens et al., 2023) writes its events: each event is a short
"sentence" of concept tokens, with continuous features discretized. The vocabulary grows by
the sum of the levels rather than their product.

In this repository these tokens can only be inputs. As targets they would be events that
co-occur with the one they qualify, and two things go wrong:

- The tie mask (`litgpt/life_events/delphi/mask.py`) hides every key on the target's day from
  the query that predicts it. The query that predicts `income=q3` could not see the `INCOME`
  it belongs to.
- The loss would charge the time of the event a second time, through the attribute token.

As inputs only, they behave like the static tokens:

- They sit after the events in the vocabulary, so `target_vocab_size` keeps them out of the
  hazards.
- The event's position gets `ignore_index` as its label. The attribute token after it, which
  has seen the event, predicts the next event.

**Against:** every attribute token takes a position, so a window holds proportionally fewer
events, and attention costs grow quadratically. Option 3.3 brings the same information in
without the extra positions, and neither option predicts attributes. Not recommended.

### 3.3 An attribute embedding

Add one term per field to the input embedding, the way `AgeEncoding` and `CalendarEncoding`
add theirs in `Delphi.embed`:

$$
x_i = \mathrm{drop}\Bigl(E[k_i] + \sum_f \bigl[\pi_{i,f}\, g_f(v_{i,f}, k_i) + (1 - \pi_{i,f})\, u_f\bigr]\Bigr)
+ \mathrm{age}(a_i) + \mathrm{cal}(d_i) .
$$

Here:

- $v_{i,f}$ is the value of field $f$ at token $i$.
- $\pi_{i,f} \in \{0, 1\}$ says whether that value is present.
- $u_f$ is a learned vector for an absent value. It matters only for event types that carry
  the field some of the time. For a type that never carries it, $u_f$ is absorbed into $E[k]$.
- $\mathrm{drop}$ is `token_drop`, and $a_i$ and $d_i$ are the token's age and calendar date.

Choices for $g_f$, from simplest to most flexible:

| $g_f$ | Parameters | Notes |
|---|---|---|
| $v\, w_f$ | One vector per field | The same direction for every event type, linear in the value. |
| $v\, W_f[k]$ | One vector per field and event type | Lets one field name mean different things in different registries. |
| $\mathrm{MLP}_f(v)$, or sinusoids of $v$ as in `AgeEncoding` | A small network | Nonlinear in the value. |
| $B_f[\mathrm{bin}(v)]$ | One vector per bin | Nonlinear and robust to outliers. Bins only the input, unlike 3.1. |
| $C_f[v]$ | One vector per category | For categorical fields. Needs text support in `NoteField` and a vocabulary per field. |

Three details decide whether this works:

1. **Presence.** Today `fill` stands in for "absent", so the income of a no-event token looks
   like a real income equal to `fill`. Make presence explicit. The cheapest way reuses the
   pipeline: read presence as a feature of its own, `CAST(<value> IS NOT NULL AS TINYINT)` with
   fill 0. No-event insertion, static tokens, windowing and padding already handle it like any
   other feature. The alternative is a `NaN` fill for float fields, which needs `_note_expr` to
   write the literal as `'NaN'::DOUBLE`.
2. **Scale.** Amounts such as income are heavy-tailed and can be negative. Transform them
   before they reach the model, with a signed `log1p` or by standardizing per event type with
   statistics from the training split. Doing it when the cache is built keeps the model simple
   and the cache self-describing.
3. **Dropout.** Add the attribute term before `token_drop`, so whatever dropout hides of an
   event it also hides of its attributes. If the term is added after, a dropped `INCOME` still
   shows through its amount.

**For:**

- A small change: a config flag, a module, and `model_inputs` passing `note_*` on.
- No change to the vocabulary, and values keep their full resolution.
- A clean ablation: the same cache and the same loss, with the flag on or off.

**Against:** the model reads attributes but cannot produce them; see Section 5.

### 3.4 A mark head

Fit $p(m \mid k, t, H)$ with a head next to `lm_head`, and add its negative log-likelihood to
the loss:

$$
\mathcal{L} = \texttt{loss\_ce} + \texttt{loss\_dt}
\underbrace{- \sum_f \pi_{j,f} \log p_f\bigl(v_{j,f} \mid h_i, k_j\bigr)}_{\texttt{loss\_mark}} .
$$

Here $h_i$ is the hidden state at position $i$, and $j$ is its target.

The head conditions on the type of the target, $k_j$, using the true type during training:
the attributes of an `INCOME` and of a `DEATH` have nothing in common. It can add a learned
vector per type to $h_i$, $h_i + M[k_j]$, before an output layer per field. Alternatively it
can have one output layer per type and field, as `lm_head` has one row per type. It can also
take the wait $\tau$ as an input.

Output distributions:

- **Categorical fields:** a softmax over the field's categories.
- **Continuous fields:** bins with cross-entropy are the most robust choice for heavy tails
  and for point masses, such as an income of exactly 0. A Gaussian on a transformed scale, or
  a mixture of Gaussians, keeps full resolution.

Changing the unit of a continuous mark adds a constant to `loss_mark` (the log of the
Jacobian) and leaves its gradients alone, so the term needs no weight. Report `loss_mark` on
its own. `loss_ce + loss_dt` then stays comparable with a model without marks.

What the mark head needs:

- **Batch:** the target's attributes and their presence, `array[1:]` next to `array[:-1]`
  in `DelphiDataset.__getitem__`, for example as `target_note_<name>`.
- **Loss:** a position contributes a field's term only when its target has that field and the
  position is in `pad_mask`.
- **Sampler:** `generate_trajectories` draws the attributes after the type and the time, from
  the head, given the sampled type.

Together with 3.3, the drawn attributes become the input of the next step, and the model is
a full marked temporal point process (Du et al., 2016).

**For:**

- Generation is consistent.
- Attributes can be predicted and evaluated in their own right, an income path for example.

**Against:** it is the largest change of the four, touching the head, the loss, the batch
layout, the sampler and the output writer of `litgpt generate`.

## 4. Comparison

| | 3.1 Label | 3.2 Tokens | 3.3 Embedding | 3.4 Mark head |
|---|---|---|---|---|
| Reads attributes | Yes | Yes | Yes | Only with 3.3 |
| Predicts attributes | Yes, binned | No | No | Yes |
| Continuous values | Binned | Binned | Full resolution | Full resolution or binned |
| Categorical values | Yes | Yes | Needs text `NoteField` | Needs text `NoteField` |
| Vocabulary | Multiplied by the levels | Plus the levels | Unchanged | Unchanged |
| Sequence length | Unchanged | Plus one per attribute | Unchanged | Unchanged |
| What changes | Cache | Cache, dataset, vocabulary | Model, presence feature | Model, loss, dataset, sampler |
| Multi-step generation | Consistent | Inconsistent | Inconsistent | Consistent |

## 5. Generation

A model that reads attributes but does not predict them (3.2, 3.3) has nothing to feed for
an event it has just sampled. Marking the attributes absent shows the model something it has
only seen for events that really lack the field. An `INCOME` with no amount, for example,
never occurs in training.

- **One step ahead:** unaffected. The events in the prompt carry their real attributes.
- **Several steps ahead:** the trajectory drifts. From the second step on, the history holds
  events whose attributes the model has never seen missing.

There are two fixes:

- **Predict the attributes** (3.4). The model draws each event's attributes and reads them
  back.
- **Attribute dropout.** In training, mark a random fraction of present attributes absent, so
  that "attributes unknown" is a state the model knows. Because the dropout is random, the
  model then learns the right prediction when attributes are unknown: it averages over the
  values they could have taken. Generation is consistent, at the price of learning somewhat
  less from the attributes. This is cheap when attributes are there only to sharpen the
  prediction of events.

Either way, `litgpt generate` needs the attributes of the prompt. `_build_prompt` reads only
`tokens` and `times` from the store, and the `insert_no_events` call there gets no attributes.

## 6. Recommendation

1. **Start with 3.3 for numeric fields:**
   - read presence as a feature of its own;
   - transform values when the cache is built;
   - start with $g_f = v\, W_f[k]$;
   - add the term before `token_drop`.

   It is the smallest change, and the ablation answers the first question directly: does
   validation `loss_ce + loss_dt` go down when the model reads attributes? Compare on one cache
   (see Section 1).
2. **Add 3.4** when the attributes matter in their own right, or when generated trajectories
   have to carry them. Until then, attribute dropout keeps generation consistent.
3. **Use 3.1** for categorical attributes with a handful of levels that should be predicted,
   such as a cause of death. It is the only option that needs no code beyond the cache.

Option 3.3 touches:

- `NoteField` and `_note_expr`: a presence feature per field, and optionally a transform.
- `Config`: the note fields the model reads.
- `Delphi.embed`: an attribute encoding module, applied before `token_drop`.
- `Delphi.model_inputs` and `Delphi.example_batch`: pass `note_*` on.
- `generate_trajectories` and `_build_prompt` in `litgpt/generate.py`: carry the prompt's
  attributes, and feed "absent" for sampled events (or, with 3.4, the drawn values).

## 7. Open questions

- **Which fields?** Fields that describe the event, such as an amount, a severity or a
  sub-code, are good inputs. Fields that describe the record, such as the source registry or a
  quality flag, mostly describe how the data was collected. They can let the model fit
  registry artefacts instead of lives.
- **When is a field known?** A field filled in after the fact leaks the future, for example
  a final diagnosis attached to an earlier visit. Check for every field that it is known at
  the time of its event.
- **Relational fields**, such as the ID of a partner or an employer, are neither numbers nor
  categories. They need a different design, such as linking sequences, and are out of scope
  here.

## References

- Du, N., Dai, H., Trivedi, R., Upadhyay, U., Gomez-Rodriguez, M., & Song, L. (2016).
  Recurrent marked temporal point processes: Embedding event history to vector. *KDD*.
- Savcisens, G., et al. (2023). Using sequences of life-events to predict human lives.
  *Nature Computational Science*.
