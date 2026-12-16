# Partially generated and refined with Claude Code (Opus 5).
"""Delphi: a GPT over life-course events that conditions on the age of every event.

Adapted from https://github.com/gerstung-lab/Delphi/blob/main/model.py under the MIT
license. Relative to `litgpt.model.GPT` it adds two things to the input embedding -- a
sinusoidal encoding of each event's age and a dropout over whole event embeddings --
and trains under the competing-risks likelihood in `loss.py` instead of plain cross
entropy. Everything else (blocks, attention, head) is the stock GPT.

Two optional extensions go beyond Delphi, both off by default. `CalendarEncoding` adds
each event's calendar date to the input embedding (`config.calendar_encoding`), and
`time_rope_cache` makes attention depend on the time between two events
(`config.time_rope`).

`PiecewiseHazardDelphi` keeps Delphi's inputs but not its time-to-event model: its hazards
are piecewise constant over the days since the last token instead of constant until the
next one, so it is a different model and is named apart, see `litgpt.life_events.delphi.hazard`.
"""

import math
import warnings
from typing import NamedTuple

import torch
import torch.nn as nn

from litgpt.config import Config
from litgpt.life_events.delphi.hazard import CalendarHazard
from litgpt.life_events.delphi.loss import chunked_constant_hazard_nll, chunked_piecewise_hazard_nll
from litgpt.model import GPT

__all__ = [
    "AGE_UNIT_DAYS",
    "DAYS_PER_CALENDAR_YEAR",
    "AgeEncoding",
    "CalendarEncoding",
    "Delphi",
    "HazardOutput",
    "PiecewiseHazardDelphi",
    "time_of_year",
    "time_rope_cache",
]

AGE_UNIT_DAYS = {"days": 1.0, "weeks": 7.0, "months": 365.25 / 12, "years": 365.25}
"""Length in days of each unit `config.age_unit` can name."""

DAYS_PER_CALENDAR_YEAR = 365.2425
"""Mean length of a Gregorian year: its 400-year cycle is exactly 146,097 days. Counted in
these from 1970-01-01, New Year's Day of every year falls within 1.2 days of a whole
number, which is what lets `time_of_year` work on day counts alone, without a calendar."""


# Adapted from https://github.com/gerstung-lab/Delphi/blob/main/model.py#L119 under the MIT License
class AgeEncoding(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        if config.age_unit not in AGE_UNIT_DAYS:
            raise ValueError(f"age_unit must be one of {list(AGE_UNIT_DAYS)}, got {config.age_unit!r}")
        self.days_per_unit = AGE_UNIT_DAYS[config.age_unit]
        div_term = torch.exp(torch.arange(0, config.n_embd, 2) * (-math.log(config.age_base) / config.n_embd))
        self.register_buffer("div_term", div_term)
        self.n_embd = config.n_embd
        self.linear = torch.nn.Linear(config.n_embd, config.n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode age using sine and cosine basis functions.

        Args:
            x: Age tensor (in days, must be integer).

        """
        B, T, _ = x.size()  # batch size, sequence length, 1

        x = x / self.days_per_unit * self.div_term  # Convert from days into `config.age_unit`

        y = torch.zeros(B, T, self.n_embd, device=x.device, dtype=x.dtype)
        y[..., 0::2] = torch.sin(x)
        y[..., 1::2] = torch.cos(x)

        return self.linear(y)  # batch size, sequence length, embed_dim


def time_of_year(date: torch.Tensor) -> torch.Tensor:
    """How far into its year each date falls, as a fraction in `[0, 1)`.

    Args:
        date: Calendar dates, in days since 1970-01-01. Any integer or float dtype.

    Returns:
        Float32 fractions, about `0` at New Year. Times `DAYS_PER_CALENDAR_YEAR`, they are
        within 1.2 days of the true day of the year, for any date: counting in mean
        Gregorian years absorbs the leap days, and only the wobble of where they fall
        remains, which repeats every 400 years.
    """
    # Float32 holds a day count exactly up to 2**24 days, about 46,000 years.
    return torch.remainder(date.to(torch.float32), DAYS_PER_CALENDAR_YEAR) / DAYS_PER_CALENDAR_YEAR


class CalendarEncoding(nn.Module):
    """Encodes the calendar date of each token: the time of year, and the year itself.

    The age encoding says how old a person is when an event happens, but not when it
    happens. Whatever recurs on the calendar -- the school year, annual tax returns -- or
    changes with it -- an education reform, a recession -- is spread over every age, one
    birthdate at a time. This encoding gives the model the date directly, in two parts
    whose sinusoids are mixed by one linear map, as in `AgeEncoding`:

    - Harmonics `k = 1 .. config.calendar_harmonics` of the yearly cycle, `sin` and `cos` of
      `2 * pi * k * time_of_year(date)`. Dates a year apart encode alike.
    - Sinusoids of the calendar year at `AgeEncoding`'s frequencies, measured in years since
      1970: a smooth, non-repeating trend over the decades the data covers.

    The frequencies are recomputed in every forward rather than stored, so the module has
    no state besides its weights and moves to the meta device along with them.
    """

    def __init__(self, config: Config):
        super().__init__()
        if config.calendar_harmonics < 1:
            raise ValueError(f"calendar_harmonics must be at least 1, got {config.calendar_harmonics}")
        self.harmonics = config.calendar_harmonics
        self.n_trend = config.n_embd // 2
        self.base = config.age_base
        self.linear = nn.Linear(2 * self.harmonics + 2 * self.n_trend, config.n_embd, bias=False)

    def forward(self, date: torch.Tensor) -> torch.Tensor:
        """
        Args:
            date: Calendar date of each token, in days since 1970-01-01, shape `(B, T)`.

        Returns:
            The encoding, shape `(B, T, n_embd)`.
        """
        k = torch.arange(1, self.harmonics + 1, device=date.device, dtype=torch.float32)
        season = 2 * math.pi * time_of_year(date).unsqueeze(-1) * k
        n = 2 * self.n_trend
        div_term = torch.exp(
            torch.arange(0, n, 2, device=date.device, dtype=torch.float32) * (-math.log(self.base) / n)
        )
        trend = (date.to(torch.float32) / DAYS_PER_CALENDAR_YEAR).unsqueeze(-1) * div_term
        y = torch.cat([torch.sin(season), torch.cos(season), torch.sin(trend), torch.cos(trend)], dim=-1)
        # The phases need float32, the projection takes whatever its weights are in.
        return self.linear(y.to(self.linear.weight.dtype))


def time_rope_cache(
    age: torch.Tensor, n_elem: int, min_period: float, max_period: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """RoPE cosines and sines that rotate every token by its age, not its index.

    RoPE turns each pair of query and key dimensions by an angle proportional to the
    token's coordinate, so that their dot product sees only the *difference* between the
    two coordinates. With the age in place of the index, the attention score between a
    query and a key is a function of the time between the two events, whatever ages
    they happened at: the time since starting school, since the last move, since the
    birth of a child. The absolute age is still in the embedding, through `AgeEncoding`.

    The rotation of a token depends on its own age only, so keys can be cached during
    generation exactly as with index RoPE.

    Args:
        age: Age of each token in days, shape `(B, T)`.
        n_elem: Dimensions to rotate per head, `config.rope_n_elem`. Positive and even.
        min_period: Period of the fastest rotation, in years.
        max_period: Period of the slowest rotation, in years. With `n_elem == 2` there is
            only one rotation, and it has `min_period`.

    Returns:
        `(cos, sin)`, each shape `(B, T, n_elem)`, laid out as `build_rope_cache` lays out
        its position cache, so `apply_rope` takes them unchanged.
    """
    n_freq = n_elem // 2
    # Geometric like the frequencies of index RoPE, but pinned to two periods that mean
    # something on a lifetime's scale instead of following from a base.
    exponent = torch.arange(n_freq, device=age.device, dtype=torch.float32) / max(n_freq - 1, 1)
    period_days = min_period * (max_period / min_period) ** exponent * AGE_UNIT_DAYS["years"]
    # In float32 even under bf16: ages run into the tens of thousands of days.
    angles = age.to(torch.float32).unsqueeze(-1) * (2 * math.pi / period_days)
    angles = torch.cat([angles, angles], dim=-1)
    return torch.cos(angles), torch.sin(angles)


class HazardOutput(NamedTuple):
    """What `PiecewiseHazardDelphi.forward` returns, in place of logits."""

    log_hazard: torch.Tensor | list[torch.Tensor]
    """Log hazard per day of each event type in each bin, shape `(B, T, n_bins * target_vocab_size)`,
    bin-major: entry `b * target_vocab_size + k` is type `k` in bin `b`. A list of chunks
    with `lm_head_chunk_size > 0`."""
    log_calendar: torch.Tensor | None
    """The calendar profiles, shape `(target_vocab_size, 366)`, or `None` with `config.calendar_hazard_scale` 0."""


class Delphi(GPT):
    """Age-conditioned GPT over event tokens.

    Select it with `model_class_name="Delphi"` in the model config, as `delphi-2m` does.
    Pair it with `litgpt.life_events.delphi.data.DelphiLifeEvents`, whose batches carry
    exactly the keys `model_inputs` and `compute_loss` read.

    The head gives one log rate per vocabulary entry, as in a language model, and each rate
    stays constant until the next token, so the waiting time is exponential.
    """

    def __init__(self, config: Config) -> None:
        # Before the layers are built: a config for another time-to-event model fails fast.
        self._check_time_model(config)
        super().__init__(config)
        if config.time_rope:
            if config.rope_n_elem < 2 or config.rope_n_elem % 2:
                raise ValueError(
                    f"time_rope rotates int(rotary_percentage * head_size) = {config.rope_n_elem} dimensions of "
                    f"each head, which must be a positive even number. Set rotary_percentage accordingly "
                    f"(head_size={config.head_size})."
                )
            if not 0 < config.time_rope_min_period <= config.time_rope_max_period:
                raise ValueError(
                    "time_rope needs 0 < time_rope_min_period <= time_rope_max_period, got "
                    f"{config.time_rope_min_period} and {config.time_rope_max_period}"
                )
        elif config.rotary_percentage > 0:
            warnings.warn(
                f"{type(self).__name__} is configured with rotary_percentage={config.rotary_percentage}. "
                "The age encoding is meant to be the only ordering signal; with RoPE on as well, the model "
                "can fit the index of an event in the sequence instead of its age. Set time_rope=True to "
                "rotate by age instead."
            )
        self.transformer.wae = AgeEncoding(config)
        if config.calendar_encoding:
            self.transformer.wce = CalendarEncoding(config)
        self.transformer.token_drop = nn.Dropout(config.token_dropout)

    @staticmethod
    def _check_time_model(config: Config) -> None:
        """Rejects the options of a time-to-event model other than this class's."""
        if config.hazard_bins is not None or config.calendar_hazard_scale != 0:
            raise ValueError(
                "hazard_bins and calendar_hazard_scale select piecewise-constant hazards, which Delphi does not "
                "have; set model_class_name to PiecewiseHazardDelphi"
            )

    def embed(
        self, idx: torch.Tensor, age: torch.Tensor | None = None, birthdate: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Token embeddings plus the encoding of each token's age, and of its date.

        Args:
            idx: Token indices, shape `(B, T)`.
            age: Optional. Age of each token in integer days, shape `(B, T)`. Without it
                the model sees no timing at all, which is only useful for debugging.
            birthdate: Each sequence's birthdate in days since 1970-01-01, shape `(B,)`.
                Required with `config.calendar_encoding`, which dates every token at
                `birthdate + age`; ignored otherwise.
        """
        if age is not None and idx.shape != age.shape:
            raise ValueError(f"Token idx and age must have equal shape, but have {idx.shape} != {age.shape}")
        x = super().embed(idx)
        # Dropped before the age encoding is added, so a dropped event still leaves its
        # timing visible. A no-op unless `config.token_dropout` is set.
        x = self.transformer.token_drop(x)
        if age is not None:
            # We need shape (B, T, 1) here for broadcasting in the encoding
            x = x + self.transformer.wae(age.unsqueeze(-1))
            if self.config.calendar_encoding:
                if birthdate is None or birthdate.shape != idx.shape[:1]:
                    raise ValueError(
                        f"calendar_encoding needs the birthdate of each of the {idx.size(0)} sequences, shape "
                        f"({idx.size(0)},), to date their events; got "
                        f"{None if birthdate is None else tuple(birthdate.shape)}"
                    )
                x = x + self.transformer.wce(birthdate.unsqueeze(-1) + age)
        return x

    def rope(
        self,
        T: int,
        input_pos: torch.Tensor | None = None,
        age: torch.Tensor | None = None,
        birthdate: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotates by age with `config.time_rope`, by position otherwise. See `GPT.rope`."""
        if not self.config.time_rope:
            return super().rope(T, input_pos)
        if age is None:
            # No timing at all, as in `embed`: the identity rotation.
            ones = self.cos.new_ones(1, T, self.config.rope_n_elem)
            return ones, torch.zeros_like(ones)
        return time_rope_cache(
            age, self.config.rope_n_elem, self.config.time_rope_min_period, self.config.time_rope_max_period
        )

    @staticmethod
    def model_inputs(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {
            "idx": batch["input_ids"],
            "age": batch["age"],
            "birthdate": batch.get("birthdate"),
            "attn_mask": batch.get("attn_mask"),
        }

    @staticmethod
    def compute_loss(
        logits: torch.Tensor | list[torch.Tensor], batch: dict[str, torch.Tensor], config: Config
    ) -> dict[str, torch.Tensor]:
        """`loss` is the sum of `loss_ce` and `loss_dt` with equal weight.

        That is not a tunable trade-off: the sum is exactly the negative log-likelihood of
        the competing-risks process, factored into which event occurs and when. Any other
        weighting stops being a likelihood. See `chunked_constant_hazard_nll`.
        """
        losses = chunked_constant_hazard_nll(
            logits,
            age=batch["age"],
            targets=batch["targets"],
            targets_age=batch["targets_age"],
            pad_mask=batch["pad_mask"],
            t_min=config.t_min,
            attn_mask=batch.get("attn_mask"),
            target_vocab_size=config.target_vocab_size,
        )
        return {"loss": losses["loss_ce"] + losses["loss_dt"], **losses}

    @staticmethod
    def example_batch(batch_size: int, seq_length: int, config: Config) -> dict[str, torch.Tensor]:
        # Ages feed the age encoding, the tie mask and both loss terms, so all three have
        # to be present for a FLOP count to reflect the real step. The values are
        # irrelevant on a meta device; only shapes and dtypes are.
        x = torch.randint(0, 1, (batch_size, seq_length))
        age = torch.zeros_like(x)
        return {
            "input_ids": x,
            "targets": x,
            "age": age,
            "targets_age": age,
            "birthdate": torch.zeros(batch_size, dtype=torch.int64),
            "pad_mask": torch.ones_like(x, dtype=torch.bool),
            "attn_mask": torch.ones(batch_size, 1, seq_length, seq_length, dtype=torch.bool),
        }


class PiecewiseHazardDelphi(Delphi):
    """Delphi's inputs, with hazards that are piecewise constant over the days since the last token.

    Select it with `model_class_name="PiecewiseHazardDelphi"`, as `delphi-2m-piecewise` does.
    It reads the same batches as `Delphi`; only the time-to-event model differs. The head
    gives one log hazard per possible event type and bin of `config.hazard_bins`, and with a
    positive `config.calendar_hazard_scale` each type's hazard is also multiplied by a learned
    day-of-year profile. The likelihood is that of the day an event falls on, so even a single bin is
    not Delphi's model, whose waiting times are continuous. `forward` returns a
    `HazardOutput`. See `litgpt.life_events.delphi.hazard`.
    """

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        # Only events that can occur get a hazard, so the head is no longer the vocabulary's size.
        n_bins = len(config.hazard_bins) + 1
        self.lm_head = nn.Linear(config.n_embd, n_bins * config.target_vocab_size, bias=config.lm_head_bias)
        self.calendar = (
            CalendarHazard(config.target_vocab_size, scale=config.calendar_hazard_scale)
            if config.calendar_hazard_scale > 0
            else None
        )

    @staticmethod
    def _check_time_model(config: Config) -> None:
        if config.hazard_bins is None:
            raise ValueError(
                "PiecewiseHazardDelphi needs hazard_bins, the first day of every bin but the first; [] gives "
                "a single bin. Without them, use model_class_name Delphi"
            )
        bins = list(config.hazard_bins)
        if not all(isinstance(edge, int) for edge in bins) or any(b <= a for a, b in zip([1, *bins], bins)):
            raise ValueError(f"hazard_bins must be strictly increasing whole days after day 1, got {bins}")
        if config.t_min > 0:
            raise ValueError(
                "t_min caps the exponential waiting time's rate and has no meaning with hazard_bins, whose "
                "likelihood is over whole days; set it to 0"
            )
        if not 0 <= config.calendar_hazard_scale < math.inf:
            raise ValueError(
                "calendar_hazard_scale must be finite and positive, or 0 for no calendar term, got "
                f"{config.calendar_hazard_scale}"
            )

    def forward(self, idx: torch.Tensor, *args, **kwargs) -> HazardOutput:
        """`GPT.forward`, with the calendar profiles alongside the head's output.

        The profiles leave through `forward` rather than being read off the module by
        `compute_loss`: under FSDP, parameters are only whole during the forward pass.
        """
        out = super().forward(idx, *args, **kwargs)
        return HazardOutput(out, None if self.calendar is None else self.calendar())

    @staticmethod
    def compute_loss(output: HazardOutput, batch: dict[str, torch.Tensor], config: Config) -> dict[str, torch.Tensor]:
        """`loss` is the sum of `loss_ce` and `loss_dt` with equal weight, as in `Delphi.compute_loss`.

        See `chunked_piecewise_hazard_nll`.
        """
        if not isinstance(output, HazardOutput):
            raise TypeError(f"PiecewiseHazardDelphi returns a HazardOutput, got {type(output).__name__}")
        losses = chunked_piecewise_hazard_nll(
            output.log_hazard,
            age=batch["age"],
            targets=batch["targets"],
            targets_age=batch["targets_age"],
            pad_mask=batch["pad_mask"],
            hazard_bins=config.hazard_bins,
            attn_mask=batch.get("attn_mask"),
            log_calendar=output.log_calendar,
            birthdate=batch.get("birthdate"),
        )
        return {"loss": losses["loss_ce"] + losses["loss_dt"], **losses}
