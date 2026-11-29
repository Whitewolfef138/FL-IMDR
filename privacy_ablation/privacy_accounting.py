"""RDP accounting for full-participation Gaussian risk-model releases.

The accountant protects the transcript of global risk-model broadcasts under
replacement of one patient's complete trajectory. It uses the conservative
sensitivity 2C of the aggregate under a fixed previous broadcast. Other market
outputs, private curator inputs, and the Gaussian noise state are outside this
transcript. See Mironov (2017), Propositions 1, 3 and 7.
"""

from dataclasses import dataclass
import math
from operator import index
from typing import Iterable


def _integer(name: str, value: int, minimum: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    try:
        result = index(value)
    except TypeError:
        raise ValueError(f"{name} must be an integer of at least {minimum}") from None
    if result < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return result


def _validate_privacy_parameters(clip_norm: float, delta: float) -> None:
    if not math.isfinite(clip_norm) or clip_norm <= 0:
        raise ValueError("clip_norm must be finite and positive")
    if not math.isfinite(delta) or not 0 < delta < 1:
        raise ValueError("delta must lie strictly between zero and one")


def scheduled_release_count(market_rounds: int, release_every: int) -> int:
    """Count scheduled releases at multiples of the positive round interval."""
    horizon = _integer("market_rounds", market_rounds, 0)
    interval = _integer("release_every", release_every, 1)
    return horizon // interval


def calibrate_noise_std(target_epsilon: float, *, clip_norm: float, delta: float,
                        release_count: int) -> float:
    """Invert the continuous-order RDP bound for the Gaussian standard deviation."""
    _validate_privacy_parameters(clip_norm, delta)
    count = _integer("release_count", release_count, 1)
    if not math.isfinite(target_epsilon) or target_epsilon <= 0:
        raise ValueError("target_epsilon must be finite and positive")

    log_delta_inverse = -math.log(delta)
    # The composed RDP cost at order alpha is alpha times rho. Minimizing
    # alpha*rho + log(1/delta)/(alpha-1) gives rho + 2*sqrt(rho*log(1/delta)).
    # This expression for sqrt(rho) avoids cancellation for small epsilon.
    sqrt_rho = target_epsilon / (
        math.sqrt(log_delta_inverse + target_epsilon) + math.sqrt(log_delta_inverse)
    )
    if sqrt_rho == 0:
        raise ValueError("Calibrated noise standard deviation exceeds numeric range")
    noise_std = clip_norm * (math.sqrt(2 * count) / sqrt_rho)
    if not math.isfinite(noise_std) or noise_std <= 0:
        raise ValueError("Calibrated noise standard deviation is outside numeric range")
    return noise_std


@dataclass(frozen=True)
class PrivacyAccountant:
    """Account for a fixed, full-participation release schedule without amplification."""

    clip_norm: float
    noise_std: float
    delta: float
    release_every: int
    market_rounds: int
    sampling_rate: float = 1.0

    def __post_init__(self) -> None:
        _validate_privacy_parameters(self.clip_norm, self.delta)
        if not math.isfinite(self.noise_std) or self.noise_std < 0:
            raise ValueError("noise_std must be finite and nonnegative")
        if self.sampling_rate != 1.0:
            raise ValueError("This accountant requires full participation (sampling_rate=1)")
        scheduled_release_count(self.market_rounds, self.release_every)

    @property
    def release_count(self) -> int:
        return scheduled_release_count(self.market_rounds, self.release_every)

    @property
    def release_months(self) -> tuple[int, ...]:
        """The one-based month at which each release must occur."""
        return tuple(range(self.release_every, self.market_rounds + 1, self.release_every))

    @property
    def epsilon(self) -> float:
        """The cumulative epsilon after completing the validated schedule."""
        return self.epsilon_for_releases(self.release_count)

    def epsilon_for_releases(self, release_count: int) -> float:
        count = _integer("release_count", release_count, 0)
        if count > self.release_count:
            raise ValueError("The release count exceeds the configured schedule")
        if count == 0:
            return 0.0
        if self.noise_std == 0:
            return math.inf
        sqrt_rho = (self.clip_norm / self.noise_std) * math.sqrt(2 * count)
        return sqrt_rho * (sqrt_rho + 2 * math.sqrt(-math.log(self.delta)))

    def validate_release_months(self, months: Iterable[int]) -> None:
        """Check the realized release history against the schedule, including order."""
        actual = tuple(_integer("release month", month, 1) for month in months)
        if actual != self.release_months:
            raise ValueError(f"Expected releases at {self.release_months}, got {actual}")
