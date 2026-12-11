import logging
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy import stats

from ml.src.simulation.schemas import MetricUncertainty

logger = logging.getLogger("ADIP_SimulationWorkload")


class WorkloadGenerator:
    
    def __init__(self, seed: int = 42, read_write_ratio: float = 0.8, burstiness: float = 1.0):
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.read_write_ratio = float(np.clip(read_write_ratio, 0.0, 1.0))
        self.burstiness = max(float(burstiness), 0.1)

    def sample_interarrival_sec(self, instant_rps: float) -> float:
        """
        Samples inter-arrival time in seconds for a target RPS.
        Uses exponential distribution for Poisson arrivals (burstiness == 1.0)
        or Gamma distribution for bursty/heavy-tailed arrivals (burstiness > 1.0).
        """
        rate = max(float(instant_rps), 0.1)
        mean_ia = 1.0 / rate

        if abs(self.burstiness - 1.0) < 1e-6:
            return float(self.rng.exponential(scale=mean_ia))

        # Gamma shape < 1 increases burstiness (higher variance than exponential)
        shape = 1.0 / self.burstiness
        scale = mean_ia / shape
        return float(self.rng.gamma(shape=shape, scale=scale))

    def sample_service_time_ms(self, mean_ms: float, cv: float = 0.35) -> float:
        """
        Samples service processing time (ms) from a Lognormal distribution
        parameterized by mean and coefficient of variation (CV), modeling
        realistic right-skewed latency tails (p95, p99).
        """
        mean_val = max(float(mean_ms), 0.1)
        if cv <= 0.0:
            return mean_val

        sigma2 = np.log(1.0 + (cv ** 2))
        sigma = np.sqrt(sigma2)
        mu = np.log(mean_val) - 0.5 * sigma2
        return float(self.rng.lognormal(mean=mu, sigma=sigma))

    def sample_network_delay_ms(self, hops: int, hop_ms: float = 1.5) -> float:
        """
        Samples total network hop overhead across architecture edges with jitter.
        """
        if hops <= 0 or hop_ms <= 0.0:
            return 0.0
        base = hops * hop_ms
        # Small positive jitter via Gamma distribution
        return float(self.rng.gamma(shape=4.0, scale=base / 4.0))

    def is_read_operation(self) -> bool:
        """Samples whether the request is a read or write using read_write_ratio."""
        return bool(self.rng.random() < self.read_write_ratio)

    def sample_failure(self, failure_prob: float) -> bool:
        """Bernoulli trial for component failure injection."""
        if failure_prob <= 0.0:
            return False
        return bool(self.rng.random() < failure_prob)

    def sample_cache_hit(self, hit_rate: float) -> bool:
        """Bernoulli trial for cache hit vs miss."""
        if hit_rate <= 0.0:
            return False
        if hit_rate >= 1.0:
            return True
        return bool(self.rng.random() < hit_rate)


def compute_uncertainty_summary(values: List[float], confidence: float = 0.95) -> MetricUncertainty:
    """
    Computes mean, sample std, min, max, and SciPy Student-t confidence interval
    across simulation replications (Section 5.3 & 5.4).
    """
    if not values:
        return MetricUncertainty(mean=0.0, std=0.0, ci_lower=0.0, ci_upper=0.0, min_val=0.0, max_val=0.0)

    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    mean_val = float(np.mean(arr))
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))

    if n < 2:
        return MetricUncertainty(
            mean=round(mean_val, 4),
            std=0.0,
            ci_lower=round(mean_val, 4),
            ci_upper=round(mean_val, 4),
            min_val=round(min_val, 4),
            max_val=round(max_val, 4),
        )

    std_val = float(np.std(arr, ddof=1))
    sem = std_val / np.sqrt(n)

    if sem <= 1e-12:
        ci_low, ci_high = mean_val, mean_val
    else:
        ci_low, ci_high = stats.t.interval(confidence, df=n - 1, loc=mean_val, scale=sem)

    return MetricUncertainty(
        mean=round(mean_val, 4),
        std=round(std_val, 4),
        ci_lower=round(float(ci_low), 4),
        ci_upper=round(float(ci_high), 4),
        min_val=round(min_val, 4),
        max_val=round(max_val, 4),
    )
