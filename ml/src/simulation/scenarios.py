import math
from typing import Callable, Dict, Tuple, Any
from ml.src.simulation.schemas import ScenarioType


SCENARIO_CATALOG: Dict[str, Dict[str, Any]] = {
    ScenarioType.STEADY.value: {
        "name": "Steady Baseline Load",
        "description": "Constant Poisson arrival rate at baseline RPS with low burstiness.",
        "default_burstiness": 1.0,
    },
    ScenarioType.GRADUAL_GROWTH.value: {
        "name": "Gradual Traffic Growth",
        "description": "Linearly ramping traffic from 1.0x baseline up to (1 + growth_rate)x over the simulation window.",
        "default_burstiness": 1.1,
    },
    ScenarioType.TRAFFIC_SPIKE.value: {
        "name": "Sudden Traffic Spike (Flash Sale)",
        "description": "Baseline load interrupted by a sharp burst window (30%-60% of duration) at spike_multiplier x RPS.",
        "default_burstiness": 1.6,
    },
    ScenarioType.PEAK_HOUR.value: {
        "name": "Peak-Hour Surge",
        "description": "Smooth bell-shaped surge peaking at spike_multiplier x RPS around the midpoint of the window.",
        "default_burstiness": 1.25,
    },
    ScenarioType.DIURNAL.value: {
        "name": "Diurnal Cycle",
        "description": "Full-cycle sinusoidal day/night load variation oscillating between 0.5x and spike_multiplier x RPS.",
        "default_burstiness": 1.15,
    },
}


def build_scenario_profile(
    scenario_type: ScenarioType,
    base_rps: float,
    duration_sec: float,
    spike_multiplier: float = 2.5,
    growth_rate: float = 0.5,
) -> Tuple[Callable[[float], float], float, str]:
    """
    Returns (rps_at_time_t, burstiness, assumption_note) for the selected scenario.
    """
    base = max(float(base_rps), 0.1)
    dur = max(float(duration_sec), 1.0)
    stype = scenario_type.value if isinstance(scenario_type, ScenarioType) else str(scenario_type).lower()

    if stype == ScenarioType.GRADUAL_GROWTH.value:
        def rps_fn(t: float) -> float:
            progress = min(max(t / dur, 0.0), 1.0)
            return base * (1.0 + growth_rate * progress)

        return (
            rps_fn,
            SCENARIO_CATALOG[ScenarioType.GRADUAL_GROWTH.value]["default_burstiness"],
            f"Scenario 'gradual_growth': RPS ramps linearly from {base:.1f} to {base * (1.0 + growth_rate):.1f} RPS.",
        )

    if stype == ScenarioType.TRAFFIC_SPIKE.value:
        spike_start = 0.30 * dur
        spike_end = 0.60 * dur

        def rps_fn(t: float) -> float:
            if spike_start <= t <= spike_end:
                return base * spike_multiplier
            return base

        return (
            rps_fn,
            SCENARIO_CATALOG[ScenarioType.TRAFFIC_SPIKE.value]["default_burstiness"],
            f"Scenario 'traffic_spike': {spike_multiplier:.1f}x burst ({base * spike_multiplier:.1f} RPS) between {spike_start:.1f}s and {spike_end:.1f}s.",
        )

    if stype == ScenarioType.PEAK_HOUR.value:
        def rps_fn(t: float) -> float:
            progress = min(max(t / dur, 0.0), 1.0)
            wave = math.sin(math.pi * progress)  # 0 -> 1 -> 0
            return base * (1.0 + (spike_multiplier - 1.0) * wave)

        return (
            rps_fn,
            SCENARIO_CATALOG[ScenarioType.PEAK_HOUR.value]["default_burstiness"],
            f"Scenario 'peak_hour': smooth surge peaking at {base * spike_multiplier:.1f} RPS.",
        )

    if stype == ScenarioType.DIURNAL.value:
        def rps_fn(t: float) -> float:
            progress = min(max(t / dur, 0.0), 1.0)
            # Cosine wave from 0.5x trough to spike_multiplier peak
            mid = (0.5 + spike_multiplier) / 2.0
            amp = (spike_multiplier - 0.5) / 2.0
            return base * max(0.2, mid - amp * math.cos(2.0 * math.pi * progress))

        return (
            rps_fn,
            SCENARIO_CATALOG[ScenarioType.DIURNAL.value]["default_burstiness"],
            f"Scenario 'diurnal': cyclic load oscillating between {0.5 * base:.1f} and {spike_multiplier * base:.1f} RPS.",
        )

    # Default: STEADY
    def rps_steady(t: float) -> float:
        return base

    return (
        rps_steady,
        SCENARIO_CATALOG[ScenarioType.STEADY.value]["default_burstiness"],
        f"Scenario 'steady': constant Poisson arrival rate at {base:.1f} RPS.",
    )


def list_scenarios() -> Dict[str, Dict[str, Any]]:
    """Returns metadata for all supported simulation scenarios."""
    return SCENARIO_CATALOG
