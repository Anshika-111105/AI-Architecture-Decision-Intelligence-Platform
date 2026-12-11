from fastapi import APIRouter, Depends
from app.api.deps import current_user
from app.schemas.simulations import SimulationIn, SimulationOut
from app.services.simulation import run_workload

router = APIRouter(prefix="/simulations", tags=["simulations"])


@router.post("/run", response_model=SimulationOut)
def run_simulation(body: SimulationIn, _user=Depends(current_user)):
    result = run_workload(rps=body.rps, concurrency=body.concurrency,
                          replicas=body.replica_count, cpu_limit=body.cpu_limit,
                          memory_limit=body.memory_limit, service_time_ms=body.service_time_ms,
                          duration_seconds=body.duration_seconds, seed=body.seed,
                          database=body.database, cache=body.cache, messaging=body.messaging,
                          network_overhead_ms=body.network_overhead_ms,
                          failure_rate_pct=body.failure_rate_pct, autoscaling=body.autoscaling,
                          max_replicas=body.max_replicas)
    return SimulationOut(seed=body.seed, duration_seconds=body.duration_seconds,
                         offered_rps=body.rps, **result,
                         assumptions=["Poisson arrivals and exponential service times",
                                      "Homogeneous replicas with equal CPU and memory limits",
                                      "Database, cache, messaging, network and failure effects use simplified fixed modifiers",
                                      "Autoscaling is instantaneous and has no warm-up delay",
                                      "Queueing approximation; not a measured benchmark"])
