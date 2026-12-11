from types import SimpleNamespace
from fastapi import APIRouter, Depends
from app.api.deps import current_user
from app.schemas.what_if import WhatIfIn, WhatIfOut
from app.services.predictions import predict_architecture

router = APIRouter(prefix="/what-if", tags=["what-if"])


@router.post("", response_model=WhatIfOut)
def run_what_if(body: WhatIfIn, _user=Depends(current_user)):
    scenario = body.scenario
    config = {
        "architecture_id": "what-if-scenario",
        "architecture_pattern": "microservices",
        "service_count": 3,
        "replica_count": scenario.replica_count,
        "cpu_limit": scenario.cpu_limit,
        "memory_limit": scenario.memory_limit,
        "database": scenario.database,
        "cache": scenario.cache,
        "messaging": scenario.messaging,
        "api_style": "rest",
        "deployment": "kubernetes",
        "cloud": scenario.cloud,
    }
    arch = SimpleNamespace(name="what-if-scenario", config=config, nodes=[], edges=[])
    requirements = {
        "rps": scenario.rps,
        "peak_rps": scenario.rps,
        "concurrency": scenario.concurrency,
        "data_size": scenario.data_size,
        "read_write_ratio": scenario.read_write_ratio,
    }
    prediction = predict_architecture(arch, requirements)
    return WhatIfOut(scenario=scenario, predictions=prediction.predictions)
