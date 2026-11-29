from fastapi import APIRouter

from api.services.health_service import health_status

router = APIRouter(tags=["health"])


@router.get("/health")
def get_health():
    return health_status()
