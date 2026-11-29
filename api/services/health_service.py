from api.services.history_service import check_history_database


def health_status() -> dict[str, str]:
    return {
        "status": "ok",
        "database": "connected" if check_history_database() else "unavailable",
    }
