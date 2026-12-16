import os
from typing import List, Dict, Any

_env_zones = os.getenv("DEFAULT_ZONES", "")
DEFAULT_ZONES: tuple[str, ...] = (
    tuple(z.strip() for z in _env_zones.split(",") if z.strip())
    if _env_zones.strip()
    else (
        "Zone 1: Main Living Zone",
        "Zone 2: Master Bedroom",
        "Zone 3: Kitchen Zone",
    )
)


def seed_default_zones(cur, user_id: int, actor_username: str = "system") -> List[Dict[str, Any]]:
    """Inserts starter zones for a user within an active DB cursor transaction."""
    created_zones: List[Dict[str, Any]] = []
    for zone_name in DEFAULT_ZONES:
        cur.execute(
            """
            INSERT INTO zones (name, user_id)
            VALUES (%s, %s)
            RETURNING id, name, user_id;
            """,
            (zone_name, user_id),
        )
        row = cur.fetchone()
        if row:
            created_zones.append(dict(row))
    return created_zones