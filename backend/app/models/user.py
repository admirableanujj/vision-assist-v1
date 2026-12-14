from dataclasses import dataclass
from typing import Optional

ROLE_OPERATOR = 1
ROLE_ADMIN = 2


@dataclass
class User:
    id: int
    username: str
    role: int = ROLE_OPERATOR
    guid_user: Optional[str] = None
    first_name: Optional[str] = None
    last_name: Optional[str] = None
    email: Optional[str] = None
    is_active: bool = True

    @property
    def is_admin(self) -> bool:
        return self.role == ROLE_ADMIN