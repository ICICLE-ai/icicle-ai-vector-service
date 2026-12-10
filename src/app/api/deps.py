"""FastAPI dependencies. Tests override ``get_services`` to inject a store."""

from __future__ import annotations

from fastapi import Depends, Request

from ..core.security import UserContext, get_current_user
from ..domain.models import Owner
from ..services.container import Services


def get_services(request: Request) -> Services:
    return request.app.state.services


async def get_owner(user: UserContext = Depends(get_current_user)) -> Owner:
    return Owner.from_context(user)
