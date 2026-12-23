"""API keys: ``Authorization: Bearer maw_...``. Only the SHA-256 hash of a key is stored.

A plain hash is enough because keys are 256 random bits. Password hashing protects guessable secrets.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Annotated
from uuid import UUID

from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine

from maw.api.errors import ApiError
from maw.api.services import ServicesDep
from maw.db.models import ApiKey
from maw.schemas.enums import ApiKeyRole

PREFIX = "maw_"

_GRANTS = {
    ApiKeyRole.SUBMITTER: {ApiKeyRole.SUBMITTER},
    ApiKeyRole.APPROVER: {ApiKeyRole.SUBMITTER, ApiKeyRole.APPROVER},
}
_bearer = HTTPBearer(auto_error=False, description="An API key created with `make api-key`")


@dataclass(frozen=True, slots=True)
class Principal:
    """Who is calling."""

    key_id: UUID
    workspace_id: UUID
    role: ApiKeyRole


def generate_key() -> str:
    return PREFIX + secrets.token_urlsafe(32)


def hash_key(key: str) -> bytes:
    return hashlib.sha256(key.encode()).digest()


async def authenticate(engine: AsyncEngine, key: str) -> Principal | None:
    """None if the key is unknown or revoked."""
    digest = hash_key(key)
    async with engine.connect() as conn:
        row = (
            await conn.execute(
                select(ApiKey.id, ApiKey.workspace_id, ApiKey.role, ApiKey.key_hash).where(
                    ApiKey.key_hash == digest, ApiKey.revoked_at.is_(None)
                )
            )
        ).one_or_none()
    if row is None or not hmac.compare_digest(row.key_hash, digest):
        return None
    return Principal(key_id=row.id, workspace_id=row.workspace_id, role=ApiKeyRole(row.role))


async def is_active(engine: AsyncEngine, key_id: UUID) -> bool:
    query = select(ApiKey.id).where(ApiKey.id == key_id, ApiKey.revoked_at.is_(None))
    async with engine.connect() as conn:
        return (await conn.scalar(query)) is not None


async def get_principal(
    services: ServicesDep, credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)]
) -> Principal:
    principal = None
    if credentials is not None and credentials.credentials.startswith(PREFIX):
        principal = await authenticate(services.engine, credentials.credentials)
    if principal is None:
        message = "missing or invalid API key"
        raise ApiError(401, "unauthorized", message, headers={"WWW-Authenticate": "Bearer"})
    return principal


def _require(role: ApiKeyRole) -> Callable[[Principal], Awaitable[Principal]]:
    async def check(principal: Reader) -> Principal:
        if role not in _GRANTS[principal.role]:
            raise ApiError(403, "forbidden", f"this needs an API key with the {role.value} role")
        return principal

    return check


Reader = Annotated[Principal, Depends(get_principal)]  # any valid key
Submitter = Annotated[Principal, Depends(_require(ApiKeyRole.SUBMITTER))]
Approver = Annotated[Principal, Depends(_require(ApiKeyRole.APPROVER))]
