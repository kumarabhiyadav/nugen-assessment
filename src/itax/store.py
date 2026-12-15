"""Chat history in MongoDB.

One document per exchange, keyed by an anonymous browser `session_id` (a UUID the frontend
keeps in localStorage). No login, so we store no personal data: client IPs are hashed only
to spot abuse, and documents expire after HISTORY_TTL_DAYS via a TTL index.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from typing import Any, Protocol

import structlog
from pymongo import ASCENDING, DESCENDING, AsyncMongoClient

log = structlog.get_logger(__name__)
HISTORY_TTL_DAYS = 90


class HistoryStore(Protocol):
    async def start(self) -> None: ...
    async def close(self) -> None: ...
    async def save(
        self,
        session_id: str,
        kind: str,
        request: dict[str, Any],
        response: dict[str, Any],
        client_ip: str | None,
    ) -> None: ...
    async def list(self, session_id: str, limit: int) -> list[dict[str, Any]]: ...
    async def clear(self, session_id: str) -> int: ...


class MongoHistory:
    def __init__(self, uri: str, db: str = "itax") -> None:
        self._client: AsyncMongoClient[dict[str, Any]] = AsyncMongoClient(
            uri, serverSelectionTimeoutMS=5000, appname="itax-copilot"
        )
        self._col = self._client[db]["chat_history"]

    async def start(self) -> None:
        await self._col.create_index([("session_id", ASCENDING), ("created_at", DESCENDING)])
        await self._col.create_index("created_at", expireAfterSeconds=HISTORY_TTL_DAYS * 86400)

    async def close(self) -> None:
        await self._client.close()

    async def save(
        self,
        session_id: str,
        kind: str,
        request: dict[str, Any],
        response: dict[str, Any],
        client_ip: str | None,
    ) -> None:
        doc = {
            "session_id": session_id,
            "kind": kind,
            "request": request,
            "response": response,
            "client": hashlib.sha256(client_ip.encode()).hexdigest()[:16] if client_ip else None,
            "created_at": datetime.now(UTC),
        }
        try:
            await self._col.insert_one(doc)
        except Exception as exc:  # history must never break answering
            log.warning("history.save_failed", error=str(exc))

    async def list(self, session_id: str, limit: int) -> list[dict[str, Any]]:
        cursor = (
            self._col.find({"session_id": session_id}, {"_id": 0, "client": 0})
            .sort("created_at", DESCENDING)
            .limit(limit)
        )
        return [doc async for doc in cursor]

    async def clear(self, session_id: str) -> int:
        res = await self._col.delete_many({"session_id": session_id})
        return res.deleted_count


class MemoryHistory:
    """Used when MONGODB_URI is not set (tests, local hacking)."""

    def __init__(self) -> None:
        self._docs: list[dict[str, Any]] = []

    async def start(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def save(
        self,
        session_id: str,
        kind: str,
        request: dict[str, Any],
        response: dict[str, Any],
        client_ip: str | None,
    ) -> None:
        self._docs.append(
            {
                "session_id": session_id,
                "kind": kind,
                "request": request,
                "response": response,
                "created_at": datetime.now(UTC),
            }
        )

    async def list(self, session_id: str, limit: int) -> list[dict[str, Any]]:
        mine = [d for d in self._docs if d["session_id"] == session_id]
        return list(reversed(mine))[:limit]

    async def clear(self, session_id: str) -> int:
        before = len(self._docs)
        self._docs = [d for d in self._docs if d["session_id"] != session_id]
        return before - len(self._docs)
