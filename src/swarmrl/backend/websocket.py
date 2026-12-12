"""Per-application WebSocket connection manager for SwarmRL state streaming."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import Any, Final
from urllib.parse import urlsplit

from fastapi import WebSocket

from swarmrl.backend.schemas import SimulationStateResponse, SimulationStreamMessage

DEFAULT_ALLOWED_WS_ORIGINS: Final[tuple[str, ...]] = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
)
DEFAULT_MAX_WS_CONNECTIONS: Final[int] = 16
DEFAULT_MAX_WS_MESSAGE_BYTES: Final[int] = 4096


def normalize_origin(origin: str) -> str:
    """Validate and normalize an HTTP/HTTPS origin string without wildcards or paths."""
    if not isinstance(origin, str):
        raise TypeError(f"origin must be a str, got {type(origin).__name__}")
    if not origin or any(ch.isspace() for ch in origin):
        raise ValueError("origin must be a non-empty string without whitespace")
    if "*" in origin:
        raise ValueError("wildcard origins are not permitted")

    parsed = urlsplit(origin)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"origin scheme must be http or https, got {parsed.scheme!r}")
    if not parsed.netloc or parsed.username is not None or parsed.password is not None:
        raise ValueError(f"origin must contain a valid host without credentials: {origin!r}")
    if parsed.path or parsed.query or parsed.fragment:
        raise ValueError(f"origin must not include path, query, or fragment: {origin!r}")
    return f"{scheme}://{parsed.netloc.lower()}"


def validate_allowed_origins(origins: Sequence[str] | None) -> frozenset[str]:
    """Validate and normalize a sequence of allowed WebSocket origin strings."""
    raw = DEFAULT_ALLOWED_WS_ORIGINS if origins is None else origins
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise TypeError(
            f"allowed_origins must be a sequence of strings, got {type(raw).__name__}"
        )
    return frozenset(normalize_origin(item) for item in raw)


def is_websocket_origin_allowed(
    origin_header: str | None,
    *,
    allowed_origins: frozenset[str],
    allow_missing_origin: bool = False,
) -> bool:
    """Return True iff the WebSocket handshake Origin header satisfies policy."""
    if origin_header is None or not origin_header.strip():
        return allow_missing_origin
    try:
        normalized = normalize_origin(origin_header)
    except ValueError:
        return False
    return normalized in allowed_origins


class WebSocketConnectionManager:
    """Tracks active WebSocket clients for one FastAPI application instance."""

    def __init__(self, *, max_connections: int = DEFAULT_MAX_WS_CONNECTIONS) -> None:
        if isinstance(max_connections, bool) or not isinstance(max_connections, int):
            raise TypeError(
                f"max_connections must be an int, got {type(max_connections).__name__}"
            )
        if max_connections < 1:
            raise ValueError(f"max_connections must be >= 1, got {max_connections}")
        self._max_connections = max_connections
        self._lock = threading.RLock()
        self._reserved: set[WebSocket] = set()
        self._connections: set[WebSocket] = set()

    @property
    def max_connections(self) -> int:
        """Maximum concurrent WebSocket connections permitted."""
        return self._max_connections

    @property
    def active_count(self) -> int:
        """Number of currently connected WebSocket clients."""
        with self._lock:
            return len(self._connections)

    async def try_connect(self, websocket: WebSocket) -> bool:
        """Atomically reserve a slot, accept ``websocket``, and register it.

        Returns ``False`` without accepting if ``max_connections`` is already reached.
        """
        with self._lock:
            if len(self._connections) + len(self._reserved) >= self._max_connections:
                return False
            self._reserved.add(websocket)

        try:
            await websocket.accept()
        except Exception:
            with self._lock:
                self._reserved.discard(websocket)
            raise

        with self._lock:
            self._reserved.discard(websocket)
            self._connections.add(websocket)
        return True

    async def connect(self, websocket: WebSocket) -> None:
        """Accept and register a WebSocket client; raise if at capacity."""
        if not await self.try_connect(websocket):
            raise RuntimeError(
                f"WebSocket connection limit reached (max_connections={self._max_connections})"
            )

    def disconnect(self, websocket: WebSocket) -> None:
        """Unregister a WebSocket client idempotently."""
        with self._lock:
            self._reserved.discard(websocket)
            self._connections.discard(websocket)

    async def send_state(
        self,
        websocket: WebSocket,
        state: SimulationStateResponse,
    ) -> None:
        """Send a single state snapshot frame to one WebSocket client."""
        payload = SimulationStreamMessage(type="state", state=state).model_dump(
            mode="json"
        )
        await websocket.send_json(payload)

    async def broadcast_state(self, state: SimulationStateResponse) -> None:
        """Broadcast a state snapshot to all connected clients, pruning dead sockets."""
        with self._lock:
            targets = list(self._connections)
        if not targets:
            return

        payload: dict[str, Any] = SimulationStreamMessage(
            type="state",
            state=state,
        ).model_dump(mode="json")

        dead: list[WebSocket] = []
        for ws in targets:
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)

        if dead:
            with self._lock:
                for ws in dead:
                    self._connections.discard(ws)
