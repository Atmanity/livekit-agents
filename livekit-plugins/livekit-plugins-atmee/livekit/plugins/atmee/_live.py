# Copyright 2026 Atmanity
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""A connection to an avatar's speech server (Causeur) that outlives its
speech sessions.

A speech session admits one connection, once, and keeps nothing the
conversation needs: the agent holds the state. So resuming is reconnecting.
:class:`CauseurLink` reserves a speech session (``POST /v1/speech_sessions``),
connects to it, starts it, hands its events on, and when it ends or drops
reserves the next one and starts it the same way. A session that ran its
length is renewed at once; a dropped connection and the server's own trouble
are retried at most 3 times in 10 minutes, since each new session is billed
even if it drops at once; a final end stops it.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections import deque
from collections.abc import Awaitable, Callable
from typing import Any

import aiohttp

from .api import AtmeeAPI, AtmeeException, SpeechSessionInfo, SpeechSessionMode
from .log import logger

# A session that ran its length: the next one is reserved at once.
RENEW_REASONS = frozenset({"expired", "max_duration"})
# The server's own trouble, and a dropped connection (None): retried, capped.
RETRY_REASONS = frozenset({None, "server_error", "drained", "stt_disconnected", "disconnect"})
# At most this many retries in the window, together.
MAX_RETRIES = 3
RETRY_WINDOW = 600.0
# How long a connection may take to be started.
START_TIMEOUT = 15.0
# Events sent while no connection is open, kept for the next one (oldest dropped).
MAX_PENDING = 64

EventHandler = Callable[[dict[str, Any]], Awaitable[None] | None]


class CauseurLink:
    """One logical connection to Causeur, carried over speech sessions.

    ``start_fields`` gives the ``session.start`` body for each new session;
    ``on_open`` runs once a session started and before the events sent
    meanwhile go out (to send the state the new session needs first);
    ``on_event`` gets every server event; ``on_stop`` is called once, with
    the reason, when no further session will be reserved.
    """

    def __init__(
        self,
        api: AtmeeAPI,
        avatar_id: str,
        *,
        mode: SpeechSessionMode | None,
        name: str,
        avatar_session_id: Callable[[], str | None] = lambda: None,
        max_duration_seconds: Callable[[], int | None] = lambda: None,
        start_fields: Callable[[], dict[str, Any]] = lambda: {},
        settings: dict[str, Any] | None = None,
        on_open: Callable[[SpeechSessionInfo, dict[str, Any]], Awaitable[None]] | None = None,
        on_event: EventHandler | None = None,
        on_stop: Callable[[str | None], None] | None = None,
    ) -> None:
        self._api = api
        self._avatar_id = avatar_id
        self._mode: SpeechSessionMode | None = mode
        self._name = name
        self._avatar_session_id = avatar_session_id
        self._max_duration_seconds = max_duration_seconds
        self._start_fields = start_fields
        self._settings = settings
        self._on_open = on_open
        self._on_event = on_event
        self._on_stop = on_stop
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._pending: deque[dict[str, Any]] = deque(maxlen=MAX_PENDING)
        self._retries: deque[float] = deque()
        self._task: asyncio.Task[None] | None = None
        self._ending: set[asyncio.Task[None]] = set()
        self._closed = False
        self._opened = asyncio.Event()
        self.info: SpeechSessionInfo | None = None
        """The speech session in use, while one is."""
        self.stopped_reason: str | None = None

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    @property
    def is_open(self) -> bool:
        return self._ws is not None and not self._ws.closed

    def start(self) -> None:
        if self._task is None and not self._closed:
            self._task = asyncio.create_task(self._run(), name=f"atmee-{self._name}")

    async def wait_open(self, timeout: float | None = None) -> bool:
        """Whether a session is open now, or opens within ``timeout``."""
        if self.is_open:
            return True
        try:
            await asyncio.wait_for(self._opened.wait(), timeout)
        except asyncio.TimeoutError:
            return False
        return self.is_open

    async def send(self, event: dict[str, Any], *, keep: bool = True) -> bool:
        """Send ``event`` now, or with ``keep``, once the next session opens.
        Returns whether it went now."""
        ws = self._ws
        if ws is not None and not ws.closed:
            try:
                await ws.send_str(json.dumps(event))
                return True
            except (ConnectionError, aiohttp.ClientError, RuntimeError):
                pass  # dropping: the read loop sees it and reconnects
        if keep and not self._closed:
            self._pending.append(event)
        return False

    def drop_pending(self, predicate: Callable[[dict[str, Any]], bool]) -> None:
        """Forget the events kept for the next session that ``predicate``
        picks: their sender sends the next session what it needs itself."""
        kept = [event for event in self._pending if not predicate(event)]
        self._pending.clear()
        self._pending.extend(kept)

    async def reconnect(self) -> None:
        """End the session in use, so the next one is reserved (with the
        avatar session id and settings as they are now). Not counted as a
        retry."""
        ws = self._ws
        if ws is not None and not ws.closed:
            self._renew_next = True
            await ws.close()

    _renew_next = False

    async def aclose(self) -> None:
        self._closed = True
        ws, task = self._ws, self._task
        if ws is not None and not ws.closed:
            with contextlib.suppress(Exception):
                await ws.close()
        if task is not None and task is not asyncio.current_task():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        if self._ending:
            await asyncio.gather(*self._ending, return_exceptions=True)

    # --- the loop ------------------------------------------------------------

    async def _run(self) -> None:
        reason: str | None = None
        try:
            while not self._closed:
                try:
                    reason = await self._one_session()
                except AtmeeException as e:
                    if not e.retryable:
                        logger.warning(
                            "atmee speech session refused; not asking again",
                            extra={"link": self._name, "error": str(e)},
                        )
                        reason = e.code or "refused"
                        break
                    logger.warning(
                        "atmee speech session could not be reserved",
                        extra={"link": self._name, "error": str(e)},
                    )
                    reason = None
                except (aiohttp.ClientError, asyncio.TimeoutError, ConnectionError) as e:
                    logger.warning(
                        "atmee speech connection failed",
                        extra={"link": self._name, "error": str(e)},
                    )
                    reason = None
                if self._closed:
                    break
                if self._renew_next or reason in RENEW_REASONS:
                    self._renew_next = False
                    continue
                if reason not in RETRY_REASONS or not self._may_retry():
                    break
                logger.info(
                    "atmee speech session lost; reconnecting",
                    extra={"link": self._name, "reason": reason},
                )
        finally:
            self.stopped_reason = reason
            self._opened.clear()
            if not self._closed:
                logger.warning(
                    "atmee speech link stopped", extra={"link": self._name, "reason": reason}
                )
                if self._on_stop is not None:
                    self._on_stop(reason)

    def _may_retry(self) -> bool:
        now = asyncio.get_running_loop().time()
        while self._retries and now - self._retries[0] > RETRY_WINDOW:
            self._retries.popleft()
        if len(self._retries) >= MAX_RETRIES:
            return False
        self._retries.append(now)
        return True

    async def _one_session(self) -> str | None:
        """Reserve, connect, start and read one speech session; the reason it
        ended (None for a dropped connection)."""
        info = await self._api.create_speech_session(
            self._avatar_id,
            mode=self._mode,
            avatar_session_id=self._avatar_session_id(),
            max_duration_seconds=self._max_duration_seconds(),
            settings=self._settings,
        )
        self.info = info
        try:
            ws = await self._api._ensure_session().ws_connect(
                info.url,
                headers={"Authorization": f"Bearer {info.token}"},
                protocols=("atmee-live",),
                heartbeat=20.0,
                max_msg_size=4 * 1024 * 1024,
            )
            try:
                await ws.send_str(
                    json.dumps(
                        {
                            "type": "session.start",
                            "session": {"model": "causeur", **self._start_fields()},
                        }
                    )
                )
                started = await asyncio.wait_for(self._started(ws), START_TIMEOUT)
                if started is None:
                    return None
                if started.get("type") == "session.closed":
                    return _reason(started)
                self._ws = ws
                if self._on_open is not None:
                    await self._on_open(info, started)
                while self._pending and not ws.closed:
                    await ws.send_str(json.dumps(self._pending.popleft()))
                self._opened.set()
                return await self._read(ws)
            finally:
                self._ws = None
                self._opened.clear()
                if not ws.closed:
                    await ws.close()
        finally:
            self.info = None
            ending = asyncio.ensure_future(self._end(info))
            self._ending.add(ending)
            ending.add_done_callback(self._ending.discard)

    async def _started(self, ws: aiohttp.ClientWebSocketResponse) -> dict[str, Any] | None:
        async for message in ws:
            if message.type != aiohttp.WSMsgType.TEXT:
                continue
            event = _parse(message.data)
            if event is None:
                continue
            kind = event.get("type")
            if kind in ("session.started", "session.closed"):
                return event
            if kind == "error":
                logger.warning(
                    "atmee speech session refused its start",
                    extra={"link": self._name, "error": _error_text(event)},
                )
                return {"type": "session.closed", "reason": "refused"}
        return None

    async def _read(self, ws: aiohttp.ClientWebSocketResponse) -> str | None:
        async for message in ws:
            if message.type != aiohttp.WSMsgType.TEXT:
                continue
            event = _parse(message.data)
            if event is None:
                continue
            if event.get("type") == "session.closed":
                return _reason(event)
            if event.get("type") == "error":
                logger.warning(
                    "atmee speech server error",
                    extra={"link": self._name, "error": _error_text(event)},
                )
            if self._on_event is not None:
                try:
                    result = self._on_event(event)
                    if result is not None:
                        await result
                except Exception:
                    logger.exception("atmee speech event handler failed")
        return None

    async def _end(self, info: SpeechSessionInfo) -> None:
        # a session started with a mode or a link stops billing at once
        try:
            await self._api.end_speech_session(info.session_id)
        except Exception as e:
            logger.debug(
                "could not end an atmee speech session",
                extra={"session_id": info.session_id, "error": str(e)},
            )


def _parse(data: Any) -> dict[str, Any] | None:
    try:
        event = json.loads(data)
    except (TypeError, ValueError):
        return None
    return event if isinstance(event, dict) else None


def _reason(event: dict[str, Any]) -> str | None:
    reason = event.get("reason")
    return reason if isinstance(reason, str) and reason else "closed"


def _error_text(event: dict[str, Any]) -> str:
    error = event.get("error")
    if isinstance(error, dict):
        return str(error.get("message") or error.get("code") or error)
    return str(error or event.get("message") or "")
