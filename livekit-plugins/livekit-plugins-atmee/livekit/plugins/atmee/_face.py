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

"""The avatar's face: the agent's emotion and gesture events, the sealed
prompts Causeur writes from them, and their relay to the renderer.

Causeur's avatar2 writes every prompt the renderer draws, and seals it with
the key session_service gave the avatar session's renderer. The plugin relays
the sealed blobs unread, one at a time and in order, on the renderer's
``avatar.set_sealed_prompt`` RPC, and keeps the latest of each mode for a
replacement renderer. A renderer that cannot open them answers
``UNSUPPORTED_METHOD``: the relay then stops, with one warning, and the face
only lip-syncs.
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import time
from collections import deque
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

import aiohttp

from livekit import rtc
from livekit.agents import APIError, utils

from .api import AtmeeAPI, AtmeeException, AtmeeStatusError, SpeechMode, SpeechSessionInfo
from .log import logger

# The emotions an avatar shows, as avatar2 takes them.
EMOTIONS: tuple[str, ...] = (
    "neutral",
    "calm",
    "thoughtful",
    "curious",
    "amused",
    "playful",
    "warm",
    "happy",
    "excited",
    "proud",
    "grateful",
    "relieved",
    "hopeful",
    "impressed",
    "determined",
    "surprised",
    "confused",
    "skeptical",
    "embarrassed",
    "shy",
    "apologetic",
    "nervous",
    "afraid",
    "worried",
    "sympathetic",
    "sad",
    "disappointed",
    "tired",
    "bored",
    "frustrated",
    "annoyed",
    "angry",
    "disgusted",
)
# The longest gesture an event may name, and how long it may last (seconds).
MAX_GESTURE_CHARS = 200
MAX_GESTURE_SECONDS = 20.0

AVATAR_EVENT = "causeur.avatar.event"
PROMPT_EVENT = "causeur.avatar.prompt"
SEALED_PROMPT_RPC = "avatar.set_sealed_prompt"
# The rate of Causeur's playback positions (playback-v2), in samples a second.
PLAYBACK_RATE = 24000
# How long a renderer may take to start a reply it could have started (a
# second of its audio, or all of it, handed on) before it is taken as stuck:
# a start normally takes 1.1 to 1.3 s.
STALL_TIMEOUT = 5.0

# Why a speech session closes (the speech server's `session.closed` reason),
# and what the conversation does then. A session that ran its length goes on
# in a new one; one dropped by the server may, a few times; any other end (a
# usage limit, the balance, an end through the API, a refused start) is final:
# reserving another would bill a session the same end awaits.
CONTINUE_REASONS = frozenset({"expired", "max_duration"})
TRANSIENT_REASONS = frozenset({"server_error", "drained", "stt_disconnected"})
MAX_TRANSIENT = 3
TRANSIENT_WINDOW = 600.0

# How long the relay waits for one RPC's answer.
_RPC_TIMEOUT = 5.0
# The most blobs waiting for the renderer; the oldest go first (each mode's
# latest is kept for a replacement anyway).
_MAX_PENDING_BLOBS = 64
# What a speech session reservation answers that asking again never changes.
_FINAL_RESERVATION = frozenset({"speech_unavailable", "embed_disabled"})
# How long the face connection waits for `session.started`.
_START_TIMEOUT = 15.0


def emotion_event(emotion: str) -> dict[str, Any]:
    """An emotion event, checked as avatar2 checks it."""
    if not isinstance(emotion, str) or emotion not in EMOTIONS:
        raise ValueError(f"emotion must be one of: {', '.join(EMOTIONS)}; got {emotion!r}")
    return {"type": AVATAR_EVENT, "emotion": emotion}


def gesture_event(gesture: str, seconds: float | None = None) -> dict[str, Any]:
    """A gesture event, checked as avatar2 checks it."""
    if not isinstance(gesture, str) or not gesture.strip():
        raise ValueError("gesture must be a few words saying what the avatar does")
    gesture = " ".join(gesture.split())
    if len(gesture) > MAX_GESTURE_CHARS:
        raise ValueError(f"gesture must be at most {MAX_GESTURE_CHARS} characters")
    event: dict[str, Any] = {"type": AVATAR_EVENT, "gesture": gesture}
    if seconds is not None:
        if (
            isinstance(seconds, bool)
            or not isinstance(seconds, int | float)
            or not math.isfinite(seconds)
            or not 0 < seconds <= MAX_GESTURE_SECONDS
        ):
            raise ValueError(
                f"seconds must be more than 0 and at most {MAX_GESTURE_SECONDS:g}; got {seconds!r}"
            )
        event["seconds"] = seconds
    return event


def check_close(reason: str | None, transient_closes: list[float]) -> list[float]:
    """Before reserving another speech session after one closed for
    ``reason`` (None: the connection dropped): the transient closes to keep
    counting, or ``APIError`` when the conversation may not go on."""
    if reason in CONTINUE_REASONS:
        return transient_closes  # ran its length
    if reason is None or reason in TRANSIENT_REASONS:
        # the connection dropped, or the server's own trouble: a new speech
        # session, though not forever, since each is reserved (and a voiced
        # one billed) even if it drops again at once
        now = time.monotonic()
        closes = [t for t in transient_closes if now - t < TRANSIENT_WINDOW] + [now]
        if len(closes) <= MAX_TRANSIENT:
            return closes
        raise APIError(
            f"the Atmee speech connection kept dropping ({reason or 'dropped'})",
            retryable=False,
        )
    # a final end (limit, balance_exhausted, ended_by_caller), or one this
    # plugin does not know: never reserve another session for it
    raise APIError(f"the Atmee speech session ended ({reason})", retryable=False)


def is_blob(blob: Any) -> bool:
    """Whether ``blob`` has the clear fields a sealed prompt has: the plugin
    caches and orders by them, and the renderer checks the rest."""
    return (
        isinstance(blob, dict)
        and blob.get("mode") in ("talking", "listening")
        and type(blob.get("session")) is int
        and type(blob.get("seq")) is int
    )


async def reserve_speech_session(
    api: AtmeeAPI,
    avatar_id: str,
    *,
    mode: SpeechMode | None,
    link: str | None,
    max_duration_seconds: int,
    language: str | None = None,
    settings: dict[str, Any] | None = None,
) -> SpeechSessionInfo:
    """Reserve a speech session of ``mode``, linked to the avatar session
    ``link`` when given. A link that moved on to a replacement follows it,
    and a busy one is asked again; a refusal for want of a free session says
    why."""
    for _ in range(3):
        try:
            info = await api.create_speech_session(
                avatar_id,
                max_duration_seconds=max_duration_seconds,
                language=language,
                settings=settings,
                mode=mode,
                avatar_session_id=link,
            )
        except AtmeeStatusError as e:
            body = e.body if isinstance(e.body, dict) else {}
            replaced_by = body.get("replacedBy")
            if e.code == "avatar_session_replaced" and isinstance(replaced_by, str) and link:
                link = replaced_by  # the chain moved on: link to its holder
                continue
            if e.code == "avatar_session_busy":
                await asyncio.sleep(max(api._conn_options.retry_interval, 0.1))
                continue
            if e.code == "concurrent_session_limit":
                raise AtmeeStatusError(
                    _no_free_session(mode or "speech", linked=bool(link)),
                    status_code=e.status_code,
                    code=e.code,
                    body=e.body,
                    retryable=False,
                ) from e
            raise
        what = mode or "speech"
        if link and info.avatar_session_id != link:
            logger.warning(
                f"the Atmee API did not link the {what} session to the avatar session; "
                "the avatar shows no emotions or gestures",
                extra={"session_id": info.session_id},
            )
        logger.info(
            f"atmee {what} session reserved",
            extra={"session_id": info.session_id, "avatar_session_id": info.avatar_session_id},
        )
        return info
    raise AtmeeException(f"could not link the atmee {mode or 'speech'} session")


def speech_headers(info: SpeechSessionInfo) -> dict[str, str]:
    """The headers of a speech session's websocket."""
    return {"User-Agent": "LiveKit Agents", "Authorization": f"Bearer {info.token}"}


async def end_speech_sessions(api: AtmeeAPI, session_ids: list[str]) -> None:
    """End ``session_ids`` (empty ids are skipped); one that cannot be ended
    is settled by its end time."""
    for session_id in filter(None, session_ids):
        try:
            await api.end_speech_session(session_id)
        except Exception as e:
            logger.debug(
                "could not end an atmee speech session; its end time settles it",
                extra={"session_id": session_id, "error": str(e)},
            )


def check_speech_duration(seconds: int) -> None:
    """Refuse a speech session length outside 60 to 3600 seconds."""
    if not 60 <= int(seconds) <= 3600:
        raise ValueError(f"max_duration_seconds must be between 60 and 3600, got {seconds!r}")


def _no_free_session(mode: str, *, linked: bool) -> str:
    """Why Atmee refused a speech session with ``concurrent_session_limit``."""
    why = (
        f"Atmee refused the {mode} session: the account has no free session (its plan's or "
        "its API key's concurrent-session limit)."
    )
    if linked:
        return why + (
            " A session linked to the avatar's render shares the render's slot, but only two "
            "at a time: end other sessions or raise the limit."
        )
    return why + (
        " This session needs a slot of its own: an AvatarSession of the same avatar in the "
        "agent's session would link it and share its slot."
    )


class PromptRelay:
    """Relays sealed prompts to the renderer, one at a time and in the order
    they came, so a late RPC never overtakes a newer prompt; keeps the latest
    of each mode for a replacement renderer, which starts with none.

    ``renderer_ready`` waits until a renderer is in the room to call. The
    relay stops for good when the renderer answers ``UNSUPPORTED_METHOD``
    (it cannot open sealed prompts), until a replacement renderer comes.
    """

    def __init__(
        self,
        room: rtc.Room,
        renderer_identity: str,
        renderer_ready: Callable[[], Awaitable[None]],
    ) -> None:
        self._room = room
        self._identity = renderer_identity
        self._ready = renderer_ready
        self._latest: dict[str, dict[str, Any]] = {}
        self._pending: deque[dict[str, Any]] = deque(maxlen=_MAX_PENDING_BLOBS)
        self._wake = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._unsupported = False
        self._closed = False

    @property
    def unsupported(self) -> bool:
        """The renderer said it cannot open sealed prompts."""
        return self._unsupported

    def push(self, blob: dict[str, Any]) -> None:
        """Relay ``blob`` after those before it."""
        if self._closed or not is_blob(blob):
            if not self._closed:
                logger.warning("dropping an atmee avatar prompt that is not a sealed blob")
            return
        mode = blob["mode"]
        latest = self._latest.get(mode)
        if latest is None or (blob["session"], blob["seq"]) > (latest["session"], latest["seq"]):
            self._latest[mode] = blob
        if self._unsupported:
            return
        self._pending.append(blob)
        self._start()

    def renderer_replaced(self) -> None:
        """A new renderer is coming under the same identity: it gets the
        latest prompt of each mode first, and is asked again whether it opens
        sealed prompts."""
        if self._closed:
            return
        self._unsupported = False
        cached = sorted(self._latest.values(), key=lambda b: (b["session"], b["seq"]))
        self._pending.clear()
        self._pending.extend(cached)
        if self._pending:
            self._start()

    def forget(self) -> None:
        """Drop the cache and what waits: the prompts were sealed with a key
        the next renderer does not hold."""
        self._latest.clear()
        self._pending.clear()

    def _start(self) -> None:
        self._wake.set()
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run(), name="atmee_prompt_relay")

    async def _run(self) -> None:
        while not self._closed:
            if not self._pending:
                self._wake.clear()
                await self._wake.wait()
                continue
            await self._ready()
            if not self._pending or self._unsupported:
                continue
            blob = self._pending.popleft()
            await self._relay(blob)

    async def _relay(self, blob: dict[str, Any]) -> None:
        try:
            answer = await self._room.local_participant.perform_rpc(
                destination_identity=self._identity,
                method=SEALED_PROMPT_RPC,
                payload=json.dumps(blob),
                response_timeout=_RPC_TIMEOUT,
            )
        except rtc.RpcError as e:
            if e.code == rtc.RpcError.ErrorCode.UNSUPPORTED_METHOD:
                self._unsupported = True
                self._pending.clear()
                logger.warning(
                    "the atmee avatar renderer cannot show emotions or gestures (it does not "
                    "take sealed prompts); the avatar only lip-syncs"
                )
                return
            # the renderer left or did not answer: a replacement gets the
            # latest of each mode anyway
            logger.debug("could not relay an atmee avatar prompt", extra={"error": str(e)})
            return
        except Exception as e:
            logger.debug("could not relay an atmee avatar prompt", extra={"error": str(e)})
            return
        try:
            result = json.loads(answer)
        except (TypeError, ValueError):
            return
        if isinstance(result, dict) and result.get("accepted") is False:
            reason = result.get("reason")
            if reason == "invalid":
                logger.warning(
                    "the atmee avatar renderer refused a sealed prompt as invalid",
                    extra={"mode": blob["mode"], "session": blob["session"], "seq": blob["seq"]},
                )

    async def aclose(self) -> None:
        self._closed = True
        self._pending.clear()
        if self._task is not None:
            await utils.aio.cancel_and_wait(self._task)
            self._task = None


class FaceConnection:
    """A conversation's connection to a Causeur speech session that is not
    speech-to-speech (``render``, ``text``), linked to the avatar session.

    Each connection reserves its own speech session, which admits it once: a
    dropped connection, or one that ran its length, is followed by a new
    session, seeded with what ``on_connected`` returns (what the agent holds,
    sent before anything else; its argument says whether it is a reconnect),
    within the same limits as the speech-to-speech model's reconnects. A
    final end stops it. Messages sent while no connection is up wait for the
    next one, in order.

    ``link`` is the avatar session to link each new speech session to (read
    at each reservation, since a replacement renderer brings a new one).
    ``on_message`` gets every server message the connection does not take
    itself; the sealed prompts go to ``relay``.
    """

    def __init__(
        self,
        api: AtmeeAPI,
        *,
        avatar_id: str,
        mode: SpeechMode,
        link: Callable[[], str | None],
        relay: PromptRelay | None,
        on_message: Callable[[dict[str, Any]], None] | None = None,
        on_connected: Callable[[bool], list[dict[str, Any]]] | None = None,
        on_stopped: Callable[[Exception | None], None] | None = None,
        max_duration_seconds: int = 3600,
        language: str | None = None,
    ) -> None:
        self._api = api
        self._avatar_id = avatar_id
        self._mode: SpeechMode = mode
        self._link = link
        self.relay = relay
        self._on_message = on_message
        self._on_connected = on_connected
        self._on_stopped = on_stopped
        self._max_duration_seconds = max(60, min(3600, int(max_duration_seconds)))
        self._language = language
        self._outbox: deque[dict[str, Any]] = deque()
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._started = False
        self._wake = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._closing: set[asyncio.Task[Any]] = set()
        self._speech_sessions: list[str] = []
        self._transient_closes: list[float] = []
        self._close_reason: str | None = None
        self._restart = False
        self._closed = False
        self.stopped = False
        self.info: SpeechSessionInfo | None = None
        self._warned_face = False
        # counts the connections that started: what was said on one (a
        # delivery's start) means nothing on the next
        self.generation = 0

    @property
    def connected(self) -> bool:
        return self._ws is not None and self._started and not self._ws.closed

    @property
    def speech_session_id(self) -> str | None:
        return next((s for s in reversed(self._speech_sessions) if s), None)

    @property
    def opened(self) -> bool:
        """Whether a speech session is open or being opened: one asked for
        and not stopped."""
        return self._task is not None and not self.stopped

    def start(self) -> None:
        if self._task is None and not self._closed:
            self._task = asyncio.create_task(self._run(), name=f"atmee_{self._mode}_session")

    def send(self, message: dict[str, Any]) -> None:
        """Send ``message`` now, or once a connection is up."""
        if self._closed or self.stopped:
            return
        self._outbox.append(message)
        self._wake.set()
        self.start()

    def send_now(self, message: dict[str, Any]) -> bool:
        """Send ``message`` on the connection up now, if any: one that only
        makes sense on it (a playback receipt). Whether it was sent."""
        if not self.connected:
            return False
        self._outbox.append(message)
        self._wake.set()
        return True

    def drop_queued(self, which: Callable[[dict[str, Any]], bool]) -> None:
        """Drop the messages waiting to be sent that ``which`` picks."""
        kept = [m for m in self._outbox if not which(m)]
        self._outbox.clear()
        self._outbox.extend(kept)

    def reconnect(self) -> None:
        """End this speech session and open a new one, linked anew: the
        renderer changed key, or another face came. One being opened is
        dropped, as it was linked to what was."""
        self._restart = True
        if self._ws is not None and not self._ws.closed:
            # held until done: the loop keeps only a weak reference to a task
            task = asyncio.create_task(self._ws.close())
            self._closing.add(task)
            task.add_done_callback(self._closing.discard)

    async def _run(self) -> None:
        error: Exception | None = None
        try:
            while not self._closed:
                if self._speech_sessions and not self._restart:
                    reason, self._close_reason = self._close_reason, None
                    self._transient_closes = check_close(reason, self._transient_closes)
                ended, self._speech_sessions = self._speech_sessions, []
                await end_speech_sessions(self._api, ended)
                try:
                    ws = await self._connect()
                except (AtmeeException, aiohttp.ClientError, asyncio.TimeoutError) as e:
                    if isinstance(e, AtmeeStatusError) and (
                        e.status_code < 500 or not e.retryable or e.code in _FINAL_RESERVATION
                    ):
                        raise  # refused as asked: asking again changes nothing
                    # the server's trouble or the network's: like a drop
                    logger.warning(
                        f"could not open the atmee {self._mode} session; trying again",
                        extra={"error": str(e)},
                    )
                    self._close_reason = None
                    if not self._speech_sessions:
                        self._speech_sessions.append("")  # counted as a drop next time round
                    await asyncio.sleep(self._api._conn_options.retry_interval)
                    continue
                if ws is None:
                    continue  # relinked while it was reserved: ended next time round
                try:
                    # relinked while it was opened, it is linked to what was:
                    # it is closed, and the next one is linked anew
                    if not self._restart:
                        await self._serve(ws)
                except (AtmeeException, aiohttp.ClientError, ConnectionError) as e:
                    # a session that never started, or a write cut off by the
                    # close: a drop like any other, counted by check_close
                    logger.warning(
                        f"the atmee {self._mode} session dropped; trying again",
                        extra={"error": str(e)},
                    )
                finally:
                    self._ws, self._started = None, False
                    if not ws.closed:
                        await ws.close()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            error = e
            logger.warning(f"the atmee {self._mode} session stopped: {e}")
        finally:
            self.stopped = True
            self._outbox.clear()
            if not self._closed and self._on_stopped is not None:
                self._on_stopped(error)

    async def _connect(self) -> aiohttp.ClientWebSocketResponse | None:
        """The session's connection, started; None when a relink came while
        it was reserved (nothing is opened for it)."""
        # a relink asked for from here on reaches a session linked before it
        self._restart = False
        info = await reserve_speech_session(
            self._api,
            self._avatar_id,
            mode=self._mode,
            link=self._link(),
            max_duration_seconds=self._max_duration_seconds,
            language=self._language,
        )
        self.info = info
        self._speech_sessions.append(info.session_id)
        if self._restart:
            return None
        try:
            ws = await asyncio.wait_for(
                self._api._ensure_session().ws_connect(url=info.url, headers=speech_headers(info)),
                self._api._conn_options.timeout,
            )
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            raise AtmeeException(f"could not connect to the Atmee speech server: {e}") from e
        await ws.send_json({"type": "session.start", "session": {"model": "causeur"}})
        self._ws = ws
        return ws

    async def _serve(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        reader = asyncio.create_task(self._read(ws))
        writer = asyncio.create_task(self._write(ws))
        watchdog = asyncio.create_task(self._watch_start())
        try:
            done, _ = await asyncio.wait(
                {reader, writer, watchdog}, return_when=asyncio.FIRST_COMPLETED
            )
            for task in done:
                task.result()
        finally:
            await utils.aio.cancel_and_wait(reader, writer, watchdog)

    async def _watch_start(self) -> None:
        await asyncio.sleep(_START_TIMEOUT)
        if not self._started:
            raise AtmeeException(f"the atmee {self._mode} session never started")
        await asyncio.Future()  # started: watch no more

    async def _read(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        async for msg in ws:
            if msg.type != aiohttp.WSMsgType.TEXT:
                continue
            try:
                event = json.loads(msg.data)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            kind = event.get("type")
            if kind == "session.started":
                self.generation += 1
                raw = event.get("session")
                extensions = (raw.get("extensions") if isinstance(raw, dict) else None) or []
                if self.info is not None and self.info.avatar_session_id and not self._warned_face:
                    if AVATAR_EVENT not in extensions:
                        self._warned_face = True
                        logger.warning(
                            "Atmee does not direct this avatar's face: it shows no emotions or "
                            "gestures, and only lip-syncs"
                        )
                if self._on_connected is not None:
                    first = self._on_connected(self.generation > 1)
                    self._outbox.extendleft(reversed(first))
                self._started = True
                self._wake.set()
            elif kind == "session.closed":
                self._close_reason = str(event.get("reason") or "") or None
                logger.info(
                    f"atmee {self._mode} session closed", extra={"reason": self._close_reason}
                )
            elif kind == PROMPT_EVENT:
                if self.relay is not None and isinstance(event.get("blob"), dict):
                    self.relay.push(event["blob"])
            elif kind == "error":
                raw = event.get("error")
                error: dict[str, Any] = raw if isinstance(raw, dict) else {}
                logger.warning(
                    f"the atmee {self._mode} session reported an error",
                    extra={"code": error.get("code"), "message": error.get("message")},
                )
            if self._on_message is not None and kind != "session.started":
                self._on_message(event)

    async def _write(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        while True:
            if not self._started or not self._outbox:
                self._wake.clear()
                await self._wake.wait()
                continue
            message = self._outbox[0]
            await ws.send_json(message)
            self._outbox.popleft()

    async def aclose(self) -> None:
        self._closed = True
        if self._task is not None:
            await utils.aio.cancel_and_wait(self._task)
            self._task = None
        if self._ws is not None and not self._ws.closed:
            await self._ws.close()
        self._ws = None
        sessions, self._speech_sessions = self._speech_sessions, []
        await end_speech_sessions(self._api, sessions)


class Delivery:
    """One of Causeur's playback-v2 deliveries: an attempt to play a range of
    a playback (one reply), as the client acknowledges it."""

    def __init__(self, delivery_id: int, playback_id: Any, start_sample: int) -> None:
        self.id = delivery_id
        self.playback_id = playback_id
        self.start_sample = start_sample
        # samples received, whether Causeur said they are all, whether any were
        # handed on to be played, and what the client has said of it
        self.received = 0
        self.handed_on = 0
        self.ended = False
        self.emitted = False
        self.started = False
        self.clearing = False
        self.reported = False
        # a renderer's finish that waits for Causeur's end or clear
        self.held: tuple[int, bool] | None = None
        self.reply_id: str | None = None
        # how much the client said was played, once it said it finished
        self.played: int | None = None
        # waiting for the renderer to start it, past which it is stuck
        self.stall: asyncio.TimerHandle | None = None


class Deliveries:
    """The client side of playback-v2: Causeur's deliveries in, their
    acknowledgments out, within the rules Causeur holds the client to (each
    breach fails its session):

    - a delivery is acknowledged by its own ``delivery_id``, ``playback_id``
      and ``start_sample``;
    - ``finished`` comes only after Causeur's ``end`` or ``clear``;
    - a natural finish plays exactly what was sent; an interrupted one, at
      most that, and only once Causeur cleared it.

    With ``receipts`` (a renderer plays the audio and says where it stopped,
    :meth:`segment_started` and :meth:`segment_finished`), the renderer's
    word is passed on. Without, each delivery is taken as played as soon as
    its audio is handed on: there is nobody to say otherwise. ``cancel`` asks
    Causeur to cut a delivery the renderer was interrupted in, so that the
    finish can follow its clear. ``stalled`` is told of a renderer that does
    not start a delivery it could have (:data:`STALL_TIMEOUT`).

    While the renderer is lost (:meth:`renderer_lost`), what it was given is
    held: once a replacement is in (:meth:`renderer_back`), Causeur is told
    where the lost one last said it was, and sends the rest again to the
    replacement.
    """

    def __init__(
        self,
        send: Callable[[dict[str, Any]], None],
        *,
        cancel: Callable[[Delivery], None] | None = None,
        stalled: Callable[[], None] | None = None,
    ) -> None:
        self._send = send
        self._cancel = cancel
        self._stalled = stalled
        self.receipts = False
        self.lost = False
        self._active: dict[int, Delivery] = {}
        # handed on and not yet said by the renderer to have started, in order
        self._waiting: deque[Delivery] = deque()
        self._playing: deque[Delivery] = deque()

    def set_receipts(self, receipts: bool) -> None:
        """Whether a renderer says where playback stops. Without one any
        more, what waits for its word is settled as handed on."""
        if receipts and self.lost:
            self.renderer_back()  # a replacement is in
        if receipts == self.receipts and not self.lost:
            return
        self.receipts, self.lost = receipts, False
        self._waiting.clear()
        self._playing.clear()
        if receipts:
            return
        for delivery in list(self._active.values()):
            if delivery.reported or not delivery.emitted:
                continue
            if not delivery.started and not delivery.clearing:
                delivery.started = True
                self._ack(delivery, "started")
            if delivery.clearing:
                played = min(delivery.handed_on, delivery.received)
                self._finish(delivery, played, interrupted=True)
            else:
                self._played_out(delivery)

    def reset(self) -> None:
        """A new connection: nothing said on the last one holds."""
        for delivery in self._active.values():
            _unwatch(delivery)
        self._active.clear()
        self._waiting.clear()
        self._playing.clear()

    def renderer_lost(self) -> None:
        """The renderer is gone: hold what it was given until a replacement
        is in, rather than take it as heard."""
        if not self.receipts:
            return
        self.lost = True
        self._waiting.clear()
        self._playing.clear()
        for delivery in self._active.values():
            _unwatch(delivery)

    def renderer_back(self) -> None:
        """A replacement is in: what the lost renderer was given is settled
        where it last said it was (its start), and Causeur sends the rest
        again, to the replacement."""
        if not self.lost:
            return
        self.lost = False
        self._waiting.clear()
        self._playing.clear()
        for delivery in list(self._active.values()):
            if delivery.emitted and not delivery.reported:
                self._finish(delivery, 0, interrupted=True, source="renderer_lost")

    def get(self, delivery_id: Any) -> Delivery | None:
        return self._active.get(delivery_id) if type(delivery_id) is int else None

    def start(self, event: dict[str, Any]) -> Delivery | None:
        delivery_id, playback_id = event.get("delivery_id"), event.get("playback_id")
        start = event.get("start_sample", 0)
        if type(delivery_id) is not int or delivery_id <= 0 or type(start) is not int:
            logger.warning("ignoring an invalid atmee playback start")
            return None
        rate = event.get("sample_rate", PLAYBACK_RATE)
        if rate != PLAYBACK_RATE:
            logger.warning("ignoring an atmee playback at an unexpected rate", extra={"rate": rate})
            return None
        delivery = Delivery(delivery_id, playback_id, start)
        reply_id = event.get("reply_id")
        delivery.reply_id = reply_id if isinstance(reply_id, str) else None
        for previous in list(self._active.values()):
            # Causeur went on without that one's receipt: nothing more for it
            self._forget(previous)
        self._active[delivery_id] = delivery
        return delivery

    def audio(self, event: dict[str, Any]) -> tuple[Delivery, bytes] | None:
        delivery = self.get(event.get("delivery_id"))
        if delivery is None or delivery.reported or delivery.clearing:
            return None
        if event.get("offset_samples") != delivery.received:
            logger.warning("ignoring out-of-order atmee playback audio")
            return None
        try:
            data = base64.b64decode(event.get("delta") or "", validate=True)
        except (ValueError, TypeError):
            return None
        if not data or len(data) % 2:
            return None
        delivery.received += len(data) // 2
        return delivery, data

    def emitted(self, delivery: Delivery, samples: int) -> None:
        """``samples`` more of ``delivery``'s audio were handed on to be played."""
        if delivery.reported:
            return
        delivery.handed_on += samples
        if not delivery.emitted:
            delivery.emitted = True
            if self.receipts:
                self._waiting.append(delivery)
            elif not delivery.clearing:
                delivery.started = True
                self._ack(delivery, "started")
        self._watch(delivery)
        self._played_out(delivery)

    def _watch(self, delivery: Delivery) -> None:
        """Once the renderer could start ``delivery``, give it
        :data:`STALL_TIMEOUT` to."""
        if (
            self._stalled is None
            or not self.receipts
            or self.lost
            or delivery.stall is not None
            or delivery.started
            or delivery.reported
            or delivery.clearing
            or (
                delivery.handed_on < PLAYBACK_RATE
                and not (delivery.ended and delivery.handed_on >= delivery.received)
            )
        ):
            return
        delivery.stall = asyncio.get_running_loop().call_later(
            STALL_TIMEOUT, self._check_stall, delivery
        )

    def _check_stall(self, delivery: Delivery) -> None:
        delivery.stall = None
        if (
            self._stalled is None
            or not self.receipts
            or self.lost
            or delivery.started
            or delivery.reported
            or delivery.clearing
        ):
            return
        logger.warning(
            "the atmee avatar renderer did not start a reply it was given",
            extra={"delivery_id": delivery.id, "after_s": STALL_TIMEOUT},
        )
        self._stalled()

    def _played_out(self, delivery: Delivery) -> None:
        """With nobody to say where playback stops: a delivery Causeur ended
        is played once all of its audio was handed on."""
        if (
            not self.receipts
            and delivery.ended
            and not delivery.clearing
            and delivery.handed_on >= delivery.received
        ):
            self._finish(delivery, delivery.received, interrupted=False)

    def end(self, event: dict[str, Any]) -> Delivery | None:
        delivery = self.get(event.get("delivery_id"))
        if delivery is None or delivery.ended:
            return delivery
        delivery.ended = True
        self._watch(delivery)
        if not self.receipts:
            self._played_out(delivery)
        elif delivery.held is not None and not delivery.held[1]:
            self._finish(delivery, delivery.received, interrupted=False)
        return delivery

    def clear(self, event: dict[str, Any]) -> Delivery | None:
        delivery = self.get(event.get("delivery_id"))
        if delivery is not None and delivery.played is not None and not delivery.clearing:
            # Causeur cut it while its natural finish was on the way: a clear
            # is a barrier that a natural finish does not answer, so it is
            # answered again, interrupted where it ended
            delivery.clearing = True
            self._ack(
                delivery,
                "finished",
                played_samples=delivery.played,
                interrupted=True,
                position_source="renderer_reported",
            )
            return delivery
        if delivery is None or delivery.reported:
            return delivery
        delivery.clearing = True
        if not delivery.emitted:
            self._finish(delivery, 0, interrupted=True, source="not_submitted")
        elif not self.receipts:
            # nobody says where it stopped: what was handed on counts as heard
            self._finish(delivery, min(delivery.handed_on, delivery.received), interrupted=True)
        elif self.lost:
            # no renderer to answer it: cut where the lost one last said
            self._finish(delivery, 0, interrupted=True)
        elif delivery.held is not None:
            self._finish(delivery, delivery.held[0], interrupted=True)
        elif not delivery.started:
            # handed on, but no renderer took it up: nothing of it was heard
            self._finish(delivery, 0, interrupted=True, source="not_submitted")
        # else the renderer's finish, which the clear brings, settles it
        return delivery

    def done(self, delivery: Delivery) -> None:
        """Causeur is done with ``delivery`` (its transcript ended)."""
        self._forget(delivery)

    def segment_started(self) -> None:
        """The renderer started playing a segment: the oldest delivery handed
        on and not yet started."""
        while self._waiting:
            delivery = self._waiting.popleft()
            if delivery.reported:
                continue
            delivery.started = True
            _unwatch(delivery)
            self._playing.append(delivery)
            if not delivery.clearing:
                self._ack(delivery, "started")
            return

    def segment_finished(self, position: float, interrupted: bool) -> None:
        """The renderer stopped the segment it was playing, ``position``
        seconds in."""
        if not any(not d.reported for d in self._playing):
            # it never said the segment started (cleared before it played):
            # the oldest delivery handed on is the one
            while self._waiting and self._waiting[0].reported:
                self._waiting.popleft()
            if self._waiting:
                delivery = self._waiting.popleft()
                delivery.started = True
                self._playing.append(delivery)
                if not interrupted and not delivery.clearing:
                    self._ack(delivery, "started")
        while self._playing:
            delivery = self._playing.popleft()
            if delivery.reported:
                continue
            played = min(delivery.received, max(0, round(position * PLAYBACK_RATE)))
            if not interrupted:
                if delivery.ended:
                    self._finish(delivery, delivery.received, interrupted=False)
                else:
                    delivery.held = (delivery.received, False)
                return
            if delivery.clearing:
                self._finish(delivery, played, interrupted=True)
                return
            # interrupted here, not by Causeur: ask it to cut the delivery,
            # whose clear the finish then answers
            delivery.held = (played, True)
            if self._cancel is not None:
                self._cancel(delivery)
            return

    def _finish(
        self,
        delivery: Delivery,
        played: int,
        *,
        interrupted: bool,
        source: str = "renderer_reported",
    ) -> None:
        if delivery.reported:
            return
        delivery.reported = True
        _unwatch(delivery)
        if not interrupted and played >= delivery.received:
            delivery.played = played
        self._ack(
            delivery,
            "finished",
            played_samples=played,
            interrupted=interrupted or played < delivery.received,
            position_source=source,
        )

    def _ack(self, delivery: Delivery, status: str, **fields: Any) -> None:
        self._send(
            {
                "type": "causeur.playback.ack",
                "delivery_id": delivery.id,
                "playback_id": delivery.playback_id,
                "start_sample": delivery.start_sample,
                "status": status,
                **fields,
            }
        )

    def _forget(self, delivery: Delivery) -> None:
        delivery.reported = True
        _unwatch(delivery)
        self._active.pop(delivery.id, None)


def _unwatch(delivery: Delivery) -> None:
    if delivery.stall is not None:
        delivery.stall.cancel()
        delivery.stall = None


class _Sink(Protocol):
    """What :class:`Player` plays on: the avatar's audio output."""

    async def capture_frame(self, frame: rtc.AudioFrame) -> None: ...

    def flush(self) -> None: ...

    def clear_buffer(self) -> None: ...


_END = object()


class Player:
    """Plays Causeur's speech-mode deliveries on the avatar's audio output
    itself, as Causeur's own LiveKit client does (``PlaybackBridge``): the
    audio never passes through the agent session, whose output stays silent
    while the speech session directs the face. Each delivery is one segment
    of the output: its audio as it comes, flushed at Causeur's ``end``,
    cleared at its ``clear``. ``deliveries`` turns what the renderer says of
    each segment into Causeur's acknowledgments."""

    def __init__(self, deliveries: Deliveries, sink: _Sink | None) -> None:
        self.deliveries = deliveries
        self.sink = sink
        self._queue: asyncio.Queue[tuple[Delivery, Any]] = asyncio.Queue()
        self._open: Delivery | None = None  # captured into the sink, not flushed
        self._last: Delivery | None = None  # the last one handed to the sink
        self._task = asyncio.create_task(self._run(), name="atmee_speech_player")

    def handle(self, event: dict[str, Any]) -> None:
        """One of Causeur's ``causeur.playback.*`` messages."""
        kind = event.get("type", "").removeprefix("causeur.playback.")
        d = self.deliveries
        if kind == "start":
            d.start(event)
        elif kind == "audio":
            got = d.audio(event)
            if got is not None:
                self._queue.put_nowait(got)
        elif kind == "end":
            delivery = d.end(event)
            if delivery is not None and not delivery.reported:
                self._queue.put_nowait((delivery, _END))
        elif kind == "clear":
            delivery = d.get(event.get("delivery_id"))
            if delivery is not None and not delivery.reported and delivery.emitted:
                # flushed or not, what the renderer holds of it goes; its
                # receipt says how much played
                self._cut(delivery if self._open is delivery else None)
            d.clear(event)

    def stop_all(self) -> None:
        """The connection is gone: stop what plays, and forget it."""
        while not self._queue.empty():
            self._queue.get_nowait()
        playing = self._open is not None or (self._last is not None and not self._last.reported)
        if playing:
            self._cut(self._open)
        self._open = self._last = None

    def _cut(self, open_delivery: Delivery | None) -> None:
        """Stop what the renderer plays. A segment still open is ended
        first, as the agent's own playback does on an interruption: the
        renderer drops the rest of a cleared segment, so audio captured into
        it afterwards (the next delivery's) would never be played."""
        if open_delivery is not None and self._open is open_delivery:
            self._open = None
        if self.sink is None:
            return
        if open_delivery is not None:
            self.sink.flush()
        self.sink.clear_buffer()

    async def _run(self) -> None:
        while True:
            delivery, data = await self._queue.get()
            if delivery.reported or delivery.clearing:
                continue
            sink = self.sink
            if sink is None:
                # no renderer: nothing plays it, so it counts as handed on
                if data is not _END:
                    self.deliveries.emitted(delivery, len(data) // 2)
                continue
            try:
                if data is _END:
                    if self._open is delivery:
                        self._open = None
                        sink.flush()
                    continue
                if self._open is not None and self._open is not delivery:
                    # Causeur went on without the last one's end: drop its rest
                    self._cut(self._open)
                self._open = self._last = delivery
                samples = len(data) // 2
                await sink.capture_frame(
                    rtc.AudioFrame(
                        data=data,
                        sample_rate=PLAYBACK_RATE,
                        num_channels=1,
                        samples_per_channel=samples,
                    )
                )
                if not delivery.clearing:
                    self.deliveries.emitted(delivery, samples)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning(
                    "could not play an atmee delivery on the avatar", extra={"error": str(e)}
                )

    async def aclose(self) -> None:
        self.stop_all()
        await utils.aio.cancel_and_wait(self._task)
