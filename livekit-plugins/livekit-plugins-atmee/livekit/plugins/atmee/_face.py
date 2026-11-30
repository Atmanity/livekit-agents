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

"""The avatar's face: what the renderer draws, as Causeur directs it.

Causeur's avatar2 module writes every prompt the renderer draws and seals it
for that renderer: the plugin relays the sealed prompts without being able
to read or forge them. The agent asks for an emotion or a gesture with short
events, and reports what the avatar is playing, and avatar2 does the rest.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
from collections.abc import Callable
from typing import Any

from livekit import rtc

from .log import logger

# The emotions an event may set: Causeur's vocabulary, as session_service
# lists it for a conductor step.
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
MAX_GESTURE_CHARS = 200
MAX_GESTURE_SECONDS = 20.0

SEALED_PROMPT_RPC = "avatar.set_sealed_prompt"
SENTENCE_BOUNDARY_RPC = "sentence_boundary.sidecar"
_RPC_TIMEOUT = 5.0
# Causeur's playback clock.
PLAYBACK_RATE = 24000


def emotion_event(emotion: str) -> dict[str, Any]:
    if emotion not in EMOTIONS:
        raise ValueError(f"emotion must be one of: {', '.join(EMOTIONS)}; got {emotion!r}")
    return {"type": "causeur.avatar.event", "emotion": emotion}


def gesture_event(gesture: str, seconds: float | None) -> dict[str, Any]:
    gesture = " ".join(str(gesture).split())
    if not gesture or len(gesture) > MAX_GESTURE_CHARS:
        raise ValueError(f"a gesture is 1 to {MAX_GESTURE_CHARS} characters, got {gesture!r}")
    event: dict[str, Any] = {"type": "causeur.avatar.event", "gesture": gesture}
    if seconds is not None:
        if (
            isinstance(seconds, bool)
            or not isinstance(seconds, (int, float))
            or not math.isfinite(seconds)
            or not 0 < seconds <= MAX_GESTURE_SECONDS
        ):
            raise ValueError(
                f"seconds must be more than 0 and at most {MAX_GESTURE_SECONDS:g}, got {seconds!r}"
            )
        event["seconds"] = seconds
    return event


class PromptRelay:
    """Hands Causeur's sealed prompts to the renderer, one at a time and in
    the order they came, so a late call never overtakes a newer prompt.

    Keeps the latest prompt of each mode, for a replacement renderer, which
    starts with none. A renderer that cannot open sealed prompts answers
    ``UNSUPPORTED_METHOD``: the relay then logs once and stops, and the face
    keeps lip-syncing.
    """

    def __init__(self, room: rtc.Room, identity: str) -> None:
        self._room = room
        self._identity = identity
        self._queue: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue()
        self._latest: dict[str, dict[str, Any]] = {}
        self._task: asyncio.Task[None] | None = None
        self._unsupported = False
        self.relayed = 0

    @property
    def unsupported(self) -> bool:
        return self._unsupported

    def prompt(self, blob: Any) -> None:
        """A sealed prompt from Causeur, for the renderer."""
        if not isinstance(blob, dict):
            return
        mode = blob.get("mode")
        if isinstance(mode, str):
            self._latest[mode] = blob
        self._put(SEALED_PROMPT_RPC, blob)

    def boundary(self, record: dict[str, Any]) -> None:
        """Where one stretch of a reply's audio ends (``{segment_id, t}``)."""
        self._put(SENTENCE_BOUNDARY_RPC, record)

    def replay(self) -> None:
        """A replacement renderer: send it the latest prompt of each mode,
        oldest first, and try it even if the last one could not open them."""
        self._unsupported = False
        for blob in sorted(self._latest.values(), key=_order):
            self._put(SEALED_PROMPT_RPC, blob)

    def _put(self, method: str, payload: dict[str, Any]) -> None:
        if self._unsupported and method == SEALED_PROMPT_RPC:
            return
        self._queue.put_nowait((method, payload))
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run(), name="atmee-prompt-relay")

    async def _run(self) -> None:
        while not self._queue.empty():
            method, payload = self._queue.get_nowait()
            if self._unsupported and method == SEALED_PROMPT_RPC:
                continue
            await self._present()
            try:
                answer = await self._room.local_participant.perform_rpc(
                    destination_identity=self._identity,
                    method=method,
                    payload=json.dumps(payload),
                    response_timeout=_RPC_TIMEOUT,
                )
            except rtc.RpcError as e:
                if e.code == rtc.RpcError.ErrorCode.UNSUPPORTED_METHOD:
                    if method == SEALED_PROMPT_RPC:
                        self._unsupported = True
                        logger.warning(
                            "the atmee renderer cannot open sealed prompts; the avatar "
                            "lip-syncs without emotions or gestures"
                        )
                    continue
                logger.debug(
                    "atmee renderer call failed", extra={"method": method, "error": str(e)}
                )
                continue
            except Exception as e:
                logger.debug(
                    "atmee renderer call failed", extra={"method": method, "error": str(e)}
                )
                continue
            if method == SEALED_PROMPT_RPC:
                self.relayed += 1
                with contextlib.suppress(TypeError, ValueError, AttributeError):
                    reply = json.loads(answer)
                    if reply.get("accepted") is False:
                        logger.debug(
                            "atmee renderer refused a sealed prompt",
                            extra={"reason": reply.get("reason")},
                        )

    async def _present(self) -> None:
        """Wait until the renderer is in the room: a call to nobody fails."""
        participants = getattr(self._room, "remote_participants", None) or {}
        if self._identity in participants:
            return
        joined: asyncio.Future[None] = asyncio.get_running_loop().create_future()

        def on_connected(participant: rtc.RemoteParticipant) -> None:
            if participant.identity == self._identity and not joined.done():
                joined.set_result(None)

        self._room.on("participant_connected", on_connected)
        try:
            participants = getattr(self._room, "remote_participants", None) or {}
            if self._identity not in participants:
                await joined
        finally:
            self._room.off("participant_connected", on_connected)

    async def aclose(self) -> None:
        task, self._task = self._task, None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task


def _order(blob: dict[str, Any]) -> tuple[int, int]:
    session, seq = blob.get("session"), blob.get("seq")
    return (
        session if isinstance(session, int) else 0,
        seq if isinstance(seq, int) else 0,
    )


class PlaybackReport:
    """What the avatar plays, as Causeur's playback-v2 acknowledgments: the
    renderer's receipts for the agent's own audio, numbered here."""

    def __init__(self, send: Callable[[dict[str, Any]], Any]) -> None:
        self._send = send
        self._delivery = 0
        self._open = False

    def started(self) -> None:
        self._delivery += 1
        self._open = True
        self._send(self._ack("started"))

    def finished(self, position: float, interrupted: bool) -> None:
        if not self._open:
            return
        self._open = False
        self._send(
            self._ack(
                "finished",
                played_samples=max(0, round(position * PLAYBACK_RATE)),
                interrupted=bool(interrupted),
                position_source="renderer_reported",
            )
        )

    def _ack(self, status: str, **fields: Any) -> dict[str, Any]:
        return {
            "type": "causeur.playback.ack",
            "status": status,
            "delivery_id": self._delivery,
            "playback_id": f"agent-{self._delivery}",
            "start_sample": 0,
            **fields,
        }
