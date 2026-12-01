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

"""Speech-to-speech: the avatar's speech server (Causeur) as the agent's model
and voice.

``atmee.realtime.RealtimeModel(avatar_id=...)`` hears the user, decides when
their turn is over and answers in the avatar's persona and voice, while the
agent's tools run in the agent. Causeur speaks LiveKit's GPT-Live protocol,
so the model is LiveKit's GPT-Live engine pointed at it: each connection
reserves its own speech session (``POST /v1/speech_sessions``) and sends only
what a public session takes (no voice, the avatar's is used; no backend
model). The agent holds the conversation: a session that runs its length,
or a dropped connection, is followed by a new one seeded from it.

With an :class:`~livekit.plugins.atmee.AvatarSession` of the same avatar it
also has a face: the session is linked to the avatar session, Causeur's
avatar2 directs the face for its own words, and its sealed prompts are
relayed to the renderer.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import time
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import aiohttp

from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectionError,
    APIConnectOptions,
    APIError,
    NotGivenOr,
    llm,
    utils,
)
from livekit.agents.llm._realtime import gpt_live as _engine, gpt_live_types as types

from ._live import MAX_RETRIES, RENEW_REASONS, RETRY_REASONS, RETRY_WINDOW
from .api import AtmeeAPI
from .log import logger

if TYPE_CHECKING:
    from .avatar import AvatarSession

SAMPLE_RATE = _engine.SAMPLE_RATE
# What a public speech session takes at its start.
_MAX_HISTORY_ITEMS = 50
_MAX_HISTORY_CHARS = 32000
_MAX_INSTRUCTIONS_CHARS = 8000
# A new session is sent at most this much of the audio queued while there was
# none: it drops audio more than 2 s ahead of real time, so a second leaves
# the live audio after it its headroom.
_MAX_QUEUED_INPUT_SAMPLES = SAMPLE_RATE
# With a face, replies come as fast as the voice makes them (playback-v2) and
# are paced here: released to the agent's output this far ahead of real time,
# so a barge-in drops the rest.
_PLAYBACK_LEAD = 0.2
_FRAME_SAMPLES = SAMPLE_RATE // 50


class RealtimeModel(_engine.GPTLiveModel):
    """Causeur as the agent's model and voice, in ``avatar_id``'s persona and voice."""

    def __init__(
        self,
        *,
        avatar_id: str,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_url: NotGivenOr[str] = NOT_GIVEN,
        settings: dict[str, Any] | None = None,
        language: str | None = None,
        max_session_duration_seconds: int | None = None,
        http_session: aiohttp.ClientSession | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        """
        Args:
            avatar_id: the Atmee avatar whose persona and voice answer. It
                must have a voice.
            api_key: your ``sk_atmee_...`` key; defaults to ``ATMEE_API_KEY``.
            api_url: API base; defaults to ``ATMEE_API_URL`` or the Atmee cloud.
            settings: ``session.start`` fields to pin for every session
                (``persona``, ``facts``, ``welcome``, ...): the client cannot
                change them. See the Atmee speech-session API.
            language: BCP 47 language of the conversation.
            max_session_duration_seconds: the length to ask for each speech
                session (the API's default when not given); the next one
                follows at once, seeded from the conversation.
            http_session: an aiohttp session to reuse; the job's by default.
            conn_options: connection timeout and retries.

        Billed at half a credit a minute of speech.
        """
        if not avatar_id:
            raise ValueError("avatar_id is required")
        self._atmee = AtmeeAPI(
            api_key=api_key, api_url=api_url, conn_options=conn_options, session=http_session
        )
        super().__init__(
            model="causeur",
            delegation="responses",
            api_key="atmee",  # never sent: each connection carries its session's own token
            base_url=self._atmee._api_url,
            http_session=http_session,
            conn_options=conn_options,
        )
        self._avatar_id = avatar_id
        self._settings = settings
        self._language = language
        self._session_seconds = max_session_duration_seconds
        self._provider_label = "Atmee"
        self._face: AvatarSession | None = None
        self._sessions: list[RealtimeSession] = []
        # the emotion the agent asked for last: a new session gets it first
        self._emotion: str | None = None

    @property
    def avatar_id(self) -> str:
        return self._avatar_id

    @property
    def model(self) -> str:
        return "causeur"

    @property
    def provider(self) -> str:
        return "atmee"

    def session(self) -> RealtimeSession:
        session = RealtimeSession(self)
        self._sessions.append(session)
        return session

    async def aclose(self) -> None:
        await super().aclose()
        await self._atmee.aclose()

    def _send_face_event(self, event: dict[str, Any]) -> None:
        """An emotion or gesture event from the AvatarSession, for avatar2."""
        if isinstance(event.get("emotion"), str):
            self._emotion = event["emotion"]
        for session in list(self._sessions):
            session.send_event(event)

    def _attach_face(self, face: AvatarSession | None) -> None:
        """An AvatarSession of this avatar plays this model's voice: its speech
        sessions are linked to it from now on, a session already running
        is replaced once, linked."""
        if face is self._face:
            return
        self._face = face
        if face is None:
            # gone (it closes with the job, often): the next session is not
            # linked, and the one running is left as it is
            return
        for session in list(self._sessions):
            session._relink()


@dataclass
class _Delivery:
    id: int
    playback_id: Any
    start_sample: int
    sent: int = 0
    released: int = 0
    ended: bool = False
    cleared: bool = False
    acked: bool = False
    started: bool = False
    frames: deque[bytes] = field(default_factory=deque)

    def ack(self, status: str, **fields: Any) -> dict[str, Any]:
        return {
            "type": "causeur.playback.ack",
            "status": status,
            "delivery_id": self.id,
            "playback_id": self.playback_id,
            "start_sample": self.start_sample,
            **fields,
        }


class RealtimeSession(_engine.GPTLiveSession):
    def __init__(self, model: RealtimeModel) -> None:
        self._atmee_model = model
        self._closed_reason: str | None = None
        self._connections = 0
        self._retries: deque[float] = deque()
        self._renew_next = False
        self._linked_to: str | None = None
        self._deliveries: dict[int, _Delivery] = {}
        self._playing: deque[_Delivery] = deque()
        self._pacer: asyncio.Task[None] | None = None
        super().__init__(model)

    # --- connecting: one speech session per connection --------------------------

    async def _create_ws_conn(self) -> aiohttp.ClientWebSocketResponse:
        if self._connections:
            reason, self._closed_reason = self._closed_reason, None
            renew, self._renew_next = self._renew_next or reason in RENEW_REASONS, False
            if not renew:
                if reason not in RETRY_REASONS:
                    # a final end, or one this plugin does not know: no new billed session
                    raise APIError(f"the avatar's speech session ended ({reason})", retryable=False)
                if not self._may_retry():
                    raise APIConnectionError(
                        "the avatar's speech server dropped too often; not reconnecting",
                        retryable=False,
                    )
        self._connections += 1
        self._reset_playback()
        face = self._atmee_model._face
        linked = face.session_id if face is not None else None
        info = await self._atmee_model._atmee.create_speech_session(
            self._atmee_model._avatar_id,
            mode="speech" if linked else None,
            avatar_session_id=linked,
            max_duration_seconds=self._atmee_model._session_seconds,
            language=self._atmee_model._language,
            settings=self._atmee_model._settings,
        )
        self._linked_to = info.avatar_session_id
        t0 = time.perf_counter()
        try:
            ws = await asyncio.wait_for(
                self._atmee_model._ensure_http_session().ws_connect(
                    info.url,
                    headers={"Authorization": f"Bearer {info.token}"},
                    protocols=("atmee-live",),
                ),
                self._opts.conn_options.timeout,
            )
        except aiohttp.ClientResponseError as e:
            raise self._create_ws_response_error(e) from None
        except (aiohttp.ClientError, asyncio.TimeoutError):
            raise APIConnectionError("Atmee speech connection error") from None
        self._report_connection_acquired(time.perf_counter() - t0)
        return ws

    def _may_retry(self) -> bool:
        now = time.monotonic()
        while self._retries and now - self._retries[0] > RETRY_WINDOW:
            self._retries.popleft()
        if len(self._retries) >= MAX_RETRIES:
            return False
        self._retries.append(now)
        return True

    def _relink(self) -> None:
        """Replace the session in use by one linked to the face now attached
        (or unlinked, once it is gone): not counted as a retry."""
        face = self._atmee_model._face
        wanted = face.session_id if face is not None else None
        if wanted == self._linked_to or not self._session_start_sent:
            return
        self._renew_next = True
        self.send_event(types.SessionCloseEvent(event_id=utils.shortuuid("relink_")))

    def _session_start_event(self) -> dict[str, Any]:  # type: ignore[override]
        """The engine's start, cut to what a public speech session takes."""
        start = super()._session_start_event().model_dump(exclude_none=True)
        session = start["session"]
        session["model"] = "causeur"
        session["audio"] = {"format": {"type": "audio/pcm", "rate": SAMPLE_RATE}}
        delegation = session.get("delegation") or {}
        responses = {
            k: v
            for k, v in (delegation.get("responses") or {}).items()
            if k in ("tools", "tool_choice", "instructions")
        }
        session["delegation"] = {"type": delegation.get("type", "responses")}
        if responses:
            session["delegation"]["responses"] = responses
        session.pop("triggers", None)
        instructions = session.get("instructions")
        if isinstance(instructions, str) and len(instructions) > _MAX_INSTRUCTIONS_CHARS:
            logger.warning(
                "the agent's instructions are longer than a speech session takes; cut",
                extra={"chars": len(instructions), "max": _MAX_INSTRUCTIONS_CHARS},
            )
            session["instructions"] = instructions[:_MAX_INSTRUCTIONS_CHARS]
        if items := session.get("input"):
            session["input"] = _newest(items)
        if self._linked_to:
            # avatar2 places the face's prompts on deliveries
            session["playback_control"] = "playback-v2"
        return start

    def _trim_queued_audio(self) -> None:
        if self._msg_ch.closed:
            return
        queued: list[Any] = []
        while not self._msg_ch.empty():
            queued.append(self._msg_ch.recv_nowait())
        kept: list[Any] = []
        kept_samples = 0
        dropping = False
        for event in reversed(queued):
            if isinstance(event, types.InputAudioAppendEvent):
                samples = len(event.audio) * 3 // 4 // 2
                if dropping or kept_samples + samples > _MAX_QUEUED_INPUT_SAMPLES:
                    dropping = True
                    continue
                kept_samples += samples
            kept.append(event)
        for event in reversed(kept):
            self._msg_ch.send_nowait(event)

    # --- what the server sends ---------------------------------------------------

    def _handle_session_started(self, event: types.SessionStartedEvent) -> None:
        super()._handle_session_started(event)
        emotion = self._atmee_model._emotion
        if emotion is not None and self._linked_to:
            # a new session knows nothing: the emotion held goes first
            self.send_event({"type": "causeur.avatar.event", "emotion": emotion})

    def _handle_session_closed(self, event: types.SessionClosedEvent) -> None:
        self._closed_reason = event.reason or "closed"
        super()._handle_session_closed(event)

    def _handle_event(self, event: dict[str, Any]) -> None:
        kind = event.get("type", "")
        if kind == "causeur.avatar.prompt":
            face = self._atmee_model._face
            if face is not None:
                face._relay_prompt(event.get("blob"))
        elif kind == "causeur.playback.start":
            delivery_id = event.get("delivery_id")
            if isinstance(delivery_id, int):
                self._deliveries[delivery_id] = opened = _Delivery(
                    id=delivery_id,
                    playback_id=event.get("playback_id"),
                    start_sample=int(event.get("start_sample") or 0),
                )
                self._playing.append(opened)
                self._ensure_pacer()
        elif kind == "causeur.playback.audio":
            delivery = self._delivery(event)
            if delivery is not None and not delivery.cleared:
                with contextlib.suppress(ValueError):
                    pcm = base64.b64decode(str(event.get("delta", "")))
                    delivery.sent += len(pcm) // 2
                    for i in range(0, len(pcm), 2 * _FRAME_SAMPLES):
                        delivery.frames.append(pcm[i : i + 2 * _FRAME_SAMPLES])
                    self._ensure_pacer()
        elif kind == "causeur.playback.end":
            delivery = self._delivery(event)
            if delivery is not None:
                delivery.ended = True
                self._settle(delivery)
        elif kind == "causeur.playback.clear":
            delivery = self._delivery(event)
            if delivery is not None:
                self._clear(delivery)
        elif kind == "causeur.playback.transcript_end":
            # the reply's caption is complete: no silence to wait for
            self._end_speech("assistant")
        elif kind.startswith("causeur."):
            pass  # an extension this model does not use
        else:
            super()._handle_event(event)

    def _delivery(self, event: dict[str, Any]) -> _Delivery | None:
        delivery_id = event.get("delivery_id")
        return self._deliveries.get(delivery_id) if isinstance(delivery_id, int) else None

    # --- pacing a face's replies ---------------------------------------------------

    def _ensure_pacer(self) -> None:
        if self._pacer is None or self._pacer.done():
            self._pacer = asyncio.create_task(self._pace(), name="atmee-realtime-pacer")

    async def _pace(self) -> None:
        clock: float | None = None
        released = 0.0
        while self._playing:
            delivery = self._playing[0]
            if delivery.cleared or (delivery.ended and not delivery.frames):
                self._playing.popleft()
                self._settle(delivery)
                continue
            if not delivery.frames:
                await asyncio.sleep(0.01)
                continue
            now = time.monotonic()
            if clock is None or now - clock > released + _PLAYBACK_LEAD:
                clock, released = now, 0.0  # a gap: start the clock again
            ahead = released - (now - clock)
            if ahead > _PLAYBACK_LEAD:
                await asyncio.sleep(ahead - _PLAYBACK_LEAD)
                continue
            pcm = delivery.frames.popleft()
            samples = len(pcm) // 2
            if not delivery.started:
                delivery.started = True
                self.send_event(delivery.ack("started"))
            frame = rtc.AudioFrame(
                data=pcm, sample_rate=SAMPLE_RATE, num_channels=1, samples_per_channel=samples
            )
            with contextlib.suppress(utils.aio.channel.ChanClosed):
                self._audio_ch.send_nowait(llm.DuplexAudioFrame(frame=frame))
            delivery.released += samples
            released += samples / SAMPLE_RATE

    def _settle(self, delivery: _Delivery) -> None:
        if delivery.acked or delivery.cleared or not delivery.ended or delivery.frames:
            return
        if delivery.released < delivery.sent:
            return
        delivery.acked = True
        if not delivery.started:
            delivery.started = True
            self.send_event(delivery.ack("started"))
        self.send_event(
            delivery.ack(
                "finished",
                played_samples=delivery.sent,
                interrupted=False,
                position_source="renderer_reported",
            )
        )

    def _clear(self, delivery: _Delivery) -> None:
        """The user cut in: drop what is not played yet, and say how much was."""
        delivery.cleared = True
        delivery.frames.clear()
        if delivery.acked:
            return
        delivery.acked = True
        if not delivery.released:
            self.send_event(
                delivery.ack(
                    "finished", played_samples=0, interrupted=True, position_source="not_submitted"
                )
            )
            return
        self.send_event(
            delivery.ack(
                "finished",
                played_samples=delivery.released,
                interrupted=True,
                position_source="renderer_reported",
            )
        )

    def _reset_playback(self) -> None:
        self._deliveries.clear()
        self._playing.clear()

    async def aclose(self) -> None:
        if self._pacer is not None:
            await utils.aio.cancel_and_wait(self._pacer)
        with contextlib.suppress(ValueError):
            self._atmee_model._sessions.remove(self)
        await super().aclose()


def _newest(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The newest of the history a public session takes: 50 items, 32,000
    characters."""
    kept: list[dict[str, Any]] = []
    chars = 0
    for item in reversed(items):
        size = sum(len(str(part.get("text", ""))) for part in item.get("content", []))
        if len(kept) >= _MAX_HISTORY_ITEMS or chars + size > _MAX_HISTORY_CHARS:
            break
        kept.append(item)
        chars += size
    kept.reverse()
    return kept
