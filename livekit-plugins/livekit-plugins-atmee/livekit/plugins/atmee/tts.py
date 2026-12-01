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

"""Text mode: the avatar's speech server (Causeur) as the agent's TTS.

``atmee.TTS(avatar_id=...)`` voices the agent's replies in the avatar's
voice. The agent's LLM may write avatar2's tags in a reply
(``<emotion:amused>``, ``<gesture:waves hello:3>``) and the voice's cues
(``[laughs]``): Causeur strips them from what is said, so they never reach the
captions or the chat history when the session takes its transcript from the
TTS (``use_tts_aligned_transcript=True``), and with an
:class:`~livekit.plugins.atmee.AvatarSession` of the same avatar they become
the face's emotions and gestures.

One text-mode speech session serves the whole conversation: each reply's text
is streamed to it as it is written, and it answers with the reply's audio
(24 kHz), its word timings and, with a face, the sealed prompts the
AvatarSession relays to the renderer.
"""

from __future__ import annotations

import asyncio
import base64
import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import aiohttp

from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectionError,
    APIConnectOptions,
    NotGivenOr,
    tts,
    utils,
)
from livekit.agents.types import TimedString

from ._face import PLAYBACK_RATE
from ._live import CauseurLink
from .api import AtmeeAPI, SpeechSessionInfo

if TYPE_CHECKING:
    from .avatar import AvatarSession

SAMPLE_RATE = PLAYBACK_RATE
# Causeur's limits on what it is sent.
_MAX_DELTA_CHARS = 4000
# How long an interrupted reply waits for the renderer to say where it
# stopped, before answering Causeur's clear with an estimate.
_CLEAR_ANSWER_WAIT = 2.0
# 10 ms of silence: what a reply of tags alone plays.
_SILENCE = bytes(2 * SAMPLE_RATE // 100)
# Tags and voice cues, which are never said as words.
_TAG = re.compile(r"<[^<>]*>|\[[^\[\]]*\]")


@dataclass
class _Delivery:
    id: int
    playback_id: Any
    start_sample: int
    reply: _Reply
    sent: int = 0
    ended: bool = False
    started_at: float | None = None
    cleared: bool = False
    acked: bool = False
    # what the renderer said, when a face plays it
    face_started: bool = False
    face_position: float | None = None
    face_interrupted: bool = False

    def ack(self, status: str, **fields: Any) -> dict[str, Any]:
        return {
            "type": "causeur.playback.ack",
            "status": status,
            "delivery_id": self.id,
            "playback_id": self.playback_id,
            "start_sample": self.start_sample,
            **fields,
        }


@dataclass
class _Reply:
    id: str
    queue: asyncio.Queue[bytes | TimedString | None] = field(default_factory=asyncio.Queue)
    text: list[str] = field(default_factory=list)
    """What was sent of it, tags included."""
    voiced: list[str] = field(default_factory=list)
    """What Causeur said of it, as its word timings name it."""
    input_done: bool = False
    finished: bool = False
    cancelled: bool = False
    deliveries: list[_Delivery] = field(default_factory=list)

    def finish(self) -> None:
        if not self.finished:
            self.finished = True
            self.queue.put_nowait(None)

    def unvoiced(self) -> str:
        """The text still to say: what was sent, past the words said."""
        return _after_said("".join(self.text), "".join(self.voiced))


def _after_said(text: str, said: str) -> str:
    """``text`` (tags included) past the characters of ``said`` (no tags),
    matched on everything but whitespace."""
    target = sum(1 for c in said if not c.isspace())
    if not target:
        return text
    count, i = 0, 0
    while i < len(text) and count < target:
        tag = _TAG.match(text, i)
        if tag is not None:
            i = tag.end()
            continue
        if not text[i].isspace():
            count += 1
        i += 1
    return text[i:]


class TTS(tts.TTS):
    def __init__(
        self,
        *,
        avatar_id: str,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_url: NotGivenOr[str] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        """Causeur, voicing the agent's text in ``avatar_id``'s voice.

        Args:
            avatar_id: the Atmee avatar whose voice speaks. It must have one.
                For the face's emotions and gestures, an AvatarSession of the
                same avatar.
            api_key: your ``sk_atmee_...`` key; defaults to ``ATMEE_API_KEY``.
            api_url: API base; defaults to ``ATMEE_API_URL`` or the Atmee cloud.
            http_session: an aiohttp session to reuse; the job's by default.
            conn_options: retries of the API calls that are safe to repeat.

        Billed at half a credit a minute of speech generated. Pair it with
        ``AgentSession(use_tts_aligned_transcript=True)``, so captions and the
        chat history come from what was said, without tags.
        """
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=True, aligned_transcript=True),
            sample_rate=SAMPLE_RATE,
            num_channels=1,
        )
        if not avatar_id:
            raise ValueError("avatar_id is required")
        self._avatar_id = avatar_id
        self._api = AtmeeAPI(
            api_key=api_key, api_url=api_url, conn_options=conn_options, session=http_session
        )
        self._link: CauseurLink | None = None
        self._replies: dict[str, _Reply] = {}
        self._deliveries: dict[int, _Delivery] = {}
        # deliveries opened, in order, not yet started by the face that plays them
        self._to_start: deque[_Delivery] = deque()
        self._playing: deque[_Delivery] = deque()
        self._face: AvatarSession | None = None
        self._sends: set[asyncio.Task[Any]] = set()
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

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> SynthesizeStream:
        return SynthesizeStream(tts=self, conn_options=conn_options)

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> ChunkedStream:
        return ChunkedStream(tts=self, input_text=text, conn_options=conn_options)

    def prewarm(self) -> None:
        self._ensure_link()

    async def aclose(self) -> None:
        link, self._link = self._link, None
        if link is not None:
            await link.aclose()
        for reply in list(self._replies.values()):
            reply.finish()
        await self._api.aclose()

    # --- the face ------------------------------------------------------------

    def _attach_face(self, face: AvatarSession | None) -> None:
        """An AvatarSession of this avatar plays this TTS's audio: its
        sessions are linked to it from now on, and its receipts are the
        playback state. A session already open is replaced once, linked."""
        if face is self._face:
            return
        self._face = face
        link = self._link
        if face is not None and link is not None and link.is_open:
            task = asyncio.ensure_future(link.reconnect())
            self._sends.add(task)
            task.add_done_callback(self._sends.discard)

    def _send_face_event(self, event: dict[str, Any]) -> None:
        """An emotion or gesture event from the AvatarSession, for avatar2."""
        if isinstance(event.get("emotion"), str):
            self._emotion = event["emotion"]
        self._spawn(self._ensure_link().send(event))

    def _face_started(self) -> None:
        if not self._to_start:
            return
        delivery = self._to_start.popleft()
        delivery.face_started = True
        self._playing.append(delivery)
        if delivery.started_at is None:
            delivery.started_at = time.monotonic()
            self._send(delivery.ack("started"))

    def _face_finished(self, position: float, interrupted: bool) -> None:
        if not self._playing:
            return
        delivery = self._playing.popleft()
        delivery.face_position, delivery.face_interrupted = position, interrupted
        if interrupted and not delivery.cleared and not delivery.reply.cancelled:
            # the agent cut it off: Causeur's clear comes back
            self._cancel(delivery.reply)
        self._settle(delivery)

    # --- the link to Causeur ----------------------------------------------------

    def _ensure_link(self) -> CauseurLink:
        if self._link is None:
            self._link = CauseurLink(
                self._api,
                self._avatar_id,
                mode="text",
                name="text",
                avatar_session_id=self._linked_session,
                start_fields=lambda: {"playback_control": "playback-v2"},
                on_open=self._on_open,
                on_event=self._on_event,
                on_stop=self._on_stop,
            )
            self._link.start()
        return self._link

    def _linked_session(self) -> str | None:
        face = self._face
        return face.session_id if face is not None else None

    async def _on_open(self, info: SpeechSessionInfo, started: dict[str, Any]) -> None:
        # a new session: deliveries are numbered afresh, and the words of a
        # reply that were not said yet go to it
        self._deliveries.clear()
        self._to_start.clear()
        self._playing.clear()
        link = self._link
        if link is None:
            return
        if self._emotion is not None:
            await link.send({"type": "causeur.avatar.event", "emotion": self._emotion}, keep=False)
        # each reply's text goes once, from what is still to say, in order:
        # what was kept for this session would repeat it
        link.drop_pending(lambda event: str(event.get("type", "")).startswith("causeur.text."))
        for reply in list(self._replies.values()):
            if reply.finished or reply.cancelled:
                continue
            rest = reply.unvoiced()
            for chunk in _chunks(rest):
                await link.send(
                    {"type": "causeur.text.delta", "reply_id": reply.id, "delta": chunk},
                    keep=False,
                )
            if reply.input_done:
                await link.send({"type": "causeur.text.done", "reply_id": reply.id}, keep=False)

    def _on_stop(self, reason: str | None) -> None:
        # no more sessions: every reply in flight ends with what it has
        for reply in list(self._replies.values()):
            reply.finish()

    def _on_event(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "causeur.playback.start":
            reply = self._replies.get(str(event.get("reply_id")))
            delivery_id = event.get("delivery_id")
            if reply is None or not isinstance(delivery_id, int):
                return
            opened = _Delivery(
                id=delivery_id,
                playback_id=event.get("playback_id"),
                start_sample=int(event.get("start_sample") or 0),
                reply=reply,
            )
            reply.deliveries.append(opened)
            self._deliveries[delivery_id] = opened
            if self._face is not None:
                self._to_start.append(opened)
            else:
                opened.started_at = time.monotonic()
                self._send(opened.ack("started"))
        elif kind == "causeur.playback.audio":
            delivery = self._delivery(event)
            if delivery is None or delivery.cleared:
                return
            try:
                pcm = base64.b64decode(str(event.get("delta", "")))
            except ValueError:
                return
            delivery.sent += len(pcm) // 2
            delivery.reply.queue.put_nowait(pcm)
        elif kind == "causeur.playback.end":
            delivery = self._delivery(event)
            if delivery is not None:
                delivery.ended = True
                self._settle(delivery)
        elif kind == "causeur.playback.clear":
            delivery = self._delivery(event)
            if delivery is not None:
                delivery.cleared = True
                self._answer_clear(delivery)
        elif kind == "causeur.text.words":
            reply = self._replies.get(str(event.get("reply_id")))
            words = event.get("words")
            if reply is None or not isinstance(words, list):
                return
            for word in words:
                if not isinstance(word, dict) or not isinstance(word.get("text"), str):
                    continue
                reply.voiced.append(word["text"])
                reply.queue.put_nowait(
                    TimedString(
                        text=word["text"],
                        start_time=_seconds(word.get("start_sample")),
                        end_time=_seconds(word.get("end_sample")),
                    )
                )
        elif kind == "causeur.playback.transcript_end":
            reply = self._replies.get(str(event.get("reply_id")))
            if reply is not None:
                reply.finish()
        elif kind == "causeur.avatar.prompt":
            face = self._face
            if face is not None:
                face._relay_prompt(event.get("blob"))

    def _delivery(self, event: dict[str, Any]) -> _Delivery | None:
        delivery_id = event.get("delivery_id")
        return self._deliveries.get(delivery_id) if isinstance(delivery_id, int) else None

    def _settle(self, delivery: _Delivery) -> None:
        """Acknowledge a delivery that played out, once it is all here."""
        if delivery.acked or delivery.cleared or not delivery.ended:
            return
        if self._face is not None:
            if delivery.face_position is None or delivery.face_interrupted:
                return  # the renderer has not said it played it all
        delivery.acked = True
        self._send(
            delivery.ack(
                "finished",
                played_samples=delivery.sent,
                interrupted=False,
                position_source="renderer_reported",
            )
        )

    def _answer_clear(self, delivery: _Delivery) -> None:
        if delivery.acked:
            return
        if self._face is not None and delivery.face_started and delivery.face_position is None:
            # the renderer says where it stopped, or the estimate after a wait
            async def later() -> None:
                deadline = time.monotonic() + _CLEAR_ANSWER_WAIT
                while delivery.face_position is None and time.monotonic() < deadline:
                    await asyncio.sleep(0.05)
                self._ack_cleared(delivery)

            self._spawn(later())
            return
        self._ack_cleared(delivery)

    def _ack_cleared(self, delivery: _Delivery) -> None:
        if delivery.acked:
            return
        delivery.acked = True
        if delivery.started_at is None or not delivery.sent:
            self._send(
                delivery.ack(
                    "finished",
                    played_samples=0,
                    interrupted=True,
                    position_source="not_submitted",
                )
            )
            return
        if delivery.face_position is not None:
            played = round(delivery.face_position * PLAYBACK_RATE)
        else:
            played = round((time.monotonic() - delivery.started_at) * PLAYBACK_RATE)
        self._send(
            delivery.ack(
                "finished",
                played_samples=max(0, min(delivery.sent, played)),
                interrupted=True,
                position_source="renderer_reported",
            )
        )

    def _cancel(self, reply: _Reply) -> None:
        if reply.cancelled or reply.finished:
            return
        reply.cancelled = True
        self._send({"type": "playback.cancel", "reply_id": reply.id})

    def _send(self, event: dict[str, Any]) -> None:
        link = self._link
        if link is not None:
            self._spawn(link.send(event, keep=False))

    def _spawn(self, coro: Any) -> None:
        task = asyncio.ensure_future(coro)
        self._sends.add(task)
        task.add_done_callback(self._sends.discard)

    # --- replies, for the streams ---------------------------------------------

    def _open_reply(self) -> _Reply:
        reply = _Reply(id=utils.shortuuid("reply_"))
        self._replies[reply.id] = reply
        self._ensure_link()
        return reply

    async def _write(self, reply: _Reply, text: str) -> None:
        link = self._ensure_link()
        for chunk in _chunks(text):
            reply.text.append(chunk)
            await link.send({"type": "causeur.text.delta", "reply_id": reply.id, "delta": chunk})

    async def _done(self, reply: _Reply) -> None:
        reply.input_done = True
        await self._ensure_link().send({"type": "causeur.text.done", "reply_id": reply.id})

    def _close_reply(self, reply: _Reply) -> None:
        """The stream is over: a reply not played to its end is cut off."""
        if not reply.finished:
            self._cancel(reply)
            reply.finish()
        self._replies.pop(reply.id, None)


def _chunks(text: str) -> list[str]:
    return [text[i : i + _MAX_DELTA_CHARS] for i in range(0, len(text), _MAX_DELTA_CHARS)]


def _seconds(samples: Any) -> float | NotGivenOr[float]:
    if isinstance(samples, (int, float)) and not isinstance(samples, bool):
        return samples / PLAYBACK_RATE
    return NOT_GIVEN


class SynthesizeStream(tts.SynthesizeStream):
    """One reply: the agent's text as the LLM writes it, voiced as it comes."""

    def __init__(self, *, tts: TTS, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, conn_options=conn_options)
        self._tts: TTS = tts

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        reply = self._tts._open_reply()
        output_emitter.initialize(
            request_id=reply.id,
            sample_rate=SAMPLE_RATE,
            num_channels=1,
            mime_type="audio/pcm",
            stream=True,
        )
        output_emitter.start_segment(segment_id=reply.id)

        async def write() -> None:
            async for data in self._input_ch:
                if isinstance(data, str) and data:
                    self._mark_started()
                    await self._tts._write(reply, data)
            await self._tts._done(reply)

        writer = asyncio.create_task(write())
        try:
            audio = False
            while True:
                item = await reply.queue.get()
                if item is None:
                    break
                if isinstance(item, bytes):
                    audio = True
                    output_emitter.push(item)
                else:
                    output_emitter.push_timed_transcript(item)
            if not audio:
                # a reply of tags alone says nothing, which is no failure
                output_emitter.push(_SILENCE)
            output_emitter.end_segment()
            link = self._tts._link
            if link is not None and not link.running and link.stopped_reason is not None:
                raise APIConnectionError(
                    f"the avatar's speech server stopped ({link.stopped_reason})"
                )
        finally:
            await utils.aio.gracefully_cancel(writer)
            self._tts._close_reply(reply)


class ChunkedStream(tts.ChunkedStream):
    """A whole text, voiced as one reply."""

    def __init__(self, *, tts: TTS, input_text: str, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._tts: TTS = tts

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        reply = self._tts._open_reply()
        output_emitter.initialize(
            request_id=reply.id, sample_rate=SAMPLE_RATE, num_channels=1, mime_type="audio/pcm"
        )
        try:
            await self._tts._write(reply, self._input_text)
            await self._tts._done(reply)
            audio = False
            while True:
                item = await reply.queue.get()
                if item is None:
                    break
                if isinstance(item, bytes):
                    audio = True
                    output_emitter.push(item)
            if not audio:
                output_emitter.push(_SILENCE)
            output_emitter.flush()
        finally:
            self._tts._close_reply(reply)
