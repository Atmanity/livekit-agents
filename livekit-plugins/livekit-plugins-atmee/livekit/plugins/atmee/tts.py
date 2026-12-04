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

"""Atmee text mode: an avatar's voice as your agent's TTS.

Your agent's LLM writes the reply; :class:`TTS` streams its text to an Atmee
speech session in text mode, which voices it, word for word, in the avatar's
voice. The reply may carry the avatar's emotion and gesture tags
(``<emotion:amused>``, ``<gesture:waves hello:3>``) and the voice's own
directions (``[laughs]``): Atmee takes the tags out of what is said and turns
them into the avatar's expressions, when an :class:`AvatarSession` with the
same avatar gives it a face.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import aiohttp

from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    APIError,
    NotGivenOr,
    get_job_context,
    tts,
    utils,
)
from livekit.agents.voice.io import TimedString

from ._face import (
    EMOTIONS,
    PLAYBACK_RATE,
    Deliveries,
    Delivery,
    FaceConnection,
    PromptRelay,
    check_speech_duration,
    emotion_event,
)
from .api import AtmeeAPI, AtmeeException
from .log import logger

if TYPE_CHECKING:
    from .avatar import AvatarSession

DELTA_EVENT = "causeur.text.delta"
DONE_EVENT = "causeur.text.done"
CANCEL_EVENT = "playback.cancel"
WORDS_EVENT = "causeur.text.words"
# What a text session takes of one reply, and of one delta.
_MAX_DELTA_CHARS = 4000
_MAX_REPLY_CHARS = 32000
# A reply that says no word (tags alone) has no audio; LiveKit wants some.
_SILENCE = bytes(2 * PLAYBACK_RATE // 100)

# Causeur's tags, as it takes them out of what is said: cue tags
# (`<emotion:amused>`, `<waves>`) and the voice's directions (`[laughs]`).
_TAG = re.compile(r"<[ \t]*[a-z_]+[ \t]*(?::[^<>\n]{1,200})?>|\[[^\[\]]{0,40}\]")
_EMOTION_TAG = re.compile(r"<[ \t]*emotion[ \t]*:[ \t]*([a-z]+)[ \t]*>")
# how far back a delta's emotion tags may have begun
_EMOTION_TAG_TAIL = 64
_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")


class TTS(tts.TTS):
    """An Atmee avatar's voice as your agent's TTS (Atmee text mode).

    Pass it to ``AgentSession(tts=...)`` (or an ``Agent``'s ``tts``). It
    voices your agent's replies verbatim in the avatar's voice, over one Atmee
    speech session in text mode for the whole conversation, billed for the
    time it spends voicing. Give it a face with an :class:`AvatarSession` of
    the same avatar: it then plays the audio, and the reply's tags
    (``<emotion:NAME>``, ``<gesture:WHAT:SECONDS>``) become the avatar's
    emotions and gestures. Set ``use_tts_aligned_transcript=True`` on the
    agent session so that captions and the chat history are built from what
    was said, without the tags.
    """

    def __init__(
        self,
        *,
        avatar_id: str,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_url: NotGivenOr[str] = NOT_GIVEN,
        language: str | None = None,
        max_duration_seconds: int = 3600,
        http_session: aiohttp.ClientSession | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        """
        Args:
            avatar_id: the Atmee avatar whose voice speaks (an avatar with no
                voice is refused: ``avatar_has_no_voice``).
            api_key: your ``sk_atmee_...`` key; defaults to ``ATMEE_API_KEY``.
            api_url: API base; defaults to ``ATMEE_API_URL`` or the Atmee cloud.
            language: BCP 47 language of the conversation (``en``, ``fr-FR``).
            max_duration_seconds: length of each speech session, 60 to 3600;
                when one runs out, the next one is opened.
            http_session: an aiohttp session to reuse; the job's by default.
            conn_options: connect timeout and retries of the API calls.
        """
        if not avatar_id:
            raise AtmeeException("avatar_id is required")
        check_speech_duration(max_duration_seconds)
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=True, aligned_transcript=True),
            sample_rate=PLAYBACK_RATE,
            num_channels=1,
        )
        self._avatar_id = avatar_id
        self._language = language
        self._max_duration_seconds = int(max_duration_seconds)
        self._api = AtmeeAPI(
            api_key=api_key, api_url=api_url, conn_options=conn_options, session=http_session
        )
        self._text: _TextSession | None = None
        self._face: AvatarSession | None = None
        self._closing: set[asyncio.Task[None]] = set()
        self._shutdown_registered = False

    @property
    def provider(self) -> str:
        return "atmee"

    @property
    def model(self) -> str:
        return "causeur"

    @property
    def avatar_id(self) -> str:
        return self._avatar_id

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> SynthesizeStream:
        return SynthesizeStream(tts=self, conn_options=conn_options)

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> ChunkedStream:
        return ChunkedStream(tts=self, input_text=text, conn_options=conn_options)

    def prewarm(self) -> None:
        """Reserve the conversation's speech session and connect to it now:
        the first reply (a greeting) is then voiced as soon as its text
        comes, not once a session is reserved, connected and started. The
        agent session asks as it starts; an ``AvatarSession`` of this avatar
        asks sooner, as soon as it is this voice's face. Never raises: a
        session that cannot open is tried again by the first reply, which
        reports why."""
        try:
            self._session().ensure_started()
        except APIError as e:
            logger.debug("atmee text session not prewarmed", extra={"error": str(e)})

    def _session(self) -> _TextSession:
        text = self._text
        if text is not None and text.stopped:
            # it stopped for good (its last error was raised to the reply then
            # under way): the next reply tries a new one
            self._text = None
            task = asyncio.create_task(text.aclose())
            self._closing.add(task)
            task.add_done_callback(self._closing.discard)
        if self._text is None:
            self._text = _TextSession(self)
            if not self._shutdown_registered:
                # AgentSession closes no TTS: the job's end ends the speech
                # session, which would otherwise stay open until its length
                job = get_job_context(required=False)
                if job is not None:
                    self._shutdown_registered = True
                    job.add_shutdown_callback(self._end_session)
        return self._text

    async def _end_session(self) -> None:
        text, self._text = self._text, None
        if text is not None:
            await text.aclose()

    def _set_receipts(self, receipts: bool) -> None:
        """Whether the face's renderer plays this voice now, and says where
        it stops."""
        if self._text is not None:
            self._text.deliveries.set_receipts(receipts)

    # what an AvatarSession of the same avatar does with it

    def _attach(self, face: AvatarSession) -> None:
        """``face`` plays this voice: link the speech session to its render,
        relay the prompts, and tell Atmee where the renderer stops."""
        if self._face is face:
            return
        self._face = face
        if self._text is not None:
            self._text.attached()
        # The face's render is known now, and with it the link: the speech
        # session opens at once, while the agent session starts, rather
        # than on the first reply's path.
        self.prewarm()

    def _detach(self, face: AvatarSession) -> None:
        if self._face is face:
            self._face = None
            if self._text is not None:
                self._text.detached()

    def _relink(self) -> None:
        """The face's renderer changed key: link a new speech session to it."""
        if self._text is not None:
            self._text.relink()

    def _send_event(self, event: dict[str, Any]) -> None:
        self._session().send_event(event)

    def _segment_started(self) -> None:
        if self._text is not None:
            self._text.deliveries.segment_started()

    def _segment_finished(self, position: float, interrupted: bool) -> None:
        if self._text is not None:
            self._text.deliveries.segment_finished(position, interrupted)

    async def aclose(self) -> None:
        await self._end_session()
        if self._closing:
            await asyncio.gather(*self._closing, return_exceptions=True)
        await self._api.aclose()


@dataclass
class _Reply:
    """One reply: the text sent for it, and what came back."""

    reply_id: str
    queue: asyncio.Queue[tuple[str, Any]] = field(default_factory=asyncio.Queue)
    text: str = ""
    done: bool = False
    over: bool = False
    # the words voiced so far, as Causeur timed them (without tags)
    voiced: str = ""


class _TextSession:
    """The conversation's text-mode speech session: replies in, audio, word
    timings and sealed prompts out. Reconnected on a drop, sending the new
    session what the agent holds: the emotion last asked for, and the words
    of the reply under way not yet voiced."""

    def __init__(self, voice: TTS) -> None:
        self._voice = voice
        self._replies: dict[str, _Reply] = {}
        self._emotion: str | None = None
        self.deliveries = Deliveries(self._send_now, cancel=self._cancel_delivery)
        self.deliveries.set_receipts(voice._face is not None and voice._face._plays_voice())
        self._linked_to: str | None = None
        self._connection = FaceConnection(
            voice._api,
            avatar_id=voice._avatar_id,
            mode="text",
            link=self._link,
            relay=self._relay(),
            on_message=self._on_message,
            on_connected=self._on_connected,
            on_stopped=self._on_stopped,
            max_duration_seconds=voice._max_duration_seconds,
            language=voice._language,
        )
        self._error: Exception | None = None
        self._reconnect_when_idle = False

    def _link(self) -> str | None:
        face = self._voice._face
        self._linked_to = face.session_id if face is not None else None
        return self._linked_to

    def _relay(self) -> PromptRelay | None:
        face = self._voice._face
        return face._relay if face is not None else None

    def attached(self) -> None:
        """The voice got a face, or lost it: what the speech session is
        linked to must follow, between replies."""
        face = self._voice._face
        self.deliveries.set_receipts(face is not None and face._plays_voice())
        self._connection.relay = self._relay()
        wanted = face.session_id if face is not None else None
        # a session being opened (a prewarm before the face came) is
        # relinked as well as one open
        if self._connection.opened and wanted != self._linked_to:
            if any(not r.over for r in self._replies.values()):
                self._reconnect_when_idle = True
            else:
                self._connection.reconnect()

    def detached(self) -> None:
        """The face is gone: no renderer says where playback stops, and no
        prompt is relayed. The speech session goes on as it is; its link
        changes only if another face comes."""
        self.deliveries.set_receipts(False)
        self._connection.relay = None

    def relink(self) -> None:
        self._linked_to = None
        self.attached()

    @property
    def stopped(self) -> bool:
        return self._error is not None

    def ensure_started(self) -> None:
        if self._error is not None:
            raise APIError(f"the Atmee text session stopped: {self._error}", retryable=False)
        self._connection.start()

    def open(self, reply_id: str) -> _Reply:
        reply = self._replies[reply_id] = _Reply(reply_id)
        return reply

    def delta(self, reply: _Reply, text: str) -> None:
        before = len(reply.text)
        if before >= _MAX_REPLY_CHARS:
            return  # cut already
        if before + len(text) > _MAX_REPLY_CHARS:
            logger.warning("an atmee text reply is longer than a text session takes; cut")
            # what is sent is what the reply holds: a resumed reply and its
            # transcript never carry text the session was not given
            text = text[: _MAX_REPLY_CHARS - before]
        reply.text += text
        self._send_text(reply.reply_id, text)
        # the tags in this delta, or begun just before it
        tail = max(0, before - _EMOTION_TAG_TAIL)
        if (emotions := _EMOTION_TAG.findall(reply.text, tail)) and emotions[-1] in EMOTIONS:
            self._emotion = emotions[-1]

    def _send_text(self, reply_id: str, text: str) -> None:
        for delta in _deltas(reply_id, text):
            self._connection.send(delta)

    def finish(self, reply: _Reply) -> None:
        if not reply.done:
            reply.done = True
            self._connection.send({"type": DONE_EVENT, "reply_id": reply.reply_id})

    def cancel(self, reply: _Reply) -> None:
        if not reply.over:
            reply.over = True
            # after its text, on this connection; a new one never hears of it
            self._connection.send({"type": CANCEL_EVENT, "reply_id": reply.reply_id})
        self._close(reply)

    def close(self, reply: _Reply) -> None:
        reply.over = True
        self._close(reply)

    def _close(self, reply: _Reply) -> None:
        self._replies.pop(reply.reply_id, None)
        if self._reconnect_when_idle and not any(not r.over for r in self._replies.values()):
            self._reconnect_when_idle = False
            self._connection.reconnect()

    def send_event(self, event: dict[str, Any]) -> None:
        if event.get("emotion") in EMOTIONS:
            self._emotion = event["emotion"]
        self._connection.send(event)

    def _send_now(self, message: dict[str, Any]) -> None:
        self._connection.send_now(message)

    def _cancel_delivery(self, delivery: Delivery) -> None:
        if delivery.reply_id is not None:
            self._connection.send_now({"type": CANCEL_EVENT, "reply_id": delivery.reply_id})

    def _on_connected(self, reconnect: bool) -> list[dict[str, Any]]:
        self.deliveries.reset()
        if not reconnect:
            return []
        # what was meant for the last session: the replies' text is sent
        # again below, as far as it was not voiced, and receipts of its
        # deliveries mean nothing here
        stale = (DELTA_EVENT, DONE_EVENT, CANCEL_EVENT, "causeur.playback.ack")
        self._connection.drop_queued(lambda m: m.get("type") in stale)
        first: list[dict[str, Any]] = []
        if self._emotion is not None:
            first.append(emotion_event(self._emotion))
        # the replies under way: what is not voiced yet goes to the new
        # session, under a new id; the audio received plays on
        for reply in list(self._replies.values()):
            if reply.over:
                continue
            rest = _unvoiced(reply.text, reply.voiced)
            new_id = utils.shortuuid("reply_")
            self._replies.pop(reply.reply_id, None)
            reply.reply_id = new_id
            self._replies[new_id] = reply
            reply.queue.put_nowait(("resumed", None))
            # in deltas a session takes, as the reply's text was sent
            first.extend(_deltas(new_id, rest))
            if reply.done:
                first.append({"type": DONE_EVENT, "reply_id": new_id})
        return first

    def _on_stopped(self, error: Exception | None) -> None:
        self._error = error or APIError("the Atmee text session ended", retryable=False)
        for reply in list(self._replies.values()):
            reply.queue.put_nowait(("error", self._error))

    def _reply_of(self, event: dict[str, Any], delivery: Delivery | None = None) -> _Reply | None:
        reply_id = event.get("reply_id")
        if delivery is not None and delivery.reply_id is not None:
            reply_id = delivery.reply_id
        return self._replies.get(reply_id) if isinstance(reply_id, str) else None

    def _on_message(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "causeur.playback.start":
            delivery = self.deliveries.start(event)
            if delivery is not None and (reply := self._reply_of(event)) is not None:
                reply.queue.put_nowait(("start", delivery))
        elif kind == "causeur.playback.audio":
            got = self.deliveries.audio(event)
            if got is not None and (reply := self._reply_of(event, got[0])) is not None:
                reply.queue.put_nowait(("audio", got))
        elif kind == "causeur.playback.end":
            # all of the reply's audio is in: its stream ends here, so that
            # LiveKit flushes the audio and the renderer can finish it (the
            # transcript's end waits for the renderer)
            delivery = self.deliveries.end(event)
            if delivery is not None and (reply := self._reply_of(event, delivery)) is not None:
                reply.queue.put_nowait(("end", None))
        elif kind == "causeur.playback.clear":
            self.deliveries.clear(event)
        elif kind == WORDS_EVENT:
            if (reply := self._reply_of(event)) is not None:
                reply.queue.put_nowait(("words", event.get("words")))
        elif kind == "causeur.playback.transcript_end":
            delivery = self.deliveries.get(event.get("delivery_id"))
            if delivery is not None:
                self.deliveries.done(delivery)
            if (reply := self._reply_of(event)) is not None:
                reply.queue.put_nowait(("end", None))

    async def aclose(self) -> None:
        await self._connection.aclose()


def _deltas(reply_id: str, text: str) -> list[dict[str, Any]]:
    """``text`` of reply ``reply_id`` as the deltas a text session takes."""
    return [
        {"type": DELTA_EVENT, "reply_id": reply_id, "delta": text[at : at + _MAX_DELTA_CHARS]}
        for at in range(0, len(text), _MAX_DELTA_CHARS)
    ]


def _said(text: str) -> str:
    """``text`` as said: without its tags, a gap where one stood."""
    return re.sub(r"\s+", " ", _TAG.sub(" ", text)).strip()


def _unvoiced(text: str, voiced: str) -> str:
    """What of ``text`` (with its tags) comes after the words ``voiced``
    (without them): counted by words, which survives how the tags' spaces
    were taken out. A tag right after the last voiced word goes again."""
    count = len(_WORD.findall(voiced))
    if count == 0:
        return text
    seen = 0
    at = 0
    while at < len(text):
        tag = _TAG.match(text, at)
        if tag is not None:
            at = tag.end()
            continue
        word = _WORD.match(text, at)
        if word is not None:
            seen += 1
            at = word.end()
            if seen == count:
                # a voiced piece ends after its word's punctuation and space
                while at < len(text) and _TAG.match(text, at) is None:
                    if _WORD.match(text, at) is not None:
                        break
                    at += 1
                return text[at:]
            continue
        at += 1
    return ""


# what the agent's input queue says besides text
_FLUSH, _END = object(), object()


class SynthesizeStream(tts.SynthesizeStream):
    """Each segment of text (until a flush, or the end) is one reply."""

    def __init__(self, *, tts: TTS, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, conn_options=conn_options)
        self._voice: TTS = tts

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        session = self._voice._session()
        session.ensure_started()
        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=PLAYBACK_RATE,
            num_channels=1,
            mime_type="audio/pcm",
            stream=True,
        )
        texts: asyncio.Queue[Any] = asyncio.Queue()

        async def read_input() -> None:
            async for item in self._input_ch:
                texts.put_nowait(_FLUSH if isinstance(item, self._FlushSentinel) else item)
            texts.put_nowait(_END)

        reader = asyncio.create_task(read_input())
        try:
            while await _voice_reply(session, output_emitter, texts, segments=True):
                pass
        finally:
            await utils.aio.cancel_and_wait(reader)


async def _voice_reply(
    session: _TextSession,
    emitter: tts.AudioEmitter,
    texts: asyncio.Queue[Any],
    *,
    segments: bool,
) -> bool:
    """Voice one reply, from its text in ``texts`` until a flush or the end.
    Whether more may come for another."""
    first = await texts.get()
    while first is _FLUSH:
        first = await texts.get()  # nothing to say before it
    if first is _END:
        return False
    reply = session.open(utils.shortuuid("reply_"))
    if segments:
        emitter.start_segment(segment_id=reply.reply_id)
    session.delta(reply, first)
    more = True

    async def send_text() -> None:
        nonlocal more
        while True:
            text = await texts.get()
            if text is _FLUSH or text is _END:
                more = text is _FLUSH
                break
            session.delta(reply, text)
        session.finish(reply)

    sender = asyncio.create_task(send_text())
    finished = False
    try:
        await _play(session, emitter, reply)
        finished = True
    finally:
        if finished:
            await sender  # its done went out before the transcript could end
            session.close(reply)
        else:
            await utils.aio.cancel_and_wait(sender)
            session.cancel(reply)
    if segments:
        emitter.end_segment()
    return more


async def _play(session: _TextSession, emitter: tts.AudioEmitter, reply: _Reply) -> None:
    """Hand on the reply's audio and timed words until its transcript ends."""
    # where the current delivery's playback starts in the segment, in samples
    # (a reply resumed on a new session starts a new playback after the audio
    # of the one before)
    base = 0
    pushed = 0
    heard_audio = False
    last_end = 0.0
    while True:
        kind, payload = await reply.queue.get()
        if kind == "start":
            delivery: Delivery = payload
            base = pushed - delivery.start_sample
        elif kind == "audio":
            delivery, data = payload
            emitter.push(data)
            pushed += len(data) // 2
            heard_audio = True
            session.deliveries.emitted(delivery, len(data) // 2)
        elif kind == "words":
            timed = []
            for word in payload if isinstance(payload, list) else []:
                if not isinstance(word, dict):
                    continue
                text, start, end = (
                    word.get("text"),
                    word.get("start_sample"),
                    word.get("end_sample"),
                )
                if not isinstance(text, str) or type(start) is not int or type(end) is not int:
                    continue
                reply.voiced += text
                last_end = (base + end) / PLAYBACK_RATE
                timed.append(
                    TimedString(
                        text,
                        start_time=(base + start) / PLAYBACK_RATE,
                        end_time=(base + end) / PLAYBACK_RATE,
                    )
                )
            if timed:
                emitter.push_timed_transcript(timed)
        elif kind == "resumed":
            base = pushed
        elif kind == "end":
            if not heard_audio:
                emitter.push(_SILENCE)  # nothing said: LiveKit still wants audio
            elif rest := _said(_unvoiced(reply.text, reply.voiced)):
                # words the voice had not timed yet: they end with the audio
                at = max(last_end, 0.0)
                emitter.push_timed_transcript(
                    TimedString(rest, start_time=at, end_time=pushed / PLAYBACK_RATE)
                )
            return
        elif kind == "error":
            raise payload


class ChunkedStream(tts.ChunkedStream):
    """A whole text voiced at once, as one reply."""

    def __init__(self, *, tts: TTS, input_text: str, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._voice: TTS = tts

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        session = self._voice._session()
        session.ensure_started()
        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=PLAYBACK_RATE,
            num_channels=1,
            mime_type="audio/pcm",
        )
        texts: asyncio.Queue[Any] = asyncio.Queue()
        texts.put_nowait(self._input_text)
        texts.put_nowait(_END)
        await _voice_reply(session, output_emitter, texts, segments=False)
