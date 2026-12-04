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

"""Atmee's speech-to-speech model: an avatar's persona and voice as an ``AgentSession`` LLM.

The avatar listens and answers in real time over Atmee's speech sessions
(``POST /v1/speech_sessions``), with its own turn-taking, interruptions and
voice. The protocol is GPT-Live's, so this is the GPT-Live engine pointed at a
speech session; your agent's ``@function_tool`` s run in your agent as usual.
Give it a face with an :class:`~livekit.plugins.atmee.AvatarSession` of the same
avatar: each speech session is then linked to the avatar session, Causeur directs
the face itself (its emotions and gestures, as sealed prompts), and its audio goes
to the avatar as Causeur paces it (playback-v2), not through the agent session.
"""

from __future__ import annotations

import asyncio
import base64
import time
import weakref
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

import aiohttp

from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
    llm,
    utils,
)
from livekit.agents.llm._realtime import gpt_live as _gpt_live, gpt_live_types as _types
from livekit.agents.llm.duplex import DuplexOutputTranscriptDelta
from livekit.agents.llm.duplex_adapter import AdaptiveNoiseGate, _DuplexRealtimeSession
from livekit.agents.utils import images

from ._face import (
    AVATAR_EVENT,
    PROMPT_EVENT,
    Deliveries,
    Delivery,
    Player,
    check_close,
    check_speech_duration,
    emotion_event,
    end_speech_sessions,
    is_blob,
    reserve_speech_session,
    speech_headers,
)
from .api import AtmeeAPI, AtmeeException, SpeechSessionInfo
from .log import logger

if TYPE_CHECKING:
    from .avatar import AvatarSession

# The model name a speech session answers to.
SPEECH_MODEL = "causeur"
# A speech session's length when none is asked for: the longest the API grants
# (the plan and the key may grant less). A session that runs out is followed
# by a new one, seeded with the conversation so far.
DEFAULT_MAX_DURATION_SECONDS = 3600
# Of the caller's audio queued while no speech session ran, what a new one is
# sent: a speech session drops audio more than 2 s ahead of real time, counted
# from its start, so 1 s leaves the live audio after it its headroom.
_MAX_REPLAYED_INPUT_AUDIO_SECONDS = 1.0
# What a speech session takes as its starting history from a client.
_MAX_HISTORY_ITEMS = 50
_MAX_HISTORY_CHARS = 32000
_MAX_INSTRUCTIONS_CHARS = 8000
# What a speech session linked to an avatar session asks for: Causeur paces the
# audio for the renderer and places the face's prompts on it.
PLAYBACK_CONTROL = "playback-v2"
# What the client says of a speech session's playback: nothing for the next one.
_PLAYBACK_REPLIES = frozenset({"causeur.playback.ack", "playback.cancel"})
# The camera, as a speech session takes it: the latest frame as a JPEG of at
# most 768 by 768 pixels and 512 KiB, which the model is shown while it is
# younger than 5 s.
IMAGE_INPUT = "causeur.image.v1"
_IMAGE_APPEND = "session.input_image.append"
_MAX_IMAGE_SIDE = 768
_MAX_IMAGE_BYTES = 512 * 1024
# The user's words as whole messages, replaced as they grow, over when the
# speech session says (rather than after 0.8 s without new words).
INPUT_TRANSCRIPT = "causeur.input_transcript.v1"
_INPUT_TRANSCRIPT_EVENT = "causeur.input_transcript"
# Live direction of the next replies, and an emotion without a face.
_DIRECTIVE_SET = "causeur.directive.set"
_EMOTION_SET = "causeur.emotion.set"
# Commentary refused because someone has the floor is sent again, after 1.5 s
# and twice as long each time (at most 8 s), for at most 20 s.
_COMMENTARY_BUSY = "Append commentary between turns"
_COMMENTARY_RETRY_S = 1.5
_COMMENTARY_MAX_RETRY_S = 8.0
_COMMENTARY_TTL_S = 20.0
# How long a speech session linked to an avatar waits for its renderer to be
# in the room before it connects: until then nothing it says can be heard.
_FACE_WAIT_S = 120.0


class RealtimeModel(llm.DuplexRealtimeAdapter):
    """An Atmee avatar's persona and voice as a speech-to-speech model.

    Pass it to ``AgentSession(llm=...)``. Every connection reserves a speech
    session with ``avatar_id`` (billed by the minute once connected); the
    session speaks with the avatar's voice and its persona, which your
    agent's ``instructions`` add to. Function tools are offered to the model
    and run in your agent. Typed user messages are answered like spoken ones.

    For video, also start an :class:`~livekit.plugins.atmee.AvatarSession`
    with the same avatar. Its speech sessions are then linked to the avatar
    session: Causeur directs the face (its emotions and gestures, and those
    the agent asks for with :meth:`AvatarSession.set_emotion` and
    :meth:`AvatarSession.gesture`), and plays its audio on the avatar as it
    paces it, with its own turn-taking: the agent session's audio output stays
    silent meanwhile, so ``AgentSession.interrupt()`` does not cut the avatar
    off. Without an ``AvatarSession`` the model's audio is the agent's, as
    with any speech-to-speech model.

    It runs the GPT-Live engine (:attr:`duplex_model`) in an adapter of its
    own, which turns Causeur's replies into the agent's generations.
    """

    def __init__(
        self,
        *,
        avatar_id: str,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_url: NotGivenOr[str] = NOT_GIVEN,
        max_duration_seconds: int = DEFAULT_MAX_DURATION_SECONDS,
        language: str | None = None,
        settings: dict[str, Any] | None = None,
        vision: bool = False,
        tool_choice: NotGivenOr[llm.ToolChoice] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        """
        Args:
            avatar_id: the Atmee avatar whose persona and voice the model uses
                (an avatar with no voice may be refused: ``avatar_has_no_voice``).
            api_key: your ``sk_atmee_...`` key; defaults to ``ATMEE_API_KEY``.
            api_url: API base; defaults to ``ATMEE_API_URL`` or the Atmee cloud.
            max_duration_seconds: length of each speech session, 60 to 3600
                (the key's and the plan's limits may grant less). When one runs
                out, the model opens another, seeded with the conversation.
            language: BCP 47 language of the conversation (``en``, ``fr-FR``).
            settings: ``session.start`` fields your backend pins for every
                session, over the avatar's: ``persona``, ``facts``,
                ``scenario``, ``agenda``, ``directive``, ``avatar_name``,
                ``user_name``, ``self_introduction``, ``welcome`` (``False``:
                wait for the user to speak first), ``checkin_after_s``,
                ``avatar_timezone``, ``user_timezone``. Leave ``delegation``
                and ``instructions`` out: the agent's tools and instructions
                are sent with each session, and a pinned field refuses them.
            vision: show the model the user's camera. Turn the room's video
                input on too (``RoomOptions(video_input=True)``). A speech
                server that does not take images is sent none, and the
                conversation goes on without them.
            tool_choice: how the model may call your tools (``auto`` by default).
            http_session: an aiohttp session to reuse; the job's by default.
            conn_options: connect timeout and reconnect policy.
        """
        speech = SpeechModel(
            avatar_id=avatar_id,
            api_key=api_key,
            api_url=api_url,
            max_duration_seconds=max_duration_seconds,
            language=language,
            settings=settings,
            vision=vision,
            tool_choice=tool_choice,
            http_session=http_session,
            conn_options=conn_options,
        )
        speech._directable = True  # this adapter plays what Causeur directs
        super().__init__(speech)
        self._speech = speech

    @property
    def duplex_model(self) -> SpeechModel:
        return self._speech

    @property
    def avatar_id(self) -> str:
        return self._speech.avatar_id

    def session(self, *, turn_detection_disabled: bool = False) -> llm.RealtimeSession:
        gate = (self._gate() if self._gate else self._speech.audio_gate()) or AdaptiveNoiseGate()
        return _AdapterSession(self, self._speech.session(), gate, self._audio_timeout)

    # The AvatarSession whose face the model's speech sessions direct.

    def _attach(self, face: AvatarSession) -> None:
        self._speech._face = face
        self._speech._relink()

    def _detach(self, face: AvatarSession) -> None:
        if self._speech._face is face:
            self._speech._face = None
            self._speech._relink()

    def _relink(self, *, force: bool = False) -> None:
        self._speech._relink(force=force)

    def _send_event(self, event: dict[str, Any]) -> bool:
        """Send the agent's emotion or gesture to the speech session that
        directs the face, if one does (or is about to): whether it took it."""
        took = [s.send_avatar_event(event) for s in list(self._speech._sessions)]  # each of them
        return any(took)

    # Live direction of the conversation.

    def set_directive(self, directive: str) -> None:
        """Direct the avatar's next replies with what is going on now (your
        app's state, a goal for this part of the call), in place of the last
        directive; ``""`` clears it. Kept for later speech sessions too."""
        self._speech._directive = directive
        for session in list(self._speech._sessions):
            session._send_directive()

    def set_emotion(self, emotion: str) -> None:
        """Change how the avatar feels now, one of :data:`EMOTIONS`: its next
        replies and, with an :class:`~livekit.plugins.atmee.AvatarSession`, its
        face. A later cue of the model's may change it again. Kept for later
        speech sessions too."""
        event = emotion_event(emotion)  # checks it
        self._speech._emotion = emotion
        for session in list(self._speech._sessions):
            session._set_emotion(event)

    def add_note(self, note: str) -> None:
        """Tell the avatar something to know without saying it (a fact from
        your app, what the user did on screen)."""
        for session in list(self._speech._sessions):
            session.append_thinking(note)

    def mute(self, muted: bool = True) -> None:
        """Stop (or, with ``False``, resume) the avatar hearing the user: it
        hears silence meanwhile, and does not take it for the user's turn
        ending. Kept for later speech sessions too."""
        for session in list(self._speech._sessions):
            if muted:
                session.mute_input()
            else:
                session.unmute_input()


class _AdapterSession(_DuplexRealtimeSession):
    """The stock adapter's session, but a speech session that directs the
    face sends its audio to the avatar itself: a reply is then a generation
    of words alone, from Causeur's first word to its ``transcript_end``."""

    def __init__(
        self,
        adapter: RealtimeModel,
        duplex: RealtimeSession,
        gate: llm.AudioGate,
        audio_timeout: float,
    ) -> None:
        super().__init__(adapter, duplex, gate, audio_timeout)
        duplex._on_transcript_end = self._directed_reply_ended
        duplex._replying = lambda: self._burst is not None

    def _on_transcript_delta(self, ev: DuplexOutputTranscriptDelta) -> None:
        if not cast(RealtimeSession, self._duplex).directing:
            super()._on_transcript_delta(ev)
            return
        if self._burst is None:
            self._burst = self._open_burst()
            self._burst.audio_ch.close()  # the avatar plays it
        self._burst.attach(DuplexOutputTranscriptDelta(text=ev.text))

    def _directed_reply_ended(self) -> None:
        if self._burst is not None:
            self._close_burst()

    def _close_burst(self) -> None:
        super()._close_burst()
        # a reply is over: the moment to link anew, if that waits
        cast(RealtimeSession, self._duplex)._retry_relink()


class SpeechModel(_gpt_live.GPTLiveModel):
    """The GPT-Live engine pointed at Atmee's speech sessions: what
    :class:`RealtimeModel` runs."""

    def __init__(
        self,
        *,
        avatar_id: str,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_url: NotGivenOr[str] = NOT_GIVEN,
        max_duration_seconds: int = DEFAULT_MAX_DURATION_SECONDS,
        language: str | None = None,
        settings: dict[str, Any] | None = None,
        vision: bool = False,
        tool_choice: NotGivenOr[llm.ToolChoice] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        """The arguments are :class:`RealtimeModel`'s."""
        if not avatar_id:
            raise AtmeeException("avatar_id is required")
        check_speech_duration(max_duration_seconds)
        if settings and {"delegation", "instructions"} & set(settings):
            raise ValueError(
                "settings may not pin delegation or instructions: the agent sends its own "
                "tools and instructions, which a pinned field would refuse"
            )
        self._atmee = AtmeeAPI(
            api_key=api_key, api_url=api_url, conn_options=conn_options, session=http_session
        )
        responses: _gpt_live.ResponsesDelegationOptions = {}
        if tool_choice is not NOT_GIVEN:
            responses["tool_choice"] = tool_choice  # type: ignore[typeddict-item]
        super().__init__(
            model=SPEECH_MODEL,
            delegation="responses",
            responses_options=responses,
            # the key never reaches the speech server: each connection is
            # admitted by the token its speech session was reserved with
            api_key="atmee",
            base_url=self._atmee._api_url,
            http_session=http_session,
            conn_options=conn_options,
        )
        self._avatar_id = avatar_id
        self._max_duration_seconds = int(max_duration_seconds)
        self._language = language
        self._settings = dict(settings) if settings else None
        # whether speech sessions are asked to take the camera: no longer once
        # one refused it
        self._vision = vision
        self._provider_label = "Atmee speech"
        # the AvatarSession of the same avatar whose face the speech sessions
        # direct, and whether what they direct can be played (by RealtimeModel)
        self._face: AvatarSession | None = None
        self._directable = False
        self._sessions: weakref.WeakSet[RealtimeSession] = weakref.WeakSet()
        # set by RealtimeModel, for every speech session
        self._directive: str | None = None
        self._emotion: str | None = None

    def _link(self) -> str | None:
        """The avatar session a new speech session is linked to."""
        face = self._face
        if not self._directable or face is None or face._closed or face._gone:
            return None
        return face.session_id

    def _relink(self, *, force: bool = False) -> None:
        for session in list(self._sessions):
            session.relink(force=force)

    @property
    def provider(self) -> str:
        return "atmee"

    @property
    def avatar_id(self) -> str:
        return self._avatar_id

    def session(self) -> RealtimeSession:
        return RealtimeSession(self)

    async def aclose(self) -> None:
        await super().aclose()
        await self._atmee.aclose()


class RealtimeSession(_gpt_live.GPTLiveSession):
    """One conversation with the avatar; each connection is a speech session."""

    _max_queued_input_audio_samples = int(_MAX_REPLAYED_INPUT_AUDIO_SECONDS * _gpt_live.SAMPLE_RATE)

    def __init__(self, model: SpeechModel) -> None:
        self._atmee_model = model
        # every speech session this conversation reserved and has not ended
        self._speech_sessions: list[str] = []
        # why the last speech session closed, and when transient closes came
        self._close_reason: str | None = None
        self._transient_closes: list[float] = []
        # a close the plugin asked for, to link the next speech session anew
        self._restart = False
        # the speech session being connected to
        self._info: SpeechSessionInfo | None = None
        # a new link waiting for the reply under way (its value: forced)
        self._relink_wanted: bool | None = None
        self._replying: Callable[[], bool] = lambda: False
        # The face. The avatar session this connection's speech session is
        # linked to; whether Causeur directs the face on it (it took
        # playback-v2), and takes the agent's events; the emotion last asked
        # for, which a new speech session is told first; a gesture asked for
        # while the session was starting.
        self._linked: str | None = None
        self.directing = False
        self._takes_events = False
        self._emotion: dict[str, Any] | None = None
        self._pending_gesture: dict[str, Any] | None = None
        self._warned_face = False
        self.deliveries = Deliveries(
            self.send_event, cancel=self._cancel_delivery, stalled=self._renderer_stalled
        )
        # what the speech session takes (session.started's extensions); the
        # user's message being heard: its id, when it began and its words;
        # commentary sent and not yet taken: its text, until when it is sent
        # again if refused, and the wait before the next try
        self._extensions: frozenset[str] = frozenset()
        self._user_message: tuple[str, float, str] | None = None
        self._commentary: dict[str, tuple[str, float, float]] = {}
        self._warned_controls: set[str] = set()
        self.player: Player | None = None
        # the adapter's: a directed reply is over
        self._on_transcript_end: Callable[[], None] | None = None
        # The camera. Whether this connection's start asked for image input,
        # and whether its speech session took it; the latest frame waiting to
        # be sent, with when it came; the task encoding it; the last sequence.
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._images_asked = False
        self._images_taken = False
        self._warned_images = False
        self._frame: tuple[rtc.VideoFrame, float] | None = None
        self._encoder: asyncio.Task[None] | None = None
        self._image_seq = 0
        self._restart_task: asyncio.Task[None] | None = None
        super().__init__(model)
        model._sessions.add(self)

    @property
    def speech_session_id(self) -> str | None:
        """The speech session the conversation is on now."""
        return self._speech_sessions[-1] if self._speech_sessions else None

    async def _reserve(self) -> SpeechSessionInfo:
        m = self._atmee_model
        link = m._link()
        info = await reserve_speech_session(
            m._atmee,
            m._avatar_id,
            mode="speech" if link else None,
            link=link,
            max_duration_seconds=m._max_duration_seconds,
            language=m._language,
            settings=m._settings,
        )
        # linked to what the API says: a link that moved on to a replacement
        # renderer is followed there (reserve_speech_session)
        self._linked = info.avatar_session_id if link else None
        return info

    async def _create_ws_conn(self) -> aiohttp.ClientWebSocketResponse:
        await self._wait_for_face()
        # A speech session admits one connection, once: a reconnect reserves a
        # new one, and the session before it is over.
        if self._speech_sessions:
            if self._restart:
                self._restart = False  # closed to be linked anew
                self._close_reason = None
            else:
                self._check_continue()
        ended, self._speech_sessions = self._speech_sessions, []
        await end_speech_sessions(self._atmee_model._atmee, ended)
        self._info = await self._reserve()
        self._speech_sessions.append(self._info.session_id)
        self._ws = await super()._create_ws_conn()
        return self._ws

    async def _wait_for_face(self) -> None:
        """With an avatar, connect once its renderer is in the room: the
        speech session greets the user as it starts, and nothing it says can
        be heard before."""
        face = self._atmee_model._face
        output = face._audio_output if face is not None and self._atmee_model._directable else None
        if output is None or output._lost:
            return
        try:
            await asyncio.wait_for(output.wait_ready(), _FACE_WAIT_S)
        except Exception as e:
            logger.debug("starting the speech session without the avatar", extra={"error": str(e)})

    def _create_ws_url_and_headers(self) -> tuple[str, dict[str, str]]:
        assert self._info is not None
        return self._info.url, speech_headers(self._info)

    # The face: Causeur directs it on a linked speech session.

    def _handle_event(self, event: dict[str, Any]) -> None:
        etype = event.get("type", "")
        if etype == "error" and self._images_asked and not self._session_started_fut.done():
            message = str((event.get("error") or {}).get("message") or "")
            if "image_input" in message:
                self._start_without_images()
                return
        if etype == "error" and self._commentary_refused(event.get("error") or {}):
            return
        if etype == "session.commentary.appended":
            self._commentary.pop(event.get("client_event_id") or "", None)
        if etype == _INPUT_TRANSCRIPT_EVENT:
            self._user_words(event)
            return
        if etype == "session.started":
            self._started(event.get("session") or {})
            super()._handle_event(event)
            self._retry_relink()  # one waiting for the start
            return
        if self.directing:
            if etype == "causeur.playback.transcript_end":
                self._end_speech("assistant")
                if self._on_transcript_end is not None:
                    self._on_transcript_end()
                self._retry_relink()
                return
            if etype.startswith("causeur.playback."):
                if self.player is not None:
                    self.player.handle(event)
                return
            if etype == PROMPT_EVENT:
                face = self._atmee_model._face
                blob = event.get("blob")
                if face is not None and face._relay is not None and is_blob(blob):
                    face._relay.push(cast(dict[str, Any], blob))
                return
            if etype == "session.output_audio.delta":
                return  # Causeur's audio comes as deliveries
        super()._handle_event(event)

    def _started(self, session: dict[str, Any]) -> None:
        """A speech session started: whether it takes the camera, and whether
        Causeur directs the face on it."""
        self._extensions = frozenset(session.get("extensions") or ())
        self._images_taken = self._images_asked and session.get("image_input") == IMAGE_INPUT
        if self._images_asked and not self._images_taken:
            self._warn_no_images()
        directing = bool(self._linked) and session.get("playback_control") == PLAYBACK_CONTROL
        extensions = session.get("extensions") or ()
        self._takes_events = directing and AVATAR_EVENT in extensions
        if self._linked and not directing and not self._warned_face:
            self._warned_face = True
            logger.warning(
                "the Atmee speech server did not take playback control on a speech session "
                "linked to the avatar; the avatar lip-syncs the model's audio, with no "
                "emotions or gestures from Causeur"
            )
        elif directing and not self._takes_events and not self._warned_face:
            self._warned_face = True
            logger.warning(
                "Atmee does not direct this avatar's face: its emotions and gestures are not "
                "shown (the speech session has no avatar2)"
            )
        self.directing = directing
        if directing and self.player is None:
            self.player = Player(self.deliveries, None)
        emotion = self._emotion
        if emotion is None and self._atmee_model._emotion is not None:
            emotion = emotion_event(self._atmee_model._emotion)
        if self._takes_events:
            # the emotion first: a gesture is written with it
            for pending in (emotion, self._pending_gesture):
                if pending is not None:
                    self.send_event(pending)
        elif emotion is not None and self._control(_EMOTION_SET):
            # no face to write: the replies' feeling, restored on each session
            self.send_event({"type": _EMOTION_SET, "emotion": emotion["emotion"]})
        if emotion is not None:
            self._emotion = emotion
        self._pending_gesture = None
        directive = self._atmee_model._directive
        if directive is not None and self._control(_DIRECTIVE_SET):
            self.send_event({"type": _DIRECTIVE_SET, "directive": directive})
        face = self._atmee_model._face
        if face is not None:
            face._speech_directing(self, directing)

    def send_avatar_event(self, event: dict[str, Any]) -> bool:
        """Send the agent's emotion or gesture to Causeur, which writes the
        face's prompts with it: whether this session took it."""
        if "emotion" in event:
            self._emotion = event
        if self.directing and self._takes_events:
            self.send_event(event)
            return True
        if self._linked and not self._session_started_fut.done():
            # starting: sent once it says it takes them
            if "gesture" in event:
                self._pending_gesture = event
            return True
        return False

    # The camera: the latest frame, while the speech session takes images.

    def push_video(self, frame: rtc.VideoFrame) -> None:
        if not self._images_taken:
            return
        self._frame = (frame, time.monotonic())  # a newer one replaces it
        if self._encoder is None or self._encoder.done():
            self._encoder = asyncio.create_task(self._send_frames())

    async def _send_frames(self) -> None:
        while self._frame is not None:
            frame, captured = self._frame
            self._frame = None
            options = images.EncodeOptions(
                format="JPEG",
                quality=80,
                resize_options=images.ResizeOptions(
                    width=min(frame.width, _MAX_IMAGE_SIDE),
                    height=min(frame.height, _MAX_IMAGE_SIDE),
                    strategy="scale_aspect_fit",
                ),
            )
            try:
                data = await asyncio.to_thread(images.encode, frame, options)
            except Exception as e:
                logger.debug("could not encode a camera frame", extra={"error": str(e)})
                continue
            if self._frame is not None or not self._images_taken:
                continue  # a newer frame came, or the speech session went
            if len(data) > _MAX_IMAGE_BYTES:
                logger.debug("a camera frame is too large to send", extra={"bytes": len(data)})
                continue
            self._image_seq += 1
            self.send_event(
                {
                    "type": _IMAGE_APPEND,
                    "sequence": self._image_seq,
                    "mime_type": "image/jpeg",
                    "image": base64.b64encode(data).decode(),
                    "age_ms": round((time.monotonic() - captured) * 1000),
                }
            )

    def _start_without_images(self) -> None:
        """The speech server refused image input: start again on the same
        connection (a refused start leaves it waiting for another), and ask
        no speech session for it any more."""
        self._atmee_model._vision = False
        self._warn_no_images()
        if self._ws is None or self._ws.closed:
            return
        start = self._session_start_event()  # without image_input now
        self._restart_task = asyncio.create_task(self._ws_send(self._ws, start))
        self._restart_task.add_done_callback(lambda t: t.cancelled() or t.exception())

    def _warn_no_images(self) -> None:
        if not self._warned_images:
            self._warned_images = True
            logger.warning(
                "the Atmee speech server does not take images: the avatar cannot see the "
                "user's camera"
            )

    # Live direction: RealtimeModel's set_directive and set_emotion.

    def _send_directive(self) -> None:
        directive = self._atmee_model._directive
        if directive is None or not self._session_started_fut.done():
            return  # sent once it starts
        if self._control(_DIRECTIVE_SET):
            self.send_event({"type": _DIRECTIVE_SET, "directive": directive})

    def _set_emotion(self, event: dict[str, Any]) -> None:
        if self.send_avatar_event(event):
            return  # Causeur writes the face with it
        if self._session_started_fut.done() and self._control(_EMOTION_SET):
            self.send_event({"type": _EMOTION_SET, "emotion": event["emotion"]})

    def _control(self, kind: str) -> bool:
        """Whether the speech session takes ``kind``, warning once if not."""
        if kind in self._extensions:
            return True
        if kind not in self._warned_controls:
            self._warned_controls.add(kind)
            logger.warning(
                "the Atmee speech server does not take this control; it is not sent",
                extra={"control": kind},
            )
        return False

    # The user's words, whole: each event replaces the message so far.

    def _user_words(self, event: dict[str, Any]) -> None:
        text, final = str(event.get("text") or ""), event.get("final") is True
        if self._user_message is None:
            message_id = utils.shortuuid("speech_")
            self._user_message = (message_id, time.time(), text)
            self._history.insert(
                llm.ChatMessage(id=message_id, role="user", content=[""], transcript_confidence=1.0)
            )
            self.emit("input_speech_started", llm.InputSpeechStartedEvent())
        message_id, started_at, _ = self._user_message
        self._user_message = (message_id, started_at, text)
        if isinstance(message := self._history.get_by_id(message_id), llm.ChatMessage):
            message.content[0] = text
        self.emit(
            "input_audio_transcription_completed",
            llm.InputTranscriptionCompleted(
                item_id=message_id, transcript=text, is_final=final, turn_started_at=started_at
            ),
        )
        if final:
            self._user_message = None
            self.emit(
                "input_speech_stopped",
                llm.InputSpeechStoppedEvent(user_transcription_enabled=False),
            )

    def _end_user_message(self) -> None:
        """The speech session is over: the user's message so far is final."""
        if self._user_message is not None:
            self._user_words({"text": self._user_message[2], "final": True})

    # Commentary (generate_reply) refused while someone has the floor is
    # sent again, as Causeur's own client does.

    def _append(
        self,
        event_cls: type[_types.InstructionsAppendEvent]
        | type[_types.ThinkingAppendEvent]
        | type[_types.CommentaryAppendEvent],
        text: str,
        delegation_id: str | None,
    ) -> None:
        if event_cls is _types.CommentaryAppendEvent and delegation_id is None:
            self._send_commentary(text, time.monotonic() + _COMMENTARY_TTL_S, _COMMENTARY_RETRY_S)
            return
        super()._append(event_cls, text, delegation_id)

    def _send_commentary(self, text: str, deadline: float, retry_s: float) -> None:
        if self._closing:
            return
        event_id = utils.shortuuid("append_")
        self._commentary[event_id] = (text, deadline, retry_s)
        self.send_event(
            _types.CommentaryAppendEvent(event_id=event_id, delegation_id=None, content=text)
        )

    def _commentary_refused(self, error: dict[str, Any]) -> bool:
        """Whether ``error`` refused commentary only because someone has the
        floor: it is then sent again later, or dropped once stale."""
        pending = self._commentary.pop(error.get("client_event_id") or "", None)
        if pending is None or error.get("message") != _COMMENTARY_BUSY:
            return False
        text, deadline, retry_s = pending
        if time.monotonic() + retry_s > deadline:
            logger.info("dropping atmee commentary: the floor was not free in time")
            return True
        asyncio.get_running_loop().call_later(
            retry_s,
            self._send_commentary,
            text,
            deadline,
            min(retry_s * 2, _COMMENTARY_MAX_RETRY_S),
        )
        return True

    def _renderer_stalled(self) -> None:
        """The renderer did not start a reply it could have: replace it."""
        face = self._atmee_model._face
        if face is not None and face._directing is self:
            face._renderer_lost("did not start a reply")

    def _cancel_delivery(self, delivery: Delivery) -> None:
        """The renderer was cut off in ``delivery`` by something other than
        Causeur: ask Causeur to cut it too, so that its clear can be answered."""
        self.send_event({"type": "playback.cancel", "stream_id": delivery.playback_id})

    def relink(self, *, force: bool = False) -> None:
        """Whether there is an avatar session to link to changed (or, with
        ``force``, it is another chain of seal keys): go on in a new speech
        session, linked as it now must be, once the avatar is not speaking. A
        replacement renderer that took over the chain needs none."""
        link = self._atmee_model._link()
        if self._closing or (not force and (link is None) == (self._linked is None)):
            self._relink_wanted = None
            return
        if not self._session_started_fut.done() or self._replying():
            # once it started, and after the reply under way
            self._relink_wanted = force or bool(self._relink_wanted)
            return
        self._relink_wanted = None
        self._restart = True
        self.send_event(_types.SessionCloseEvent())

    def _retry_relink(self) -> None:
        if self._relink_wanted is not None:
            self.relink(force=self._relink_wanted)

    async def _run_ws(self, ws_conn: aiohttp.ClientWebSocketResponse) -> None:
        try:
            await super()._run_ws(ws_conn)
        finally:
            # the speech session is over: what it was playing stops, nothing
            # the renderer says of it any more is passed on, and no camera
            # frame goes out until the next one takes images
            self._images_taken = False
            self._frame = None
            self._end_user_message()
            if self.player is not None:
                self.player.stop_all()
            self.deliveries.reset()

    def _reset_for_reconnect(self) -> None:
        super()._reset_for_reconnect()
        self._end_user_message()
        self._extensions = frozenset()
        # what was said to the last speech session means nothing to the next
        queued: list[Any] = []
        while not self._msg_ch.empty():
            queued.append(self._msg_ch.recv_nowait())
        for event in queued:
            if isinstance(event, _types.SessionCloseEvent):
                continue
            if isinstance(event, dict) and event.get("type") in _PLAYBACK_REPLIES | {_IMAGE_APPEND}:
                continue
            self._msg_ch.send_nowait(event)

    def _handle_session_closed(self, event: _types.SessionClosedEvent) -> None:
        self._close_reason = event.reason
        logger.info("atmee speech session closed", extra={"reason": event.reason})
        super()._handle_session_closed(event)

    def _check_continue(self) -> None:
        """Before reserving another speech session: whether the last one's end
        lets the conversation go on."""
        reason, self._close_reason = self._close_reason, None
        # a session that ran its length goes on; a dropped connection or the
        # server's own trouble a few times; any other end never does
        self._transient_closes = check_close(reason, self._transient_closes)

    def _session_start_event(self) -> _types.SessionStartEvent:
        """The GPT-Live start, within what a speech session lets a client set:
        the voice is the avatar's, the backend model is Atmee's, and the
        history seeding a new session (after one ran its length) fits its
        limits."""
        event = super()._session_start_event()
        session = event.session
        session.input = _fit_history(session.input, session.instructions)
        if session.audio is not None:
            session.audio.output = None
        session.triggers = None
        setattr(session, "input_transcript", INPUT_TRANSCRIPT)  # noqa: B010
        self._images_asked = self._atmee_model._vision
        if self._images_asked:
            setattr(session, "image_input", IMAGE_INPUT)  # noqa: B010
        if self._linked:
            # Causeur plays the replies on the avatar (a field of its own)
            setattr(session, "playback_control", PLAYBACK_CONTROL)  # noqa: B010
        return event

    def _build_delegation(self) -> _types.Delegation:
        # what a speech session lets a client set of the backend model
        delegation = super()._build_delegation()
        if (r := delegation.responses) is not None:
            delegation.responses = _types.ResponsesConfig(
                instructions=r.instructions, tools=r.tools, tool_choice=r.tool_choice
            )
        return delegation

    async def _release_and_close(self) -> asyncio.Future[None]:
        # the adapter closes the session this way, the session's aclose() too
        closed = await super()._release_and_close()
        self._atmee_model._sessions.discard(self)
        self._images_taken, self._frame = False, None
        if self._encoder is not None:
            self._encoder.cancel()
        if self.directing:
            self.directing = False
            face = self._atmee_model._face
            if face is not None:
                face._speech_directing(self, False)

        async def _finish() -> None:
            try:
                await closed
            finally:
                if self.player is not None:
                    await self.player.aclose()
                ended, self._speech_sessions = self._speech_sessions, []
                await end_speech_sessions(self._atmee_model._atmee, ended)

        return asyncio.ensure_future(_finish())


def _fit_history(
    items: list[_types.InputItem] | None, instructions: str | None
) -> list[_types.InputItem] | None:
    """The newest of ``items`` a speech session takes: at most 50 items and
    32,000 characters, and developer items (instructions, tool calls and
    results, as the engine renders them) within what is left of the 8,000
    characters the instructions share with them."""
    if not items:
        return items
    budget = _MAX_HISTORY_CHARS
    developer_budget = _MAX_INSTRUCTIONS_CHARS - len(instructions or "")
    kept: list[_types.InputItem] = []
    for item in reversed(items):
        chars = sum(len(getattr(part, "text", "") or "") for part in item.content)
        if len(kept) >= _MAX_HISTORY_ITEMS or chars > budget:
            break
        if item.role == "developer":
            if chars > developer_budget:
                continue  # an older, shorter one may still fit
            developer_budget -= chars
        budget -= chars
        kept.append(item)
    if len(kept) < len(items):
        logger.warning(
            "the conversation is longer than a new atmee speech session takes; it starts "
            "with the newest part",
            extra={"kept": len(kept), "dropped": len(items) - len(kept)},
        )
    kept.reverse()
    return kept or None
