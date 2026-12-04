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

"""Thin async client for the Atmee API used by the plugin.

Two resources matter here: **avatars** (read an avatar's generation and
status) and **avatar sessions** (render an avatar,
v1 or v2, into your LiveKit room for your agent, end it). Authentication is
your Atmee API key (``sk_atmee_...``) in the ``X-Api-Key`` header; the key
never reaches a browser.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json as jsonlib
import mimetypes
import os
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, get_args
from urllib.parse import unquote, urlsplit

import aiohttp

from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    NotGivenOr,
    utils,
)
from livekit.agents.utils import is_given

from .log import logger

DEFAULT_API_URL = "https://api.atmanity.us"

WaitFor = Literal["initializing", "avatar_joined"]

# The engines an avatar can be created with (see :meth:`AtmeeAPI.create_avatar`).
AvatarEngine = Literal["v1", "v2", "v2hd"]

# Deprecated: kept for code written against earlier releases.
AvatarVersion = Literal["v1", "v2"]
# What a speech session does: speech-to-speech, the agent's face events
# (render-only), or voicing the agent's text.
SpeechMode = Literal["speech", "render", "text"]
SUPPORTED_AVATAR_VERSIONS: frozenset[str] = frozenset(get_args(AvatarVersion))

# Overall budget of the start call, by the avatar's generation. A v1 start is
# acknowledged within seconds and its avatar joins within a couple of minutes.
# The first v2 session after a quiet period can take minutes to start: the API
# asks clients to allow 7 for the avatar to join, and answers `avatar_warming`
# to be asked again meanwhile. An avatar whose generation could not be read
# gets the longer budget.
_START_TOTAL_TIMEOUT: dict[str, dict[str, float]] = {
    "v1": {"initializing": 60.0, "avatar_joined": 180.0},
    "v2": {"initializing": 300.0, "avatar_joined": 450.0},
}
# How long to wait before asking again after `avatar_warming` (or an
# interrupted start) when the server gives no Retry-After, and the bounds on
# what it gives.
_WARMING_RETRY_DEFAULT = 5.0
# How often a start waiting for its avatar to join reads the session.
_JOIN_POLL_INTERVAL = 1.0
_WARMING_RETRY_BOUNDS = (1.0, 30.0)
# Engines whose avatars render a selected take (`v2pro` is V2 HD's former name).
_V2_ENGINES = frozenset({"v2", "v2hd", "v2pro"})
# An avatar's engine, by (API base, avatar id), with when it was read: the
# start budget needs it, and reading it before every start would add a round
# trip to each. It does not change for an avatar (upgrading one makes a copy);
# entries still expire, so a worker that runs for days reads it again.
_ENGINE_CACHE: dict[tuple[str, str], tuple[str | None, float]] = {}
_ENGINE_CACHE_TTL = 3600.0
_ENGINE_CACHE_MAX = 1024
# An avatar's files, as the API takes them: what a create accepts by kind.
_ASSET_LIMITS = {"image": 10 * 1024 * 1024, "voice": 12 * 1024 * 1024}
_ASSET_DEFAULT_EXTENSION = {"image": ".jpg", "voice": ".wav"}
# Statuses a build does not leave by waiting (see AtmeeAPI.wait_until_ready).
_STUCK_STATUSES = frozenset({"failed", "stalled", "draft", "awaiting_selection"})


class AtmeeException(APIError):
    """An Atmee call failed: the base of every error the plugin raises.

    ``status_code`` is the HTTP status (0 when the request never got an
    answer), ``code`` the machine-readable ``error`` field of the response
    body when the API sent one (``invalid_livekit_token``,
    ``avatar_not_renderable``, ``insufficient_credits``, ...), and
    ``message`` its human-readable text.

    An :class:`~livekit.agents.APIError`, like the errors of other LiveKit
    plugins: :class:`AtmeeStatusError` (the API answered with an error) is
    also an :class:`~livekit.agents.APIStatusError`, and
    :class:`AtmeeConnectionError` (no answer) an
    :class:`~livekit.agents.APIConnectionError`. A plain ``AtmeeException``
    is a refusal on this side (a missing key or LiveKit credential, a start
    closed before it opened a render, ...). ``retryable`` says whether the
    same call may succeed later as it is.
    """

    status_code: int
    code: str | None

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 0,
        code: str | None = None,
        retryable: bool = False,
    ) -> None:
        APIError.__init__(self, message, body=None, retryable=retryable)
        self.status_code = status_code
        self.code = code

    def __str__(self) -> str:
        parts = [self.message]
        if self.code:
            parts.append(f"[{self.code}]")
        if self.status_code:
            parts.append(f"(HTTP {self.status_code})")
        return " ".join(parts)


class AtmeeStatusError(AtmeeException, APIStatusError):
    """The Atmee API answered with an error status. ``body`` is the parsed
    response body, when it was JSON."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        code: str | None = None,
        body: object | None = None,
        retryable: bool | None = None,
    ) -> None:
        if retryable is None:
            # a 5xx may pass, unless it names a failure a retry only repeats
            retryable = code not in _FINAL_CODES
        APIStatusError.__init__(
            self, message, status_code=status_code, body=body, retryable=retryable
        )
        self.code = code


class AtmeeConnectionError(AtmeeException, APIConnectionError):
    """The Atmee API could not be reached, or did not answer in time."""

    def __init__(self, message: str) -> None:
        APIConnectionError.__init__(self, message, retryable=True)
        self.status_code = 0
        self.code = None

    def __str__(self) -> str:
        return AtmeeException.__str__(self)


class AtmeeNoCapacityError(AtmeeStatusError):
    """Every rendering worker is busy (HTTP 503 ``no_capacity``).

    Never retried by the client: a render slot frees up on the order of
    seconds to minutes, not the milliseconds a transport retry covers.
    ``retry_after`` is the server's hint in seconds, when it sent one.
    """

    def __init__(
        self, message: str, *, retry_after: float | None = None, body: object | None = None
    ) -> None:
        super().__init__(message, status_code=503, code="no_capacity", body=body, retryable=True)
        self.retry_after = retry_after


class AtmeeAvatarWarmingError(AtmeeStatusError):
    """The render could not start yet, and nothing was billed (HTTP 503):
    ``avatar_warming``, a v2 avatar is still getting ready to render, or
    ``avatar_start_interrupted``, the render ended before the avatar joined.

    :meth:`AtmeeAPI.create_avatar_session` asks again by itself within its
    start budget; this is raised only once that budget is spent.
    ``retry_after`` is the server's hint in seconds, when it sent one.
    """

    def __init__(
        self,
        message: str,
        *,
        code: str,
        retry_after: float | None = None,
        body: object | None = None,
    ) -> None:
        super().__init__(message, status_code=503, code=code, body=body, retryable=True)
        self.retry_after = retry_after


_RETRYABLE_START_CODES = frozenset({"avatar_warming", "avatar_start_interrupted"})
# 5xx answers that a retry only repeats: the request itself, or this
# deployment, rules the render out until something changes.
_FINAL_CODES = frozenset(
    {
        "avatar_start_failed",  # 502: the renderer refused this avatar or request
        "avatar_join_timeout",  # 504: the avatar did not join; fix the cause first
        "avatar_version_unavailable",
        "avatar_sessions_disabled",
        "hosted_room_unavailable",
        "daily_unavailable",
        "voice_samples_unavailable",
        "embed_disabled",
    }
)


class AtmeeAvatarNotReadyError(AtmeeStatusError):
    """The avatar cannot be rendered yet (HTTP 409 ``avatar_not_renderable``):
    it has no portrait, or its appearance is still being processed."""


class AtmeeAvatarBusyError(AtmeeStatusError):
    """The avatar is in another live session of this account, and the
    rendering capacity refused a second one (HTTP 409 ``avatar_busy``);
    nothing was billed. ``live_session_id`` names that session when it was
    started through the API: end it, or try again once it has ended."""

    def __init__(
        self, message: str, *, live_session_id: str | None = None, body: object | None = None
    ) -> None:
        super().__init__(message, status_code=409, code="avatar_busy", body=body)
        self.live_session_id = live_session_id


def _warn_avatar_version(avatar_version: NotGivenOr[str]) -> None:
    # Accepted for code written against earlier releases; the avatar decides.
    if is_given(avatar_version):
        logger.warning(
            "avatar_version is deprecated and ignored, the avatar's own engine decides how it "
            "renders"
        )


def _check_wait_for(wait_for: str) -> None:
    allowed = get_args(WaitFor)
    if wait_for not in allowed:
        raise ValueError(
            f"wait_for must be one of {', '.join(repr(v) for v in allowed)}, got {wait_for!r}"
        )


@dataclass
class AvatarSessionInfo:
    """The ``202`` body of ``POST /v1/avatar_sessions``."""

    session_id: str
    status: str
    avatar_participant_identity: str
    agent_identity: str
    room_name: str
    max_duration_seconds: int
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass
class SpeechSessionInfo:
    """The ``201`` body of ``POST /v1/speech_sessions``: where to connect, and
    the one-time ``token`` that admits the connection (valid 60 seconds)."""

    session_id: str
    url: str
    token: str = field(repr=False)
    duration_seconds: int = 0
    raw: dict[str, Any] = field(default_factory=dict, repr=False)
    mode: str | None = None
    """What the session does (``speech``, ``render`` or ``text``), when the
    start named a mode or a link; None for today's speech-to-speech."""
    avatar_session_id: str | None = None
    """The avatar session the session is linked to; None when it is not
    linked, and then no prompts are sealed for any renderer."""


@dataclass
class AvatarInfo:
    """What ``GET /v1/avatars/{avatarId}`` reports about an avatar.

    ``kind`` (``conversational`` | ``render_only``) says whether the avatar has
    a voice and persona; ``engine`` is its generation as the API reports it
    (``"v1"``, ``"v2"`` or ``"v2hd"``; ``None`` when the API names none).
    """

    avatar_id: str
    status: str
    kind: str | None = None
    name: str | None = None
    engine: str | None = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def ready(self) -> bool:
        """Whether it can be rendered: built, and for a v2 avatar, serving a take.

        ``readyToChat`` is not enough on its own: a render-only avatar (one
        made from a portrait alone) is never ready to *chat*, having no
        persona or voice, yet renders as soon as it is built.
        """
        if self.raw.get("readyToChat") is True:
            return True
        if self.status != "ready":
            return False
        return self.engine not in _V2_ENGINES or bool(self.raw.get("servingCandidateId"))


class AtmeeAPI:
    """Async client for the Atmee API.

    Args:
        api_key: your ``sk_atmee_...`` key; defaults to ``ATMEE_API_KEY``.
        api_url: API base; defaults to ``ATMEE_API_URL`` or ``https://api.atmanity.us``.
        conn_options: retry/timeout policy. ``timeout`` bounds the connect of
            every request and each attempt of the calls that are safe to
            repeat (reading and ending a session, reading an avatar), which
            are retried ``max_retry`` times on transport failures and 5xx
            answers. Starting a session is never repeated and has a budget
            of its own.
        session: an ``aiohttp.ClientSession`` to reuse. Inside a LiveKit job the
            worker's shared session is used; outside (scripts, tests) a private
            one is created and closed by :meth:`aclose`.
    """

    def __init__(
        self,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        api_url: NotGivenOr[str] = NOT_GIVEN,
        *,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        session: aiohttp.ClientSession | None = None,
    ) -> None:
        key = api_key or os.getenv("ATMEE_API_KEY")
        if not key:
            raise AtmeeException(
                "ATMEE_API_KEY must be set (or pass api_key=...); create one at "
                "https://www.atmee.ai/studio/api-keys"
            )
        self._api_key = key
        self._api_url = (api_url or os.getenv("ATMEE_API_URL") or DEFAULT_API_URL).rstrip("/")
        _check_api_url(self._api_url)
        self._conn_options = conn_options
        self._session = session
        self._owns_session = False

    # --- avatar sessions -------------------------------------------------

    async def create_avatar_session(
        self,
        avatar_id: str,
        *,
        livekit_url: str,
        livekit_token: str,
        agent_identity: str | None = None,
        max_duration_seconds: int | None = None,
        metadata: dict[str, Any] | None = None,
        wait_for: WaitFor = "initializing",
        avatar_version: NotGivenOr[str] = NOT_GIVEN,
        stop: asyncio.Event | None = None,
        replaces_session_id: str | None = None,
    ) -> AvatarSessionInfo:
        """Render ``avatar_id`` into the room ``livekit_token`` grants.

        ``livekit_token`` is a LiveKit access token you minted with YOUR
        project's secret for the avatar participant: ``kind=agent``, a
        ``roomJoin`` grant for your room, and the ``lk.publish_on_behalf``
        attribute naming your agent (:class:`AvatarSession` does this for
        you). Returns as soon as the rendering worker acknowledged the start,
        or once the avatar joined with ``wait_for="avatar_joined"``: the start
        is then acknowledged at once and the session read until its avatar is
        in the room (a request held open that long would outlast the proxies
        in front of the API). A session whose avatar does not join in time,
        or fails first, is ended before this raises.

        Any avatar renders as what it is, v1 or v2; the request names no
        generation. The call first reads the avatar's generation to know how
        long the start may take: a v1 start may take up to 1 minute (3 with
        ``wait_for="avatar_joined"``). The first v2 session after a quiet
        period can take minutes, so a v2 start may take up to 5 (7.5), and
        while the API answers ``avatar_warming`` or ``avatar_start_interrupted``
        (nothing billed) it asks again after the ``Retry-After`` given.

        Once ``stop`` is set, the call asks no more: it raises an
        ``AtmeeException`` with ``code="closed"`` instead of asking again. A
        request already sent is still awaited, since it may open a session
        that must then be ended.

        ``replaces_session_id`` names one of your avatar sessions of the same
        avatar, live or ended, that this one replaces (a renderer your agent
        lost): the new renderer then opens the sealed prompts of the speech
        sessions linked to the old one. Not yours: ``404
        avatar_session_not_found``; another avatar's: ``422
        replaces_other_avatar``; already replaced: ``409
        avatar_session_replaced``. Nothing is reserved on any of these.
        """
        _check_wait_for(wait_for)
        _warn_avatar_version(avatar_version)
        payload: dict[str, Any] = {
            "avatarId": avatar_id,
            "livekitUrl": livekit_url,
            "livekitToken": livekit_token,
        }
        if agent_identity:
            payload["agentIdentity"] = agent_identity
        if max_duration_seconds is not None:
            payload["maxDurationSeconds"] = int(max_duration_seconds)
        if metadata:
            payload["metadata"] = metadata
        if replaces_session_id:
            payload["replacesSessionId"] = replaces_session_id
        # `?waitFor=avatar_joined` is never sent: it holds the request open
        # until the avatar joins, minutes for a v2 avatar's first start, and
        # the proxies in front of the API cut a response off after 120 s
        # (HTTP 524), leaving a session that may be open with no id to end
        # it by. The start is acknowledged at once instead, and the join is
        # waited for by reading the session (_wait_until_joined).
        # Never retried on a timeout or a 5xx: the POST reserves and bills a
        # session as soon as the server accepts it, so asking again could open
        # a second render for the same room. Only the answers that say nothing
        # was reserved (`avatar_warming`, `avatar_start_interrupted`) are asked
        # again, within the start budget.
        loop = asyncio.get_running_loop()
        budget = await self._start_budget(avatar_id, wait_for)
        deadline = loop.time() + budget
        while True:
            if stop is not None and stop.is_set():
                raise AtmeeException("the avatar session start was stopped", code="closed")
            try:
                data = await self._request(
                    "POST",
                    "/v1/avatar_sessions",
                    json=payload,
                    retry=False,
                    total_timeout=max(1.0, deadline - loop.time()),
                )
                break
            except AtmeeAvatarWarmingError as e:
                pause = e.retry_after if e.retry_after is not None else _WARMING_RETRY_DEFAULT
                pause = min(max(pause, _WARMING_RETRY_BOUNDS[0]), _WARMING_RETRY_BOUNDS[1])
                if loop.time() + pause >= deadline:
                    raise
                logger.info(
                    "atmee avatar render not started yet; asking again",
                    extra={"code": e.code, "retry_in": pause},
                )
                # nothing is reserved while waiting: a stop ends the wait at once
                await _pause(stop, pause)
        session_id = data.get("sessionId")
        if not isinstance(session_id, str) or not session_id:
            raise AtmeeException(
                f"the Atmee API accepted the avatar session but returned no sessionId: {data!r}",
                code="invalid_response",
            )
        info = AvatarSessionInfo(
            session_id=session_id,
            status=str(data.get("status", "")),
            avatar_participant_identity=str(data.get("avatarParticipantIdentity", "")),
            agent_identity=str(data.get("agentIdentity", "")),
            room_name=str(data.get("roomName", "")),
            max_duration_seconds=int(data.get("maxDurationSeconds") or 0),
            raw=data,
        )
        if wait_for == "avatar_joined" and info.status != "avatar_joined":
            await self._wait_until_joined(info, deadline=deadline, stop=stop)
        return info

    async def _wait_until_joined(
        self, info: AvatarSessionInfo, *, deadline: float, stop: asyncio.Event | None
    ) -> None:
        """Wait, reading the session, until its avatar is in the room.

        The session is open from here on: whatever ends the wait other than
        the join (the session failing, ``stop``, the budget running out) ends
        it before raising, so no render is left billing with nobody to end it.
        """
        loop = asyncio.get_running_loop()
        error: AtmeeException | None = None
        while True:
            try:
                status = await self.get_avatar_session(info.session_id)
            except AtmeeConnectionError:
                status = {}  # a missed read is not a failed start: read again
            except AtmeeException as e:
                error = e
                break
            if status.get("avatarJoinedAt"):
                info.status = "avatar_joined"
                return
            state = status.get("status")
            if state in ("completed", "failed"):
                code = status.get("failureCode") or status.get("endReason") or str(state)
                error = AtmeeStatusError(
                    f"the avatar session ended before the avatar joined ({code})",
                    status_code=409,
                    code=str(code),
                    body=status,
                    retryable=False,
                )
                break
            if stop is not None and stop.is_set():
                error = AtmeeException(
                    "the avatar session start was stopped before the avatar joined",
                    code="closed",
                )
                break
            remaining = deadline - loop.time()
            if remaining <= 0:
                error = AtmeeException(
                    "the avatar did not join the room in time; it joins once your agent is "
                    "in the room",
                    code="avatar_join_timeout",
                    retryable=True,
                )
                break
            await _pause(stop, min(_JOIN_POLL_INTERVAL, remaining))
        await self._end_quietly(info.session_id)
        raise error

    async def _end_quietly(self, session_id: str) -> None:
        try:
            await self.end_avatar_session(session_id)
        except Exception as e:
            logger.warning(
                "failed to end an atmee avatar session that did not start as asked; the "
                "session ceiling will settle it",
                extra={"session_id": session_id, "error": str(e)},
            )

    async def _start_budget(self, avatar_id: str, wait_for: WaitFor) -> float:
        """How long a start of ``avatar_id`` may take, from its generation."""
        loop = asyncio.get_running_loop()
        key = (self._api_url, avatar_id)
        cached = _ENGINE_CACHE.get(key)
        if cached is not None and loop.time() - cached[1] < _ENGINE_CACHE_TTL:
            return _START_TOTAL_TIMEOUT[_generation(cached[0])][wait_for]
        try:
            info = await self._get_avatar(
                avatar_id, deadline=asyncio.get_running_loop().time() + self._conn_options.timeout
            )
        except AtmeeException as e:
            # A key without read access to the avatar, or a slow read: allow
            # for the slower generation; the start reports real failures.
            logger.debug(
                "could not read the atmee avatar's generation; allowing for a v2 start",
                extra={"avatar_id": avatar_id, "error": str(e)},
            )
            return _START_TOTAL_TIMEOUT["v2"][wait_for]
        if len(_ENGINE_CACHE) >= _ENGINE_CACHE_MAX:
            _ENGINE_CACHE.clear()
        _ENGINE_CACHE[key] = (info.engine, loop.time())
        return _START_TOTAL_TIMEOUT[_generation(info.engine)][wait_for]

    async def end_avatar_session(self, session_id: str) -> dict[str, Any]:
        """Stop billing for a session now. Idempotent: ending an ended session
        answers normally with ``alreadyEnded: true``. Does not remove the avatar
        from your room — :meth:`AvatarSession.aclose` does that."""
        return await self._request("POST", f"/v1/avatar_sessions/{session_id}/end")

    async def get_avatar_session(self, session_id: str) -> dict[str, Any]:
        return await self._request("GET", f"/v1/avatar_sessions/{session_id}")

    # --- speech sessions -----------------------------------------------------

    async def create_speech_session(
        self,
        avatar_id: str,
        *,
        max_duration_seconds: int | None = None,
        language: str | None = None,
        settings: dict[str, Any] | None = None,
        mode: SpeechMode | None = None,
        avatar_session_id: str | None = None,
    ) -> SpeechSessionInfo:
        """Reserve a speech-to-speech session with ``avatar_id``'s persona and voice.

        Answers with the WebSocket ``url`` and a ``token`` that admits one
        connection within 60 seconds; :class:`~livekit.plugins.atmee.realtime.RealtimeModel`
        does this for every connection it opens. ``settings`` pins
        ``session.start`` fields from your backend (``persona``, ``facts``,
        ``welcome``, ...): the client can no longer set them. Billed by the
        minute once connected; a session nobody connects to costs nothing.
        Never retried: each call reserves a session.

        ``mode`` is what the session does: ``"speech"`` (speech-to-speech, the
        default), ``"render"`` (the agent's emotion and gesture events in,
        sealed prompts out; not billed) or ``"text"`` (it voices your agent's
        text). ``avatar_session_id`` links it to one of your live avatar
        sessions, whose renderer the avatar's prompts are then sealed for; the
        answer echoes it (:attr:`SpeechSessionInfo.avatar_session_id`) only
        when the session is linked.
        """
        payload: dict[str, Any] = {"avatarId": avatar_id}
        if mode is not None:
            payload["mode"] = mode
        if avatar_session_id:
            payload["avatarSessionId"] = avatar_session_id
        if max_duration_seconds is not None:
            payload["maxDurationSeconds"] = int(max_duration_seconds)
        if language:
            payload["language"] = language
        if settings:
            payload["settings"] = settings
        data = await self._request("POST", "/v1/speech_sessions", json=payload, retry=False)
        session_id, url, token = data.get("sessionId"), data.get("url"), data.get("token")
        if not all(isinstance(v, str) and v for v in (session_id, url, token)):
            raise AtmeeException(
                "the Atmee API accepted the speech session but returned no url or token",
                code="invalid_response",
            )
        return SpeechSessionInfo(
            session_id=str(session_id),
            url=str(url),
            token=str(token),
            duration_seconds=int(data.get("actualDurationSeconds") or 0),
            mode=str(data["mode"]) if isinstance(data.get("mode"), str) else None,
            avatar_session_id=(
                str(data["avatarSessionId"])
                if isinstance(data.get("avatarSessionId"), str)
                else None
            ),
            raw={k: v for k, v in data.items() if k != "token"},
        )

    async def end_speech_session(self, session_id: str) -> dict[str, Any]:
        """End a speech session now. Idempotent."""
        return await self._request("POST", f"/v1/speech_sessions/{session_id}/end")

    async def get_speech_session(self, session_id: str) -> dict[str, Any]:
        return await self._request("GET", f"/v1/speech_sessions/{session_id}")

    # --- avatars -----------------------------------------------------------

    async def create_avatar(
        self,
        name: str,
        image: str | Path | bytes,
        *,
        voice: str | Path | bytes | None = None,
        engine: NotGivenOr[AvatarEngine] = NOT_GIVEN,
        description: str | None = None,
        content_type: str | None = None,
        voice_content_type: str | None = None,
        avatar_version: NotGivenOr[str] = NOT_GIVEN,
    ) -> str:
        """Create an avatar from a portrait (and a voice sample) and return its id.

        ``image`` and ``voice`` are each a file path, the file's bytes or an
        ``https://`` URL; ``content_type`` and ``voice_content_type`` name
        what bytes hold (JPEG and WAV when not given).

        - ``engine="v1"`` (the default): a talking head from the portrait
          alone, ready to render at once. A voice is optional.
        - ``engine="v2"`` or ``"v2hd"`` (Atmee V2 / V2 HD): needs the
          portrait and a voice sample (10 to 60 s), and a plan that includes
          it (``403 v2_access_required`` / ``v2hd_access_required``). Lip
          sync is best when your agent speaks with that voice. It builds in
          the background, which takes minutes: :meth:`wait_until_ready`
          before rendering it.

        ``avatar_version`` is accepted for code written against earlier
        releases and ignored, as it always was: ``engine`` picks the engine.
        """
        _warn_avatar_version(avatar_version)
        chosen: str = engine if is_given(engine) else "v1"
        if chosen == "v2pro":
            chosen = "v2hd"  # V2 HD's former name
        if chosen not in get_args(AvatarEngine):
            raise ValueError(f"engine must be one of 'v1', 'v2', 'v2hd', got {chosen!r}")
        if chosen != "v1" and voice is None:
            raise ValueError(f"a {chosen} avatar needs a voice sample: pass voice=...")

        manifest: dict[str, Any] = {"schemaVersion": 1, "name": name}
        if description:
            manifest["description"] = description
        if chosen != "v1":
            manifest["engine"] = chosen
        assets: dict[str, str | Path | bytes] = {"image": image}
        if voice is not None:
            assets["voice"] = voice

        if all(_is_url(a) for a in assets.values()):
            # the API fetches them itself
            manifest["assets"] = {kind: {"url": str(a)} for kind, a in assets.items()}
            created = await self._request(
                "POST", "/v1/avatars", json=manifest, retry=False, total_timeout=120.0
            )
        elif list(assets) == ["image"]:
            # a v1 avatar from a portrait file: the plain image upload
            blob, filename, ctype = await self._asset("image", image, content_type)
            form = aiohttp.FormData()
            form.add_field("name", name)
            if description:
                form.add_field("description", description)
            form.add_field("file", blob, filename=filename, content_type=ctype)
            created = await self._request(
                "POST", "/v1/avatars", data=form, retry=False, total_timeout=120.0
            )
        else:
            # files: an avatar bundle, the manifest beside one image and one sample
            bundle = io.BytesIO()
            with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("avatar.json", jsonlib.dumps(manifest))
                for kind, asset in assets.items():
                    ctype_hint = content_type if kind == "image" else voice_content_type
                    blob, filename, _ = await self._asset(kind, asset, ctype_hint)
                    zf.writestr(f"{kind}/{filename}", blob)
            form = aiohttp.FormData()
            form.add_field(
                "file", bundle.getvalue(), filename="avatar.zip", content_type="application/zip"
            )
            created = await self._request(
                "POST", "/v1/avatars", data=form, retry=False, total_timeout=300.0
            )
        avatar_id = created.get("avatarId") or created.get("id")
        if not isinstance(avatar_id, str) or not avatar_id:
            raise AtmeeException(
                f"the Atmee API accepted the avatar but returned no id: {created!r}",
                code="invalid_response",
            )
        return avatar_id

    async def _asset(
        self, kind: str, asset: str | Path | bytes, content_type: str | None
    ) -> tuple[bytes, str, str]:
        """An avatar file's bytes, a file name with the right extension, and
        its type. A URL is downloaded (without your API key)."""
        if isinstance(asset, bytes):
            blob, name = asset, ""
        elif _is_url(asset):
            blob, fetched_type = await self._download(str(asset), _ASSET_LIMITS[kind])
            name = os.path.basename(unquote(urlsplit(str(asset)).path))
            content_type = content_type or fetched_type
        else:
            path = Path(asset)
            blob, name = await asyncio.to_thread(path.read_bytes), path.name
        if len(blob) > _ASSET_LIMITS[kind]:
            raise ValueError(f"the {kind} is larger than {_ASSET_LIMITS[kind] // 2**20} MB")
        extension = os.path.splitext(name)[1].lower()
        if not extension:
            extension = (
                mimetypes.guess_extension(content_type or "") or _ASSET_DEFAULT_EXTENSION[kind]
            )
        ctype = content_type or mimetypes.guess_type("x" + extension)[0]
        ctype = ctype or ("image/jpeg" if kind == "image" else "audio/wav")
        return blob, (os.path.splitext(name)[0] or kind) + extension, ctype

    async def _download(self, url: str, limit: int) -> tuple[bytes, str | None]:
        try:
            async with self._ensure_session().get(
                url, timeout=aiohttp.ClientTimeout(total=120.0)
            ) as response:
                if not response.ok:
                    raise AtmeeException(
                        f"could not download {url}: HTTP {response.status}", code="fetch_failed"
                    )
                # read() returns what has arrived so far, not the whole body:
                # gather it, and stop once it is larger than allowed
                chunks: list[bytes] = []
                size = 0
                async for chunk in response.content.iter_chunked(64 * 1024):
                    chunks.append(chunk)
                    size += len(chunk)
                    if size > limit:
                        break
                blob = b"".join(chunks)
                ctype = response.headers.get("Content-Type", "").split(";")[0].strip() or None
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            raise AtmeeConnectionError(f"could not download {url}: {e}") from e
        return blob, ctype

    async def wait_until_ready(
        self, avatar_id: str, *, timeout: float = 1800.0, poll_interval: float = 5.0
    ) -> AvatarInfo:
        """Wait until ``avatar_id`` can be rendered, and return it.

        A v1 avatar is ready at once; a v2 avatar builds for minutes. Raises
        :class:`AtmeeAvatarNotReadyError` (``code`` the avatar's status) when
        the build stopped where waiting does not help: ``failed``,
        ``stalled``, ``draft`` (an input is missing) or ``awaiting_selection``
        (pick a take in the Atmee studio), and :class:`AtmeeConnectionError`
        once ``timeout`` seconds passed.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            info = await self.get_avatar(avatar_id)
            if info.ready:
                return info
            if info.status in _STUCK_STATUSES:
                raise AtmeeAvatarNotReadyError(
                    f"the avatar is {info.status} and will not get ready by waiting",
                    status_code=409,
                    code=info.status,
                    body=info.raw,
                    retryable=False,
                )
            if loop.time() + poll_interval > deadline:
                raise AtmeeConnectionError(
                    f"the avatar was still {info.status or 'building'} after {timeout:.0f} s"
                )
            await asyncio.sleep(poll_interval)

    async def get_avatar(self, avatar_id: str) -> AvatarInfo:
        return await self._get_avatar(avatar_id)

    async def _get_avatar(self, avatar_id: str, *, deadline: float | None = None) -> AvatarInfo:
        return _avatar_info(
            await self._request("GET", f"/v1/avatars/{avatar_id}", deadline=deadline)
        )

    # --- plumbing ------------------------------------------------------------

    def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is not None and not self._session.closed:
            return self._session
        try:
            self._session = utils.http_context.http_session()
        except RuntimeError:
            # Outside a LiveKit job (a script creating avatars, tests): own one.
            self._session = aiohttp.ClientSession()
            self._owns_session = True
        return self._session

    async def aclose(self) -> None:
        """Close the HTTP session if this client created it."""
        if self._owns_session and self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None
        self._owns_session = False

    async def __aenter__(self) -> AtmeeAPI:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json: dict[str, Any] | None = None,
        data: aiohttp.FormData | None = None,
        params: dict[str, str] | None = None,
        retry: bool = True,
        total_timeout: float | None = None,
        deadline: float | None = None,
    ) -> dict[str, Any]:
        """One API call with the plugin's retry policy: transport errors and
        5xx answers are retried up to ``conn_options.max_retry`` times after the
        first attempt; a 503 ``no_capacity`` or ``avatar_warming``, a 5xx that
        names a final failure (``_FINAL_CODES``) and every 4xx are final.
        ``retry=False`` for calls that are not idempotent (creating a session).

        Each attempt is bounded by ``total_timeout``, ``conn_options.timeout``
        when none is given; ``deadline`` (event-loop time) bounds the whole
        call, retries and the pauses between them included."""
        loop = asyncio.get_running_loop()
        attempts = self._conn_options.max_retry + 1 if retry else 1
        per_attempt = self._conn_options.timeout if total_timeout is None else total_timeout
        last_error: Exception | None = None
        for attempt in range(attempts):
            attempt_timeout = per_attempt
            if deadline is not None:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    # the budget ran out: report a timeout, keep the last failure as its cause
                    raise AtmeeConnectionError(f"{method} {path} timed out") from last_error
                attempt_timeout = min(per_attempt, remaining)
            try:
                async with self._ensure_session().request(
                    method,
                    f"{self._api_url}{path}",
                    headers={"X-Api-Key": self._api_key, "Accept": "application/json"},
                    json=json,
                    data=data,
                    params=params,
                    timeout=aiohttp.ClientTimeout(
                        sock_connect=self._conn_options.timeout, total=attempt_timeout
                    ),
                ) as response:
                    if response.ok:
                        if response.status == 204 or response.content_length == 0:
                            return {}
                        try:
                            payload = await response.json(content_type=None)
                        except ValueError as e:
                            raise AtmeeException(
                                "the Atmee API returned an invalid JSON response",
                                status_code=response.status,
                                code="invalid_response",
                            ) from e
                        return payload if isinstance(payload, dict) else {"data": payload}
                    raise await _error_from_response(response)
            except AtmeeStatusError as e:
                if (
                    e.status_code >= 500
                    and e.retryable
                    and not isinstance(e, AtmeeNoCapacityError | AtmeeAvatarWarmingError)
                ):
                    last_error = e
                else:
                    raise
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                last_error = AtmeeConnectionError(f"could not reach the Atmee API: {e}")
                last_error.__cause__ = e
            if attempt < attempts - 1:
                logger.warning(
                    "atmee api call failed; retrying",
                    extra={"path": path, "attempt": attempt + 1, "error": str(last_error)},
                )
                pause = self._conn_options.retry_interval
                if deadline is not None:
                    pause = min(pause, max(0.0, deadline - loop.time()))
                await asyncio.sleep(pause)
        assert last_error is not None
        raise last_error


_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}


async def _pause(stop: asyncio.Event | None, seconds: float) -> None:
    """Wait ``seconds``, or until ``stop`` is set."""
    if stop is None:
        await asyncio.sleep(seconds)
        return
    with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(stop.wait(), timeout=seconds)


def _check_api_url(url: str) -> None:
    """Refuse a plaintext API base: the API key and the avatar's LiveKit join
    token travel in every request. Plain ``http`` is allowed only for a
    loopback host (local development, tests)."""
    parsed = urlsplit(url)
    if parsed.scheme == "https":
        return
    if parsed.scheme == "http" and (parsed.hostname or "") in _LOOPBACK_HOSTS:
        return
    raise AtmeeException(
        f"api_url must be an https:// URL (plain http only for localhost), got {url!r}"
    )


def _retry_after(response: aiohttp.ClientResponse) -> float | None:
    header = response.headers.get("Retry-After")
    if not header:
        return None
    try:
        return float(header)
    except ValueError:
        return None


async def _error_from_response(response: aiohttp.ClientResponse) -> AtmeeException:
    text = await response.text()
    code: str | None = None
    message = text.strip() or response.reason or f"HTTP {response.status}"
    try:
        body = await response.json(content_type=None)
    except Exception:
        body = None
    if isinstance(body, dict):
        code = body.get("error") if isinstance(body.get("error"), str) else None
        message = str(body.get("message") or body.get("detail") or message)
    if response.status == 503 and code == "no_capacity":
        return AtmeeNoCapacityError(message, retry_after=_retry_after(response), body=body)
    if response.status == 503 and code in _RETRYABLE_START_CODES:
        return AtmeeAvatarWarmingError(
            message, code=code, retry_after=_retry_after(response), body=body
        )
    if response.status == 409 and code == "avatar_not_renderable":
        return AtmeeAvatarNotReadyError(message, status_code=409, code=code, body=body)
    if response.status == 409 and code == "avatar_busy":
        live = body.get("liveSessionId") if isinstance(body, dict) else None
        return AtmeeAvatarBusyError(
            message, live_session_id=live if isinstance(live, str) and live else None, body=body
        )
    return AtmeeStatusError(message, status_code=response.status, code=code, body=body)


def _is_url(asset: str | Path | bytes) -> bool:
    return isinstance(asset, str) and asset.startswith(("http://", "https://"))


def _generation(engine: str | None) -> str:
    return "v2" if engine in _V2_ENGINES else "v1"


def _avatar_info(data: dict[str, Any]) -> AvatarInfo:
    engine = data.get("engine")
    return AvatarInfo(
        avatar_id=str(data.get("avatarId") or data.get("id") or ""),
        status=str(data.get("status", "")),
        kind=data.get("kind"),
        name=data.get("name"),
        engine=engine if isinstance(engine, str) and engine else None,
        raw=data,
    )
