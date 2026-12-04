"""Unit tests for the Atmee avatar plugin: the ``AtmeeAPI`` client against a local
scripted Atmee API, and the ``AvatarSession`` lifecycle in a faked LiveKit room."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
import zipfile
from collections import defaultdict, deque
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import aiohttp
import jwt
import pytest
import pytest_asyncio
from aiohttp import web
from aiohttp.test_utils import TestServer

import livekit.plugins.atmee.api as atmee_api
import livekit.plugins.atmee.avatar as atmee_avatar
from livekit import api as lk_api, rtc
from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    Plugin,
)
from livekit.agents.voice.avatar import AvatarSession as BaseAvatarSession, DataStreamAudioOutput
from livekit.agents.voice.io import AgentOutput, AudioOutput, AudioOutputCapabilities
from livekit.plugins import atmee
from livekit.plugins.atmee import (
    AtmeeAPI,
    AtmeeAvatarBusyError,
    AtmeeAvatarNotReadyError,
    AtmeeAvatarWarmingError,
    AtmeeConnectionError,
    AtmeeException,
    AtmeeNoCapacityError,
    AtmeeStatusError,
)
from livekit.plugins.atmee.avatar import _AvatarAudioOutput

pytestmark = [pytest.mark.unit, pytest.mark.plugin("atmee")]

AVATAR_ID = "0f0e0d0c-0b0a-4908-8706-050403020100"
AVATAR_EVENT = "causeur.avatar.event"
SESSION_ID = "11111111-2222-4333-8444-555555555555"
SESSION_ID2 = "66666666-7777-4888-8999-aaaaaaaaaaaa"
LIVEKIT_SECRET = "the-developers-secret-the-developers-secret"
START = "/v1/avatar_sessions"
SESSION = f"/v1/avatar_sessions/{SESSION_ID}"
END = f"{SESSION}/end"
FAST = APIConnectOptions(max_retry=1, retry_interval=0.0, timeout=5.0)
STARTED = {
    "sessionId": SESSION_ID,
    "status": "initializing",
    "avatarParticipantIdentity": "atmee-avatar-agent",
    "agentIdentity": "my-agent",
    "roomName": "dev-room-42",
    "maxDurationSeconds": 3600,
    "billingMode": "metered",
}


class FakeAtmee:
    """A scripted Atmee API: answers each (method, path) from a queue and records
    every request; ``session`` is an HTTP client for it."""

    def __init__(self) -> None:
        self.requests: list[SimpleNamespace] = []
        self.answers: dict[tuple[str, str], deque[dict[str, Any]]] = defaultdict(deque)
        self.session: aiohttp.ClientSession
        self.ws_close = 0
        self.ws_start_then_close = 0
        self.ws_received: list[dict[str, Any]] = []
        # a Causeur speech server: answers `session.start` with
        # `session.started` and then `ws_after_start`; `sockets` are the open
        # connections, to push messages on or drop
        self.ws_started = False
        self.ws_after_start: list[dict[str, Any]] = []
        self.sockets: list[web.WebSocketResponse] = []
        self.ws_by_socket: list[list[dict[str, Any]]] = []
        # answers each message a connection gets, after it is recorded
        self.on_ws: Any = None

    def script(
        self, method: str, path: str, status: int, payload: Any = None, *, times: int = 1, **kw: Any
    ) -> None:
        """Queue an answer; ``kw`` takes ``body`` (text), ``headers`` and ``delay``."""
        self.answers[(method, path)].extend([{"status": status, "payload": payload, **kw}] * times)

    def calls(self, method: str, path: str) -> list[SimpleNamespace]:
        return [r for r in self.requests if (r.method, r.path) == (method, path)]

    async def handle(self, request: web.Request) -> web.StreamResponse:
        call = SimpleNamespace(
            method=request.method, path=request.path, query=dict(request.query), json=None
        )
        call.headers = dict(request.headers)
        call.form = None
        if request.path == "/ws":
            # a speech server: records the handshake; drops the next `ws_close`
            # connections at once, and reads what the others are sent
            self.requests.append(call)
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            if self.ws_close > 0:
                self.ws_close -= 1
                await ws.close()
                return ws
            if self.ws_start_then_close > 0:
                # the next ones start, then drop with no reason given
                self.ws_start_then_close -= 1
                await ws.receive()  # session.start
                await ws.send_json({"type": "session.started", "session": {"id": "live_x"}})
                await ws.close()
                return ws
            self.sockets.append(ws)
            received: list[dict[str, Any]] = []
            self.ws_by_socket.append(received)
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    event = json.loads(msg.data)
                    self.ws_received.append(event)
                    received.append(event)
                    if self.ws_started and event.get("type") == "session.start":
                        await ws.send_json(
                            {
                                "type": "session.started",
                                "session": {"id": "live_x", "extensions": [AVATAR_EVENT]},
                            }
                        )
                        for message in self.ws_after_start:
                            await ws.send_json(message)
                    if self.on_ws is not None:
                        await self.on_ws(ws, event)
            return ws
        if request.content_type == "application/json":
            call.json = await request.json()
        elif request.content_type == "multipart/form-data":
            form = await request.post()
            call.form = {
                k: (v.file.read() if isinstance(v, web.FileField) else v) for k, v in form.items()
            }
        self.requests.append(call)
        if not (queue := self.answers.get((request.method, request.path))):
            return web.json_response({"error": "unscripted"}, status=404)
        a = queue.popleft()
        await asyncio.sleep(a.get("delay", 0))
        if chunks := a.get("chunks"):
            # a body that arrives in parts, as a slow download does
            response = web.StreamResponse(status=a["status"], headers=a.get("headers"))
            await response.prepare(request)
            for chunk in chunks:
                await response.write(chunk)
                await asyncio.sleep(0.01)
            await response.write_eof()
            return response
        if a["payload"] is not None:
            return web.json_response(a["payload"], status=a["status"], headers=a.get("headers"))
        return web.Response(status=a["status"], text=a.get("body", ""), headers=a.get("headers"))


@pytest.fixture(autouse=True)
def _fresh_engine_cache() -> None:
    atmee_api._ENGINE_CACHE.clear()


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ATMEE_API_KEY", "sk_atmee_test")
    monkeypatch.setenv("LIVEKIT_URL", "wss://dev.livekit.cloud")
    monkeypatch.setenv("LIVEKIT_API_KEY", "APIdevkey")
    monkeypatch.setenv("LIVEKIT_API_SECRET", LIVEKIT_SECRET)


@pytest_asyncio.fixture
async def fake(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[FakeAtmee]:
    fa, app = FakeAtmee(), web.Application()
    app.router.add_route("*", "/{tail:.*}", fa.handle)
    async with TestServer(app) as server, aiohttp.ClientSession() as fa.session:
        monkeypatch.setenv("ATMEE_API_URL", str(server.make_url("")).rstrip("/"))
        yield fa


class FakeRoom(rtc.EventEmitter[str]):
    """Enough of rtc.Room for AvatarSession.start(), disconnected so nothing talks
    to a server."""

    name = "dev-room-42"
    local_participant = SimpleNamespace(identity="my-agent")

    def isconnected(self) -> bool:
        return False


class FakeOutput:
    """An agent session's output with no wrappers: replacing the tail replaces it all."""

    def __init__(self, audio: Any = None) -> None:
        self.audio = audio
        self.audio_tails: list[Any] = []
        self.audio_enabled = True

    def set_audio_enabled(self, enabled: bool) -> None:
        self.audio_enabled = enabled

    def replace_audio_tail(self, sink: Any) -> None:
        self.audio_tails.append(sink)
        self.audio = sink


class FakeAgentSession(rtc.EventEmitter[str]):
    def __init__(self, output: Any = None) -> None:
        super().__init__()
        self.output = output if output is not None else FakeOutput()
        self.audio_tails: list[Any] = getattr(self.output, "audio_tails", [])


class Sink(AudioOutput):
    """A sink that plays nothing and reports nothing, like the room's own audio."""

    def __init__(self, label: str = "room", next_in_chain: AudioOutput | None = None) -> None:
        super().__init__(
            label=label,
            capabilities=AudioOutputCapabilities(pause=True),
            next_in_chain=next_in_chain,
        )

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)

    def flush(self) -> None:
        super().flush()

    def clear_buffer(self) -> None:
        pass


def _frame(rate: int = 16000, seconds: float = 0.1) -> rtc.AudioFrame:
    samples = int(rate * seconds)
    return rtc.AudioFrame(bytes(2 * samples), rate, 1, samples)


def _frames_go_nowhere(monkeypatch: pytest.MonkeyPatch) -> None:
    """Avatar outputs send no frames: the base only counts them."""

    async def capture(self: Any, frame: rtc.AudioFrame) -> None:
        await AudioOutput.capture_frame(self, frame)
        self._pushed_duration += frame.duration

    monkeypatch.setattr(DataStreamAudioOutput, "capture_frame", capture)


def _output(monkeypatch: pytest.MonkeyPatch) -> _AvatarAudioOutput:
    _frames_go_nowhere(monkeypatch)
    return _AvatarAudioOutput(
        room=FakeRoom(),  # type: ignore[arg-type]
        destination_identity="atmee-avatar-agent",
        sample_rate=16000,
        wait_playback_start=True,
    )


def _receipt(**event: Any) -> SimpleNamespace:
    return SimpleNamespace(caller_identity="atmee-avatar-agent", payload=json.dumps(event))


def _avatar(**kwargs: Any) -> atmee.AvatarSession:
    kwargs.setdefault("conn_options", FAST)
    return atmee.AvatarSession(avatar_id=AVATAR_ID, **kwargs)


async def _start(api: AtmeeAPI, **kwargs: Any) -> atmee.AvatarSessionInfo:
    return await api.create_avatar_session(
        AVATAR_ID, livekit_url="wss://x", livekit_token="t", **kwargs
    )


def test_plugin_registered() -> None:
    assert "livekit.plugins.atmee" in [p.title for p in Plugin.registered_plugins]


# --- AtmeeAPI -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "code", "error_type"),
    [
        (503, "no_capacity", AtmeeNoCapacityError),
        (503, "avatar_version_unavailable", AtmeeStatusError),
        (502, "avatar_start_failed", AtmeeStatusError),
        (504, "avatar_join_timeout", AtmeeStatusError),
        (409, "avatar_not_renderable", AtmeeAvatarNotReadyError),
        (409, "avatar_busy", AtmeeAvatarBusyError),
        (400, "missing_publish_on_behalf", AtmeeStatusError),
    ],
)
async def test_start_failures_are_typed_and_never_retried(
    fake: FakeAtmee, status: int, code: str, error_type: type[AtmeeException]
) -> None:
    # The POST bills a session once the server accepts it; a retry after a
    # timeout or 5xx could open a second render, so it is final either way.
    error = {"error": code, "message": "why"}
    fake.script("POST", START, status, error, headers={"Retry-After": "5"}, times=2)
    with pytest.raises(error_type) as exc:
        await _start(AtmeeAPI(session=fake.session, conn_options=FAST))
    assert type(exc.value) is error_type and (exc.value.status_code, exc.value.code) == (
        status,
        code,
    )
    assert "why" in str(exc.value) and len(fake.calls("POST", START)) == 1
    assert getattr(exc.value, "retry_after", 5.0) == 5.0
    # what other LiveKit plugins raise, retryable only where waiting can help
    assert isinstance(exc.value, APIStatusError) and exc.value.body == error
    assert exc.value.retryable == (code == "no_capacity")


async def test_a_busy_avatar_names_its_live_session(fake: FakeAtmee) -> None:
    busy = {"error": "avatar_busy", "message": "in use", "liveSessionId": SESSION_ID}
    fake.script("POST", START, 409, busy)
    with pytest.raises(AtmeeAvatarBusyError) as exc:
        await _start(AtmeeAPI(session=fake.session, conn_options=FAST))
    assert exc.value.live_session_id == SESSION_ID and not exc.value.retryable


async def test_a_final_5xx_is_not_retried(fake: FakeAtmee) -> None:
    fake.script("POST", END, 503, {"error": "embed_disabled"}, times=2)
    with pytest.raises(AtmeeStatusError) as exc:
        await AtmeeAPI(session=fake.session, conn_options=FAST).end_avatar_session(SESSION_ID)
    assert exc.value.code == "embed_disabled" and len(fake.calls("POST", END)) == 1


async def test_the_avatars_engine_is_read_once(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake.script("GET", f"/v1/avatars/{AVATAR_ID}", 200, {"id": AVATAR_ID, "engine": "v2"})
    fake.script("POST", START, 202, STARTED, times=2)
    api = AtmeeAPI(session=fake.session, conn_options=FAST)
    await _start(api)
    await _start(api)
    assert len(fake.calls("GET", f"/v1/avatars/{AVATAR_ID}")) == 1
    assert len(fake.calls("POST", START)) == 2

    # an engine that could not be read is not remembered, and entries expire
    monkeypatch.setattr(atmee_api, "_ENGINE_CACHE_TTL", 0.0)
    fake.script("POST", START, 202, STARTED)
    await _start(api)
    assert len(fake.calls("GET", f"/v1/avatars/{AVATAR_ID}")) == 2


async def test_a_warming_avatar_is_asked_again_within_the_start_budget(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A v2 avatar after a quiet period: nothing is reserved until it starts.
    monkeypatch.setattr(atmee_api, "_WARMING_RETRY_BOUNDS", (0.01, 0.01))
    for code in ("avatar_warming", "avatar_start_interrupted"):
        fake.script("POST", START, 503, {"error": code}, headers={"Retry-After": "9"})
    fake.script("POST", START, 202, STARTED)
    api = AtmeeAPI(session=fake.session, conn_options=FAST)
    assert (await _start(api)).session_id == SESSION_ID and len(fake.calls("POST", START)) == 3

    # once the next ask would land past the budget, the warming error is raised
    monkeypatch.setattr(atmee_api, "_WARMING_RETRY_BOUNDS", (1.0, 30.0))
    monkeypatch.setattr(
        atmee_api, "_START_TOTAL_TIMEOUT", {g: {"initializing": 0.05} for g in ("v1", "v2")}
    )
    fake.script("POST", START, 503, {"error": "avatar_warming"}, headers={"Retry-After": "9"})
    with pytest.raises(AtmeeAvatarWarmingError) as exc:
        await _start(api)
    assert (exc.value.code, exc.value.retry_after) == ("avatar_warming", 9.0)
    assert len(fake.calls("POST", START)) == 4


async def test_avatar_joined_is_waited_for_by_reading_the_session(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Holding the start open until the avatar joins outlasts the proxies in
    # front of the API (they cut a response off at 120 s), so the start is
    # acknowledged at once and the session is read until its avatar is in.
    monkeypatch.setattr(atmee_api, "_JOIN_POLL_INTERVAL", 0.01)
    fake.script("POST", START, 202, STARTED)
    fake.script("GET", SESSION, 200, {"sessionId": SESSION_ID, "status": "pending"}, times=2)
    joined = {"sessionId": SESSION_ID, "status": "active", "avatarJoinedAt": "2026-11-19T10:00Z"}
    fake.script("GET", SESSION, 200, joined)
    info = await _start(AtmeeAPI(session=fake.session, conn_options=FAST), wait_for="avatar_joined")
    assert info.status == "avatar_joined" and fake.calls("POST", START)[0].query == {}
    assert len(fake.calls("GET", SESSION)) == 3 and fake.calls("POST", END) == []


@pytest.mark.parametrize(
    ("reads", "code"),
    [
        ([{"status": "failed", "failureCode": "avatar_did_not_join"}], "avatar_did_not_join"),
        ([{"status": "completed", "endReason": "agent_left"}], "agent_left"),
        ([{"status": "pending"}] * 50, "avatar_join_timeout"),
    ],
)
async def test_an_avatar_that_never_joins_ends_its_session(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch, reads: list[dict[str, Any]], code: str
) -> None:
    # the session is open once the start is acknowledged: a wait that ends
    # without the avatar ends it, so nothing is left billing
    monkeypatch.setattr(atmee_api, "_JOIN_POLL_INTERVAL", 0.01)
    budgets = {g: {"initializing": 5.0, "avatar_joined": 0.1} for g in ("v1", "v2")}
    monkeypatch.setattr(atmee_api, "_START_TOTAL_TIMEOUT", budgets)
    fake.script("POST", START, 202, STARTED)
    for read in reads:
        fake.script("GET", SESSION, 200, {"sessionId": SESSION_ID, **read})
    fake.script("POST", END, 200, {"status": "completed"})
    with pytest.raises(AtmeeException) as exc:
        await _start(AtmeeAPI(session=fake.session, conn_options=FAST), wait_for="avatar_joined")
    assert exc.value.code == code and len(fake.calls("POST", END)) == 1


async def test_a_stop_while_waiting_for_the_join_ends_the_session(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(atmee_api, "_JOIN_POLL_INTERVAL", 0.05)
    fake.script("POST", START, 202, STARTED)
    fake.script("GET", SESSION, 200, {"sessionId": SESSION_ID, "status": "pending"}, times=50)
    fake.script("POST", END, 200, {"status": "completed"})
    stop = asyncio.Event()
    api = AtmeeAPI(session=fake.session, conn_options=FAST)
    task = asyncio.create_task(_start(api, wait_for="avatar_joined", stop=stop))
    await _until(lambda: fake.calls("GET", SESSION))
    stop.set()
    with pytest.raises(AtmeeException) as exc:
        await task
    assert exc.value.code == "closed" and len(fake.calls("POST", END)) == 1


@pytest.mark.parametrize(
    ("avatar", "asks"),
    [
        ((200, {"avatarId": AVATAR_ID, "status": "ready", "engine": "v1"}), 1),
        ((200, {"avatarId": AVATAR_ID, "status": "ready", "engine": "v2hd"}), 3),
        ((403, {"error": "forbidden"}), 3),  # unreadable: allow for a v2 start
    ],
)
async def test_the_start_budget_follows_the_avatars_engine(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch, avatar: tuple[int, Any], asks: int
) -> None:
    # A v1 start that is not answered in time gives up after the v1 budget,
    # not the minutes a v2 avatar's first start may need.
    monkeypatch.setattr(atmee_api, "_WARMING_RETRY_BOUNDS", (0.05, 0.05))
    budgets = {"v1": {"initializing": 0.01}, "v2": {"initializing": 5.0}}
    monkeypatch.setattr(atmee_api, "_START_TOTAL_TIMEOUT", budgets)
    fake.script("GET", f"/v1/avatars/{AVATAR_ID}", *avatar)
    fake.script("POST", START, 503, {"error": "avatar_warming"}, times=2)
    fake.script("POST", START, 202, STARTED)
    api = AtmeeAPI(session=fake.session, conn_options=FAST)
    if asks == 1:
        with pytest.raises(AtmeeAvatarWarmingError):
            await _start(api)
    else:
        assert (await _start(api)).session_id == SESSION_ID
    assert len(fake.calls("POST", START)) == asks


@pytest.mark.parametrize(
    ("answers", "error"),
    [
        ([(502, "bad gateway")], None),  # retried, then the 200
        ([(503, "Service Unavailable")], None),  # a plain 503, e.g. from a proxy
        ([(500, "down")] * 2, 500),  # max_retry=1: two attempts, then the 5xx
        ([(200, "<html>not json</html>")], "invalid_response"),  # a 2xx is never retried
    ],
)
async def test_idempotent_calls_retry_5xx(
    fake: FakeAtmee, answers: list[tuple[int, str]], error: int | str | None
) -> None:
    for status, text in answers:
        fake.script("GET", SESSION, status, body=text)
    fake.script("GET", SESSION, 200, {"status": "active"})
    api = AtmeeAPI(session=fake.session, conn_options=FAST)
    if error is None:
        assert (await api.get_avatar_session(SESSION_ID))["status"] == "active"
    else:
        with pytest.raises(AtmeeException) as exc:
            await api.get_avatar_session(SESSION_ID)
        assert error in (exc.value.status_code, exc.value.code)
    assert len(fake.calls("GET", SESSION)) == len(answers) + (error is None)


async def test_idempotent_calls_are_bounded_by_conn_options(fake: FakeAtmee) -> None:
    fake.script("POST", END, 200, {}, delay=1.0)
    api = AtmeeAPI(session=fake.session, conn_options=APIConnectOptions(max_retry=0, timeout=0.1))
    began = asyncio.get_running_loop().time()
    with pytest.raises(AtmeeConnectionError) as exc:
        await api.end_avatar_session(SESSION_ID)
    assert exc.value.status_code == 0 and asyncio.get_running_loop().time() - began < 0.9
    assert isinstance(exc.value, APIConnectionError) and exc.value.retryable


@pytest.mark.parametrize(
    ("reported", "engine", "ready"),
    [
        ({"status": "ready"}, None, True),
        ({"status": "ready", "engine": "v1"}, "v1", True),
        ({"status": "ready", "engine": "v2"}, "v2", False),  # no take served yet
        ({"status": "ready", "engine": "v2", "servingCandidateId": "c1"}, "v2", True),
        ({"status": "ready", "engine": "v2hd", "servingCandidateId": "c1"}, "v2hd", True),
        ({"status": "building", "engine": "v2hd"}, "v2hd", False),
        # a render-only avatar (a portrait alone) is never ready to chat, yet renders
        (
            {"status": "ready", "engine": "v1", "kind": "render_only", "readyToChat": False},
            "v1",
            True,
        ),
        ({"status": "ready", "engine": "v2", "readyToChat": False}, "v2", False),
        ({"status": "building", "engine": "v1", "readyToChat": False}, "v1", False),
    ],
)
def test_avatar_info_reports_the_engine(
    reported: dict[str, Any], engine: str | None, ready: bool
) -> None:
    info = atmee_api._avatar_info({"id": AVATAR_ID, **reported})
    assert (info.avatar_id, info.engine, info.ready) == (AVATAR_ID, engine, ready)


def test_client_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(AtmeeException, match="https"):
        AtmeeAPI(api_url="http://api.example.com")
    AtmeeAPI(api_url="http://127.0.0.1:8080")  # loopback is fine for local development
    assert str(AtmeeException("nope", status_code=402, code="x")) == "nope [x] (HTTP 402)"
    assert str(AtmeeStatusError("nope", status_code=402, code="x")) == "nope [x] (HTTP 402)"
    assert isinstance(AtmeeException("nope"), APIError)
    monkeypatch.delenv("ATMEE_API_KEY")
    with pytest.raises(AtmeeException):
        AtmeeAPI()


# --- AvatarSession --------------------------------------------------------------


async def test_start_mints_token_posts_session_and_routes_audio(fake: FakeAtmee) -> None:
    fake.script("POST", START, 202, STARTED)
    fake.script("POST", END, 200, {"status": "completed"})
    agent_session = FakeAgentSession()
    avatar = _avatar(metadata={"k": "v"})  # outside a job the client owns its HTTP session
    assert (avatar.provider, avatar.avatar_identity) == ("atmee", "atmee-avatar-agent")
    await avatar.start(agent_session, FakeRoom())  # type: ignore[arg-type]

    call = fake.calls("POST", START)[0]
    token = call.json.pop("livekitToken")
    assert call.headers["X-Api-Key"] == "sk_atmee_test" and call.query == {}
    # the request names no avatar generation: the avatar itself decides
    assert call.json == {
        "avatarId": AVATAR_ID,
        "livekitUrl": "wss://dev.livekit.cloud",
        "agentIdentity": "my-agent",
        "maxDurationSeconds": 3600,
        "metadata": {"k": "v"},
    }
    # The token is minted with the developer's own LiveKit credentials, for the
    # avatar participant, granting exactly this room, publishing on behalf of
    # the local agent.
    claims = lk_api.TokenVerifier("APIdevkey", LIVEKIT_SECRET).verify(token)
    assert claims.identity == "atmee-avatar-agent"
    assert claims.attributes == {"lk.publish_on_behalf": "my-agent"}
    assert (
        claims.video is not None and claims.video.room == "dev-room-42" and claims.video.room_join
    )
    # and nothing more: it publishes and sends receipts, and watches no one
    assert claims.video.can_publish and claims.video.can_publish_data
    assert claims.video.can_subscribe is False
    assert jwt.decode(token, options={"verify_signature": False})["kind"] == "agent"

    info = avatar.session_info
    assert info is not None and avatar.session_id == info.session_id == SESSION_ID
    assert info.status == "initializing" and info.max_duration_seconds == 3600
    [tail] = agent_session.audio_tails
    assert isinstance(tail, DataStreamAudioOutput) and tail.sample_rate == 16000
    assert tail._destination_identity == "atmee-avatar-agent"

    await avatar.aclose()
    await avatar.aclose()  # idempotent locally too
    assert len(fake.calls("POST", END)) == 1 and avatar._api._session is None


async def test_bad_arguments_are_refused_before_anything_happens(fake: FakeAtmee) -> None:
    with pytest.raises(ValueError, match="wait_for"):
        _avatar(wait_for="joined")
    with pytest.raises(ValueError, match="wait_for"):
        await _start(AtmeeAPI(session=fake.session), wait_for="joined")
    with pytest.raises(AtmeeException):
        atmee.AvatarSession(avatar_id="")
    for ceiling in (0, -60):
        with pytest.raises(ValueError, match="max_duration_seconds"):
            _avatar(max_duration_seconds=ceiling)
    closed = _avatar(http_session=fake.session)
    await closed.aclose()  # closed before it started: no billed render is opened
    with pytest.raises(AtmeeException, match="closed"):
        await closed.start(FakeAgentSession(), FakeRoom())  # type: ignore[arg-type]
    assert fake.requests == []


async def test_avatar_version_is_accepted_but_ignored(
    fake: FakeAtmee, caplog: pytest.LogCaptureFixture
) -> None:
    # code written for releases that took avatar_version keeps working
    fake.script("POST", START, 202, STARTED, times=2)
    avatar = _avatar(http_session=fake.session, avatar_version="v2")
    await avatar.start(FakeAgentSession(), FakeRoom())  # type: ignore[arg-type]
    api = AtmeeAPI(session=fake.session, conn_options=FAST)
    await _start(api, avatar_version="v1")
    await avatar.aclose()
    assert [r.message for r in caplog.records].count(
        "avatar_version is deprecated and ignored, the avatar's own engine decides how it renders"
    ) == 2
    assert all("avatarVersion" not in (c.json or {}) for c in fake.requests)
    assert atmee.SUPPORTED_AVATAR_VERSIONS == {"v1", "v2"} and atmee.AvatarVersion


@pytest.mark.parametrize("image", ["https://cdn.example/v.jpg", b"jpeg"])
async def test_create_a_v1_avatar_from_a_portrait(fake: FakeAtmee, image: str | bytes) -> None:
    fake.script("POST", "/v1/avatars", 201, {"avatarId": AVATAR_ID, "status": "ready"})
    api = AtmeeAPI(session=fake.session, conn_options=FAST)
    assert await api.create_avatar("Val", image) == AVATAR_ID
    call = fake.calls("POST", "/v1/avatars")[0]
    if isinstance(image, str):
        assert call.json == {"schemaVersion": 1, "name": "Val", "assets": {"image": {"url": image}}}
    else:
        assert call.form == {"name": "Val", "file": b"jpeg"}


async def test_create_a_v2_avatar_from_urls(fake: FakeAtmee) -> None:
    fake.script("POST", "/v1/avatars", 202, {"avatarId": AVATAR_ID, "status": "building"})
    api = AtmeeAPI(session=fake.session, conn_options=FAST)
    image, voice = "https://cdn.example/val.png", "https://cdn.example/val.mp3"
    assert await api.create_avatar("Val", image, voice=voice, engine="v2") == AVATAR_ID
    assert fake.calls("POST", "/v1/avatars")[0].json == {
        "schemaVersion": 1,
        "name": "Val",
        "engine": "v2",
        "assets": {"image": {"url": image}, "voice": {"url": voice}},
    }


async def test_create_a_v2_avatar_from_files(fake: FakeAtmee, tmp_path: Any) -> None:
    # local files, and a URL among them, go as one bundle
    (tmp_path / "val.png").write_bytes(b"png")
    fake.script("GET", "/files/sample", 200, body="mp3", headers={"Content-Type": "audio/mpeg"})
    fake.script("POST", "/v1/avatars", 202, {"avatarId": AVATAR_ID, "status": "building"})
    api = AtmeeAPI(session=fake.session, conn_options=FAST)
    voice = f"{api._api_url}/files/sample"
    created = await api.create_avatar(
        "Val", tmp_path / "val.png", voice=voice, engine="v2hd", description="d"
    )
    assert created == AVATAR_ID
    assert "X-Api-Key" not in fake.calls("GET", "/files/sample")[0].headers  # not leaked
    bundle = zipfile.ZipFile(io.BytesIO(fake.calls("POST", "/v1/avatars")[0].form["file"]))
    assert sorted(bundle.namelist()) == ["avatar.json", "image/val.png", "voice/sample.mp3"]
    assert json.loads(bundle.read("avatar.json")) == {
        "schemaVersion": 1,
        "name": "Val",
        "description": "d",
        "engine": "v2hd",
    }
    assert bundle.read("voice/sample.mp3") == b"mp3"


async def test_a_downloaded_asset_is_read_whole(fake: FakeAtmee) -> None:
    # a download arrives in parts; the bundle holds all of them, not the first
    parts = [bytes([i]) * 50_000 for i in range(6)]
    fake.script("GET", "/files/sample", 200, chunks=parts, headers={"Content-Type": "audio/mpeg"})
    fake.script("POST", "/v1/avatars", 202, {"avatarId": AVATAR_ID, "status": "building"})
    api = AtmeeAPI(session=fake.session, conn_options=FAST)
    voice = f"{api._api_url}/files/sample"
    await api.create_avatar("Val", b"jpeg", voice=voice, engine="v2")
    bundle = zipfile.ZipFile(io.BytesIO(fake.calls("POST", "/v1/avatars")[0].form["file"]))
    assert bundle.read("voice/sample.mp3") == b"".join(parts)

    # and one larger than allowed is refused, not cut short
    big = [b"x" * (1024 * 1024)] * 13
    fake.script("GET", "/files/sample", 200, chunks=big, headers={"Content-Type": "audio/mpeg"})
    with pytest.raises(ValueError, match="larger than 12 MB"):
        await api.create_avatar("Val", b"jpeg", voice=voice, engine="v2")


async def test_a_created_avatar_without_an_id_is_refused(fake: FakeAtmee) -> None:
    fake.script("POST", "/v1/avatars", 201, {"status": "ready"})
    with pytest.raises(AtmeeException) as exc:
        await AtmeeAPI(session=fake.session, conn_options=FAST).create_avatar("Val", b"jpeg")
    assert exc.value.code == "invalid_response"


async def test_create_avatar_refuses_what_cannot_build(fake: FakeAtmee) -> None:
    api = AtmeeAPI(session=fake.session, conn_options=FAST)
    with pytest.raises(ValueError, match="voice"):
        await api.create_avatar("Val", b"jpeg", engine="v2")
    with pytest.raises(ValueError, match="engine"):
        await api.create_avatar("Val", b"jpeg", engine="v3")  # type: ignore[arg-type]
    assert fake.requests == []


async def test_create_avatar_ignores_avatar_version_as_it_always_did(
    fake: FakeAtmee, caplog: pytest.LogCaptureFixture
) -> None:
    # 1.8.13 took avatar_version and ignored it: the same call still makes a
    # v1 avatar, rather than now asking for a v2 one and its voice sample
    fake.script("POST", "/v1/avatars", 201, {"avatarId": AVATAR_ID, "status": "ready"})
    api = AtmeeAPI(session=fake.session, conn_options=FAST)
    assert await api.create_avatar("Val", b"jpeg", avatar_version="v2") == AVATAR_ID
    assert fake.calls("POST", "/v1/avatars")[0].form == {"name": "Val", "file": b"jpeg"}
    assert "avatar_version is deprecated" in caplog.text


async def test_wait_until_ready(fake: FakeAtmee) -> None:
    path = f"/v1/avatars/{AVATAR_ID}"
    fake.script("GET", path, 200, {"id": AVATAR_ID, "status": "building", "engine": "v2"})
    fake.script("GET", path, 200, {"id": AVATAR_ID, "status": "ready", "readyToChat": True})
    api = AtmeeAPI(session=fake.session, conn_options=FAST)
    assert (await api.wait_until_ready(AVATAR_ID, poll_interval=0.01)).ready

    fake.script("GET", path, 200, {"id": AVATAR_ID, "status": "awaiting_selection"})
    with pytest.raises(AtmeeAvatarNotReadyError) as exc:
        await api.wait_until_ready(AVATAR_ID, poll_interval=0.01)
    assert exc.value.code == "awaiting_selection"

    fake.script("GET", path, 200, {"id": AVATAR_ID, "status": "building"}, times=3)
    with pytest.raises(AtmeeConnectionError, match="still building"):
        await api.wait_until_ready(AVATAR_ID, timeout=0.02, poll_interval=0.01)


async def test_a_reply_in_progress_reaches_the_avatar_at_16k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # the avatar took over mid-reply: the agent still sends the TTS's own rate
    rates: list[int] = []

    async def capture(self: Any, frame: rtc.AudioFrame) -> None:
        rates.append(frame.sample_rate)

    monkeypatch.setattr(DataStreamAudioOutput, "capture_frame", capture)
    out = _AvatarAudioOutput(room=FakeRoom(), destination_identity="a", sample_rate=16000)  # type: ignore[arg-type]
    for rate in (24000, 24000, 24000, 16000):
        await out.capture_frame(rtc.AudioFrame(bytes(rate // 5), rate, 1, rate // 10))
    assert rates and set(rates) == {16000}


@pytest.mark.parametrize("trigger", ["avatar_left", "agent_session_closed"])
async def test_the_render_ends_once(fake: FakeAtmee, trigger: str) -> None:
    fake.script("POST", START, 202, STARTED)
    fake.script("POST", END, 200, {"status": "completed"})
    room, agent_session, avatar = FakeRoom(), FakeAgentSession(), _avatar()
    left: list[str] = []
    avatar.on("avatar_disconnected", lambda p: left.append(p.identity))
    await avatar.start(agent_session, room)  # type: ignore[arg-type]
    if trigger == "avatar_left":
        for identity in ("someone-else", "atmee-avatar-agent"):
            room.emit("participant_disconnected", SimpleNamespace(identity=identity))
        assert left == ["atmee-avatar-agent"]
    else:
        agent_session.emit("close", None)  # AgentSession.aclose() without a job shutdown
    await avatar.aclose()  # overlaps the end (or close) that was just triggered
    for _ in range(10):
        await asyncio.sleep(0)
    assert len(fake.calls("POST", END)) == 1 and avatar._ended and avatar._api._session is None
    # our listeners are gone (the agent's audio output keeps its own)
    assert not room._events["participant_disconnected"] and not agent_session._events["close"]


@pytest.mark.parametrize(("failure", "ends"), [("5xx", 3), ("4xx", 1)])
async def test_a_failed_end_never_breaks_close(fake: FakeAtmee, failure: str, ends: int) -> None:
    fake.script("POST", START, 202, STARTED)
    if failure == "5xx":
        fake.script("POST", END, 500, body="down", times=2)  # max_retry=1: two attempts
    else:
        fake.script("POST", END, 404, {"error": "not_found"})
    fake.script("POST", END, 200, {})
    avatar = _avatar(http_session=fake.session)
    await avatar.start(FakeAgentSession(), FakeRoom())  # type: ignore[arg-type]
    for _ in range(3):
        await avatar.aclose()  # never raises
    # the next aclose() tries a failed end again; a 4xx means nothing is left to end
    assert len(fake.calls("POST", END)) == ends


async def test_close_removes_the_avatar_without_waiting_for_the_end(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake.script("POST", START, 202, STARTED)
    fake.script("POST", END, 200, {}, delay=0.5)  # a slow end call
    avatar = _avatar(http_session=fake.session)
    await avatar.start(FakeAgentSession(), FakeRoom())  # type: ignore[arg-type]
    removed, base_aclose = asyncio.Event(), BaseAvatarSession.aclose

    async def removing_aclose(self: Any) -> None:  # the base aclose() removes the participant
        removed.set()
        await base_aclose(self)

    monkeypatch.setattr(BaseAvatarSession, "aclose", removing_aclose)
    closing = asyncio.create_task(avatar.aclose())
    await asyncio.wait_for(removed.wait(), timeout=0.3)
    assert not closing.done()  # removed while the end is still in flight
    await closing
    assert avatar._ended


@pytest.mark.virtual_time
@pytest.mark.parametrize("trigger", ["aclose", "agent_session_closed", "start_cancelled"])
async def test_close_during_a_pending_start_ends_the_late_render(
    fake: FakeAtmee, trigger: str
) -> None:
    # The start is still waiting (a v2 avatar's slow first start) when the job
    # shuts down, the agent session closes, or the caller gives up on start().
    # The request is never cut off: the render it opens could not be ended.
    fake.script("POST", START, 202, STARTED, delay=0.3)
    fake.script("POST", END, 200, {})
    room, agent_session = FakeRoom(), FakeAgentSession()
    avatar = _avatar()  # owns its HTTP session: closing it early would abort the request
    starting = asyncio.create_task(avatar.start(agent_session, room))  # type: ignore[arg-type]
    while not fake.calls("POST", START):
        await asyncio.sleep(0.01)
    if trigger == "start_cancelled":
        starting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await starting
        await asyncio.wait_for(asyncio.gather(*avatar._settle_tasks), timeout=1)
    else:
        if trigger == "aclose":
            await asyncio.wait_for(avatar.aclose(), timeout=0.2)  # never waits for the start
        else:
            agent_session.emit("close", None)
        with pytest.raises(AtmeeException) as exc:
            await starting
        assert exc.value.code == "closed"
    assert len(fake.calls("POST", END)) == 1  # the late render ended
    assert agent_session.audio_tails == [] and avatar._api._session is None  # nothing wired up
    assert not any(agent_session._events.values()) and not any(room._events.values())


async def test_close_stops_asking_a_warming_avatar_again(fake: FakeAtmee) -> None:
    # Nothing is reserved between warming answers: a close ends the wait at once
    # and never sends the request that would open a render.
    fake.script("POST", START, 503, {"error": "avatar_warming"}, headers={"Retry-After": "30"})
    fake.script("POST", START, 202, STARTED)
    avatar = _avatar(http_session=fake.session)
    starting = asyncio.create_task(avatar.start(FakeAgentSession(), FakeRoom()))  # type: ignore[arg-type]
    while not fake.calls("POST", START):
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.05)  # now waiting out the Retry-After
    await asyncio.wait_for(avatar.aclose(), timeout=0.2)
    with pytest.raises(AtmeeException) as exc:
        await asyncio.wait_for(starting, timeout=1)
    assert exc.value.code == "closed"
    assert len(fake.calls("POST", START)) == 1 and fake.calls("POST", END) == []


async def test_start_forwards_its_options_and_is_one_shot(fake: FakeAtmee) -> None:
    fake.script("POST", START, 202, {**STARTED, "status": "avatar_joined"})
    fake.script("POST", START, 202, {"status": "initializing"})
    avatar = _avatar(
        http_session=fake.session,
        wait_for="avatar_joined",
        max_duration_seconds=600,
        avatar_participant_identity="val",
    )
    await avatar.start(FakeAgentSession(), FakeRoom())  # type: ignore[arg-type]
    call = fake.calls("POST", START)[0]
    assert call.query == {} and call.json["maxDurationSeconds"] == 600
    claims = lk_api.TokenVerifier("APIdevkey", LIVEKIT_SECRET).verify(call.json["livekitToken"])
    assert claims.identity == "val" == avatar.avatar_identity
    assert avatar.session_info is not None and avatar.session_info.status == "avatar_joined"
    with pytest.raises(AtmeeException, match="already called"):
        await avatar.start(FakeAgentSession(), FakeRoom())  # type: ignore[arg-type]
    assert len(fake.calls("POST", START)) == 1  # no second billed render
    await avatar.aclose()

    avatar = _avatar(http_session=fake.session)  # a 202 without a session id is refused
    with pytest.raises(AtmeeException) as exc:
        await avatar.start(FakeAgentSession(), FakeRoom())  # type: ignore[arg-type]
    assert exc.value.code == "invalid_response" and avatar.session_id is None


async def test_a_failed_start_cleans_up(fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch) -> None:
    rooms_seen: list[Any] = []  # the room the base aclose() would remove the avatar from
    base_aclose = BaseAvatarSession.aclose

    async def recording_aclose(self: Any) -> None:
        rooms_seen.append(self._room)
        await base_aclose(self)

    monkeypatch.setattr(BaseAvatarSession, "aclose", recording_aclose)

    # 1) fails before Atmee is contacted: no avatar of ours can be in the room
    monkeypatch.delenv("LIVEKIT_API_SECRET")
    room, avatar = FakeRoom(), _avatar(http_session=fake.session)
    with pytest.raises(AtmeeException):
        await avatar.start(FakeAgentSession(), room)  # type: ignore[arg-type]
    assert rooms_seen == [None] and not any(room._events.values()) and fake.requests == []

    # 2) the render request failed: close fully, undo every hook, stay spent
    monkeypatch.setenv("LIVEKIT_API_SECRET", LIVEKIT_SECRET)
    fake.script("POST", START, 503, {"error": "no_capacity"}, times=2)
    room, agent_session, avatar = FakeRoom(), FakeAgentSession(), _avatar(http_session=fake.session)
    with pytest.raises(AtmeeNoCapacityError):
        await avatar.start(agent_session, room)  # type: ignore[arg-type]
    assert rooms_seen[-1] is room and not fake.calls("POST", END)
    assert not any(agent_session._events.values()) and not any(room._events.values())
    with pytest.raises(AtmeeException, match="already called"):
        await avatar.start(agent_session, room)  # type: ignore[arg-type]

    # 3) a teardown error never hides the real start failure
    avatar = _avatar(http_session=fake.session)

    async def broken_close() -> None:
        raise RuntimeError("teardown broke")

    monkeypatch.setattr(avatar._api, "aclose", broken_close)
    with pytest.raises(AtmeeNoCapacityError):
        await avatar.start(FakeAgentSession(), FakeRoom())  # type: ignore[arg-type]


async def test_start_names_the_room_from_the_job_before_it_connects(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    # a v2 avatar's slow start can overlap the agent connecting to its room
    class UnconnectedRoom(FakeRoom):
        name = ""

    fake.script("POST", START, 202, STARTED)
    avatar = _avatar(http_session=fake.session)
    with pytest.raises(AtmeeException, match="no name"):  # outside a job: nothing to go by
        await avatar.start(FakeAgentSession(), UnconnectedRoom())  # type: ignore[arg-type]
    assert fake.requests == []

    job = SimpleNamespace(
        local_participant_identity="my-agent", job=SimpleNamespace(room=SimpleNamespace(name="r9"))
    )
    monkeypatch.setattr(atmee_avatar, "get_job_context", lambda required=False: job)
    avatar = _avatar(http_session=fake.session)
    await avatar.start(FakeAgentSession(), UnconnectedRoom())  # type: ignore[arg-type]
    token = fake.calls("POST", START)[0].json["livekitToken"]
    claims = lk_api.TokenVerifier("APIdevkey", LIVEKIT_SECRET).verify(token)
    assert claims.video is not None and claims.video.room == "r9"
    await avatar.aclose()


async def test_the_resampler_belongs_to_one_segment(monkeypatch: pytest.MonkeyPatch) -> None:
    rates: list[int] = []
    out = _output(monkeypatch)
    sent = DataStreamAudioOutput.capture_frame

    async def capture(self: Any, frame: rtc.AudioFrame) -> None:
        rates.append(frame.sample_rate)
        await sent(self, frame)

    monkeypatch.setattr(DataStreamAudioOutput, "capture_frame", capture)
    await out.capture_frame(_frame(24000))
    out.flush()  # what it still holds is dropped, not carried into the next reply
    assert out._resampler is None
    await out.capture_frame(_frame(48000))
    assert out._resampler is not None and out._resampler_input_rate == 48000
    await out.capture_frame(_frame(24000))  # a new rate mid-segment gets a resampler of its own
    assert out._resampler_input_rate == 24000
    out.clear_buffer()
    assert out._resampler is None and set(rates) == {16000}


async def test_a_lost_avatar_is_never_waited_on(monkeypatch: pytest.MonkeyPatch) -> None:
    out = _output(monkeypatch)
    finished: list[Any] = []
    out.on("playback_finished", finished.append)
    # a reply the avatar started playing, flushed, its receipt still to come
    await out.capture_frame(_frame(seconds=2.0))
    out._handle_playback_started(_receipt())
    out.flush()
    # and the next, still being captured
    await out.capture_frame(_frame())
    out.avatar_lost()
    # the flushed reply ends at once, interrupted where the avatar must have
    # been: it only just started, far short of the 2 s it was given
    [first] = finished
    assert first.interrupted and 0.0 <= first.playback_position < 1.0

    await out.capture_frame(_frame())
    out.flush()  # the reply it was cut off in ends as interrupted
    second = await asyncio.wait_for(out.wait_for_playout(), 0.1)
    assert second.interrupted and second.playback_position == 0.0

    # later replies play nowhere: they count as played, a clear as an interruption
    started: list[float] = []
    out.on("playback_started", lambda ev: started.append(ev.created_at))
    await out.capture_frame(_frame(seconds=0.5))
    out.flush()
    third = await asyncio.wait_for(out.wait_for_playout(), 0.1)
    assert not third.interrupted and third.playback_position == pytest.approx(0.5)
    await out.capture_frame(_frame())
    out.clear_buffer()
    out.flush()
    assert (await asyncio.wait_for(out.wait_for_playout(), 0.1)).interrupted
    assert len(started) == 2 and len(finished) == 4

    # a late receipt from the avatar that left changes nothing
    assert out._handle_playback_finished(_receipt(playback_position=9.0, interrupted=False)) == "ok"
    assert out._pending_playback_count == 0 and len(finished) == 4


async def test_a_reply_ends_with_what_the_resampler_still_holds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = _output(monkeypatch)
    written: list[int] = []
    closed: list[int] = []

    class Writer:
        async def write(self, data: bytes) -> None:
            written.append(len(data))

        async def aclose(self) -> None:
            closed.append(len(written))

    await out.capture_frame(_frame(24000))  # resampled to 16 kHz, a few ms held back
    out._stream_writer = Writer()  # type: ignore[assignment]
    out.flush()
    await _until(lambda: closed)
    # they end the reply, written before its stream closes
    assert closed == [1] and written[0] > 0 and out._resampler is None


async def test_a_clear_the_renderer_does_not_answer_ends_where_it_must_have_been(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = _output(monkeypatch)

    async def perform_rpc(**_: Any) -> str:
        return "ok"  # taken, never answered with a receipt

    out._room = SimpleNamespace(local_participant=SimpleNamespace(perform_rpc=perform_rpc))  # type: ignore[assignment]
    out._started = True
    out._clear_buffer_timeout = 0.02
    finished: list[Any] = []
    out.on("playback_finished", finished.append)
    await out.capture_frame(_frame(seconds=2.0))
    out._handle_playback_started(_receipt())
    out.flush()
    out.clear_buffer()
    await _until(lambda: finished)
    # just started: far short of the 2 s it was sent, which runs ahead of playback
    assert finished[0].interrupted and finished[0].playback_position < 1.0

    # the renderer's late start+finish are the cleared reply's, not the next one's
    await out.capture_frame(_frame())
    out.flush()
    assert out._stale_receipts == 1 and out._pending_playback_count == 1
    assert out._handle_playback_started(_receipt()) == "ok"  # late start keeps the guard
    assert out._stale_receipts == 1 and out._segment_started_at is None
    assert out._handle_playback_finished(_receipt(playback_position=0.5, interrupted=True)) == "ok"
    assert len(finished) == 1 and out._pending_playback_count == 1
    out._handle_playback_started(_receipt())
    out._handle_playback_finished(_receipt(playback_position=0.1, interrupted=False))
    assert len(finished) == 2 and not finished[1].interrupted


async def test_a_clear_while_the_next_segment_is_capturing_keeps_the_playing_estimate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = _output(monkeypatch)

    async def perform_rpc(**_: Any) -> str:
        return "ok"

    out._room = SimpleNamespace(local_participant=SimpleNamespace(perform_rpc=perform_rpc))  # type: ignore[assignment]
    out._started = True
    out._clear_buffer_timeout = 0.02
    finished: list[Any] = []
    out.on("playback_finished", finished.append)
    await out.capture_frame(_frame(seconds=2.0))
    out._handle_playback_started(_receipt())
    out.flush()
    # the next sentence has begun capturing; its stream reset must not wipe the
    # playing segment's estimate to 0
    await out.capture_frame(_frame(seconds=0.5))
    out.clear_buffer()
    await _until(lambda: finished)
    assert all(ev.interrupted for ev in finished)
    assert finished[0].playback_position > 0.0
    assert finished[0].playback_position < 1.0


@pytest.fixture
def no_replacement(monkeypatch: pytest.MonkeyPatch) -> None:
    """A lost renderer gets no replacement: as when its replacements ran out."""
    monkeypatch.setattr(atmee_avatar, "_MAX_REPLACEMENTS", 0)


async def _lose_the_avatar(fake: FakeAtmee, agent_session: FakeAgentSession) -> Any:
    fake.script("POST", START, 202, STARTED)
    fake.script("POST", END, 200, {})
    room, avatar = FakeRoom(), _avatar(http_session=fake.session)
    await avatar.start(agent_session, room)  # type: ignore[arg-type]
    output = avatar._audio_output
    assert isinstance(output, _AvatarAudioOutput)
    room.emit("participant_disconnected", SimpleNamespace(identity="atmee-avatar-agent"))
    await avatar.aclose()
    return output


@pytest.mark.usefixtures("no_replacement")
async def test_the_agent_gets_its_voice_back_when_the_avatar_is_lost(fake: FakeAtmee) -> None:
    # The avatar took over a running agent's voice, under the agent session's
    # wrappers: the room's sink is back under them.
    room_sink = Sink()
    output = AgentOutput(lambda: None, lambda: None, lambda: None)
    output.audio = Sink("wrapper", next_in_chain=room_sink)
    wrapper = output.audio
    lost = await _lose_the_avatar(fake, FakeAgentSession(output))
    assert lost._lost and output.audio is wrapper
    assert atmee_avatar._last_sink(output.audio) is room_sink

    # no wrappers: the avatar replaced the whole output, which comes back whole
    before = Sink()
    agent_session = FakeAgentSession(FakeOutput(before))
    await _lose_the_avatar(fake, agent_session)
    assert agent_session.output.audio is before


@pytest.mark.usefixtures("no_replacement")
async def test_an_avatar_started_first_leaves_the_agent_without_audio(fake: FakeAtmee) -> None:
    agent_session = FakeAgentSession()
    lost = await _lose_the_avatar(fake, agent_session)
    assert lost._lost and agent_session.output.audio is lost  # nothing to give back


async def test_close_stops_the_agent_waiting_on_the_avatar(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake.script("POST", START, 202, STARTED)
    fake.script("POST", END, 200, {})
    avatar = _avatar(http_session=fake.session)
    await avatar.start(FakeAgentSession(), FakeRoom())  # type: ignore[arg-type]
    output = avatar._audio_output
    assert output is not None
    _frames_go_nowhere(monkeypatch)
    await output.capture_frame(_frame())
    output.flush()
    await avatar.aclose()
    assert (await asyncio.wait_for(output.wait_for_playout(), 0.1)).interrupted


# --- replacing a lost renderer -----------------------------------------------------

END2 = f"/v1/avatar_sessions/{SESSION_ID2}/end"
STARTED2 = {**STARTED, "sessionId": SESSION_ID2, "status": "avatar_joined"}


def _renderer(sid: str) -> SimpleNamespace:
    return SimpleNamespace(identity="atmee-avatar-agent", sid=sid)


def _status(event: str, sid: str = "PA_1") -> SimpleNamespace:
    data = json.dumps({"event": event}).encode()
    return SimpleNamespace(topic="atmanity-avatar_status", participant=_renderer(sid), data=data)


async def _started_avatar(
    fake: FakeAtmee,
) -> tuple[atmee.AvatarSession, FakeRoom, FakeAgentSession, dict[str, list[Any]]]:
    fake.script("POST", START, 202, STARTED)
    room, agent_session = FakeRoom(), FakeAgentSession()
    avatar = _avatar(http_session=fake.session)
    events: dict[str, list[Any]] = defaultdict(list)
    for name in ("avatar_disconnected", "avatar_replaced", "avatar_lost"):
        avatar.on(name, lambda ev, name=name: events[name].append(ev))
    await avatar.start(agent_session, room)  # type: ignore[arg-type]
    room.emit("participant_connected", _renderer("PA_1"))
    return avatar, room, agent_session, events


async def _until(condition: Any) -> None:
    for _ in range(200):
        if condition():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("condition never became true")


def _paths(fake: FakeAtmee) -> list[tuple[str, str]]:
    return [(r.method, r.path) for r in fake.requests if r.method == "POST"]


async def test_a_renderer_that_left_is_replaced(fake: FakeAtmee) -> None:
    avatar, room, agent_session, events = await _started_avatar(fake)
    first = avatar._audio_output
    fake.script("POST", END, 200, {})
    fake.script("POST", START, 202, STARTED2)
    room.emit("participant_disconnected", _renderer("PA_1"))
    await _until(lambda: events["avatar_replaced"])

    # the dead render is ended first, then a new one is asked for, in the room
    # before the agent's voice moves to it, within what is left of the ceiling
    assert _paths(fake) == [("POST", START), ("POST", END), ("POST", START)]
    again = fake.calls("POST", START)[1]
    assert again.query == {}  # the join is waited for by reading the session
    assert 3590 <= again.json["maxDurationSeconds"] <= 3600
    claims = lk_api.TokenVerifier("APIdevkey", LIVEKIT_SECRET).verify(again.json["livekitToken"])
    assert claims.identity == "atmee-avatar-agent" and claims.video.can_subscribe is False
    assert (
        avatar.session_id == SESSION_ID2 and events["avatar_replaced"][0].session_id == SESSION_ID2
    )
    assert (
        first is not None and first._lost and avatar._audio_output is agent_session.audio_tails[-1]
    )
    assert len(events["avatar_disconnected"]) == 1 and not events["avatar_lost"]

    # the replacement joins; its predecessor being reported gone again changes nothing
    room.emit("participant_connected", _renderer("PA_2"))
    room.emit("participant_disconnected", _renderer("PA_1"))
    await asyncio.sleep(0.02)
    assert len(fake.calls("POST", START)) == 2

    fake.script("POST", END2, 200, {})
    await avatar.aclose()
    assert len(fake.calls("POST", END2)) == 1


async def test_a_renderer_whose_heartbeat_stops_is_replaced(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    # hard-killed: it stays in the room, silent, for tens of seconds
    monkeypatch.setattr(atmee_avatar, "_HEARTBEAT_TIMEOUT", 0.05)
    avatar, room, _, events = await _started_avatar(fake)
    fake.script("POST", END, 200, {})
    fake.script("POST", START, 202, STARTED2)
    await asyncio.sleep(0.1)
    assert not events["avatar_replaced"]  # never heard from: never taken for dead
    room.emit("data_received", _status("avatar_worker_heartbeat"))
    await _until(lambda: events["avatar_replaced"])
    assert _paths(fake)[1:] == [("POST", END), ("POST", START)]
    assert not events["avatar_disconnected"]
    fake.script("POST", END2, 200, {})
    await avatar.aclose()


async def test_a_retiring_renderer_plays_on_until_its_replacement_is_in(
    fake: FakeAtmee,
) -> None:
    avatar, room, _, events = await _started_avatar(fake)
    first = avatar._audio_output
    fake.script("POST", START, 202, STARTED2, delay=0.05)
    fake.script("POST", END, 200, {})
    room.emit("data_received", _status("avatar_worker_going_away"))
    await _until(lambda: fake.calls("POST", START)[1:])
    assert first is not None and not first._lost  # still the agent's voice
    await _until(lambda: events["avatar_replaced"])
    # its render ends only once the replacement took over
    assert _paths(fake)[1:] == [("POST", START), ("POST", END)] and first._lost
    # the evicted renderer leaving is not a loss
    room.emit("participant_disconnected", _renderer("PA_1"))
    await asyncio.sleep(0.02)
    assert len(fake.calls("POST", START)) == 2 and not events["avatar_lost"]
    fake.script("POST", END2, 200, {})
    await avatar.aclose()


async def test_without_a_replacement_the_agent_goes_on_without_the_avatar(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the replacement fails
    avatar, room, _, events = await _started_avatar(fake)
    fake.script("POST", END, 200, {})
    fake.script("POST", START, 503, {"error": "no_capacity"})
    room.emit("participant_disconnected", _renderer("PA_1"))
    await _until(lambda: events["avatar_lost"])
    assert isinstance(events["avatar_lost"][0], AtmeeNoCapacityError)
    assert avatar._audio_output is not None and avatar._audio_output._lost
    await avatar.aclose()

    # replacements are capped
    monkeypatch.setattr(atmee_avatar, "_MAX_REPLACEMENTS", 0)
    avatar, room, _, events = await _started_avatar(fake)
    fake.script("POST", END, 200, {})
    room.emit("participant_disconnected", _renderer("PA_1"))
    assert events["avatar_lost"] == [None]
    await avatar.aclose()
    assert len(fake.calls("POST", START)) == 3  # 2 starts and the failed replacement


async def test_close_during_a_replacement_ends_the_late_render(fake: FakeAtmee) -> None:
    avatar, room, _, events = await _started_avatar(fake)
    fake.script("POST", END, 200, {})
    fake.script("POST", START, 202, STARTED2, delay=0.2)
    fake.script("POST", END2, 200, {})
    room.emit("participant_disconnected", _renderer("PA_1"))
    await _until(lambda: fake.calls("POST", START)[1:])
    await asyncio.wait_for(avatar.aclose(), timeout=0.15)  # never waits for the request
    await _until(lambda: fake.calls("POST", END2))  # the render it opened is ended
    await _until(lambda: avatar._api._session is None)
    assert not events["avatar_replaced"]


# --- speech-to-speech (atmee.realtime) ------------------------------------------

SPEECH = "/v1/speech_sessions"


def _reserved(session_id: str, token: str) -> dict[str, Any]:
    import os

    return {
        "sessionId": session_id,
        "url": os.environ["ATMEE_API_URL"].replace("http", "ws", 1) + "/ws",
        "token": token,
        "tokenExpiresAt": "2026-11-19T10:00:00Z",
        "actualDurationSeconds": 600,
        "durationCapped": False,
    }


async def test_create_speech_session(fake: FakeAtmee) -> None:
    fake.script(
        "POST",
        SPEECH,
        201,
        {"sessionId": SESSION_ID, "url": "wss://s/ws", "token": "tk", "actualDurationSeconds": 600},
    )
    api = AtmeeAPI(session=fake.session, conn_options=FAST)
    info = await api.create_speech_session(
        AVATAR_ID, max_duration_seconds=900, language="fr-FR", settings={"welcome": False}
    )
    assert (info.session_id, info.url, info.token, info.duration_seconds) == (
        SESSION_ID,
        "wss://s/ws",
        "tk",
        600,
    )
    assert "token" not in info.raw and "tk" not in repr(info)  # the token is never logged
    assert fake.calls("POST", SPEECH)[0].json == {
        "avatarId": AVATAR_ID,
        "maxDurationSeconds": 900,
        "language": "fr-FR",
        "settings": {"welcome": False},
    }
    # a reservation is never repeated, and one with nothing to connect to is refused
    fake.script("POST", SPEECH, 503, {"error": "speech_unavailable"})
    with pytest.raises(AtmeeStatusError):
        await api.create_speech_session(AVATAR_ID)
    assert len(fake.calls("POST", SPEECH)) == 2
    fake.script("POST", SPEECH, 201, {"sessionId": SESSION_ID})
    with pytest.raises(AtmeeException) as exc:
        await api.create_speech_session(AVATAR_ID)
    assert exc.value.code == "invalid_response"


def test_realtime_model_guards() -> None:
    with pytest.raises(AtmeeException):
        atmee.realtime.RealtimeModel(avatar_id="")
    with pytest.raises(ValueError, match="between 60 and 3600"):
        atmee.realtime.RealtimeModel(avatar_id=AVATAR_ID, max_duration_seconds=30)
    with pytest.raises(ValueError, match="may not pin"):
        atmee.realtime.RealtimeModel(avatar_id=AVATAR_ID, settings={"delegation": {}})
    model = atmee.realtime.RealtimeModel(avatar_id=AVATAR_ID)
    assert (model.provider, model.model, model.avatar_id) == ("atmee", "causeur", AVATAR_ID)


async def test_each_connection_is_a_speech_session_of_its_own(fake: FakeAtmee) -> None:
    # A speech session admits one connection: a reconnect reserves a new one,
    # and ends the one before it; closing ends the last.
    fake.ws_close = 1  # the first connection drops
    fake.script("POST", SPEECH, 201, _reserved(SESSION_ID, "first-token"))
    fake.script("POST", SPEECH, 201, _reserved(SESSION_ID2, "second-token"))
    fake.script("POST", f"{SPEECH}/{SESSION_ID}/end", 200, {})
    fake.script("POST", f"{SPEECH}/{SESSION_ID2}/end", 200, {})
    model = atmee.realtime.RealtimeModel(
        avatar_id=AVATAR_ID,
        http_session=fake.session,
        conn_options=APIConnectOptions(max_retry=1, retry_interval=0.0, timeout=5.0),
    )
    session = model.session()
    await _until(lambda: len(fake.calls("GET", "/ws")) == 2)
    handshakes = fake.calls("GET", "/ws")
    assert [h.headers["Authorization"] for h in handshakes] == [
        "Bearer first-token",
        "Bearer second-token",
    ]
    assert "sk_atmee_test" not in json.dumps([h.headers for h in handshakes])  # never the key
    order = [(r.method, r.path) for r in fake.requests][:4]
    assert order == [
        ("POST", SPEECH),
        ("GET", "/ws"),
        ("POST", f"{SPEECH}/{SESSION_ID}/end"),
        ("POST", SPEECH),
    ]
    await session.aclose()
    await model.aclose()
    assert fake.calls("POST", f"{SPEECH}/{SESSION_ID2}/end")


async def test_the_start_sets_only_what_a_speech_session_takes(fake: FakeAtmee) -> None:
    # The voice is the avatar's and the backend model Atmee's: the start names
    # neither, and the agent's tools ride on the delegation.
    from livekit.agents import function_tool

    @function_tool
    async def get_weather(city: str) -> str:
        """Look up the weather."""
        return "sunny"

    fake.script("POST", SPEECH, 201, _reserved(SESSION_ID, "tk"))
    fake.script("POST", f"{SPEECH}/{SESSION_ID}/end", 200, {})
    model = atmee.realtime.RealtimeModel(
        avatar_id=AVATAR_ID, http_session=fake.session, tool_choice="auto"
    )
    session = model.session()
    await session._update_session(instructions="Be brief.", tools=[get_weather])
    await _until(lambda: fake.ws_received)
    start = fake.ws_received[0]
    assert start["type"] == "session.start"
    config = start["session"]
    assert config["model"] == "causeur" and config["instructions"] == "Be brief."
    assert "output" not in config.get("audio", {})  # no voice: the avatar's is used
    assert config["delegation"]["type"] == "responses"
    responses = config["delegation"]["responses"]
    assert set(responses) <= {"instructions", "tools", "tool_choice"}
    assert [t["name"] for t in responses["tools"]] == ["get_weather"]
    assert "image_input" not in config  # no camera unless asked for
    await session.aclose()
    await model.aclose()


def _camera_frame(width: int = 1280, height: int = 720) -> rtc.VideoFrame:
    return rtc.VideoFrame(width, height, rtc.VideoBufferType.RGBA, bytes(width * height * 4))


@pytest.mark.parametrize("server", ["takes", "refuses", "does_not_echo"])
async def test_the_camera_goes_to_a_speech_session_that_takes_images(
    fake: FakeAtmee, server: str, caplog: pytest.LogCaptureFixture
) -> None:
    # With vision, the start asks for Causeur's image input. A session that
    # echoes it is sent the latest camera frame as a JPEG it takes; a server
    # that refuses the field is started again on the same connection without
    # it (no second billed session), and one that does not echo it gets no
    # frames. Either way the conversation goes on, with a warning.
    from PIL import Image

    async def speech_server(ws: web.WebSocketResponse, event: dict[str, Any]) -> None:
        if event.get("type") == "session.close":
            await ws.send_json({"type": "session.closed", "reason": "ended_by_caller"})
            return
        if event.get("type") != "session.start":
            return
        asked = event["session"].get("image_input")
        if asked and server == "refuses":
            message = "Unsupported session fields: ['image_input']; supported: model, ..."
            await ws.send_json(
                {"type": "error", "error": {"code": "invalid_request", "message": message}}
            )
            return
        echo = {"image_input": asked} if asked and server == "takes" else {}
        await ws.send_json({"type": "session.started", "session": {"id": "live_x", **echo}})

    fake.on_ws = speech_server
    fake.script("POST", SPEECH, 201, _reserved(SESSION_ID, "tk"))
    fake.script("POST", f"{SPEECH}/{SESSION_ID}/end", 200, {})
    model = atmee.realtime.RealtimeModel(
        avatar_id=AVATAR_ID, http_session=fake.session, vision=True
    )
    session = model.session()
    session.push_video(_camera_frame())  # before any speech session: dropped
    await session._update_session(instructions="Be brief.")
    duplex = session._duplex  # type: ignore[attr-defined]
    await _until(lambda: duplex._session_started_fut.done())
    session.push_video(_camera_frame())
    images = lambda: [e for e in fake.ws_received if e["type"] == "session.input_image.append"]  # noqa: E731
    try:
        if server == "takes":
            await _until(images)
            (image,) = images()
            assert image["sequence"] == 1 and image["mime_type"] == "image/jpeg"
            assert image["age_ms"] >= 0
            starts = [e for e in fake.ws_received if e["type"] == "session.start"]
            jpeg = base64.b64decode(image["image"])
            assert len(jpeg) <= 512 * 1024
            assert Image.open(io.BytesIO(jpeg)).size == (768, 432)  # fits 768 by 768
            assert [s["session"]["image_input"] for s in starts] == ["causeur.image.v1"]
        else:
            await asyncio.sleep(0.05)
            assert not images()
            assert "does not take images" in caplog.text
        starts = [e for e in fake.ws_received if e["type"] == "session.start"]
        if server == "refuses":
            # one connection, one speech session: the second start has no camera
            assert ["image_input" in s["session"] for s in starts] == [True, False]
            assert len(fake.calls("POST", SPEECH)) == 1 and len(fake.sockets) == 1
            assert model.duplex_model._vision is False  # never asked for again
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.parametrize(
    ("reasons", "continues"),
    [
        (["expired", "max_duration", "expired"], True),  # ran its length: go on
        (["server_error", "drained", "stt_disconnected"], True),  # a few drops
        (["server_error"] * 4, False),  # but not forever
        (["limit"], False),
        (["balance_exhausted"], False),
        (["ended_by_caller"], False),
        ([None, None, None], True),  # a connection that dropped, a few times
        ([None, "server_error", None, "drained"], False),  # drops count with the server's
        (["a_reason_this_plugin_does_not_know"], False),  # never reserved again blindly
    ],
)
async def test_a_speech_session_goes_on_only_after_an_expected_end(
    fake: FakeAtmee, reasons: list[str | None], continues: bool
) -> None:
    from livekit.plugins.atmee.realtime import RealtimeSession

    model = atmee.realtime.RealtimeModel(avatar_id=AVATAR_ID, http_session=fake.session)
    session = RealtimeSession.__new__(RealtimeSession)  # its checks, without a connection
    session._close_reason, session._transient_closes = None, []
    error: Exception | None = None
    for reason in reasons:
        session._close_reason = reason
        try:
            session._check_continue()
        except APIError as e:
            error = e
            break
    assert (error is None) == continues
    if error is not None:
        assert not error.retryable and (reasons[-1] or "dropped") in str(error)
    await model.aclose()


async def test_a_connection_that_keeps_dropping_stops_reserving_sessions(
    fake: FakeAtmee,
) -> None:
    # Each connection starts, then drops: the engine's retry count starts over
    # with every start, so only the plugin's own cap stops a new billed speech
    # session being reserved forever.
    fake.ws_start_then_close = 10
    for i in range(10):
        fake.script("POST", SPEECH, 201, _reserved(f"spch_{i}", f"token-{i}"))
    model = atmee.realtime.RealtimeModel(
        avatar_id=AVATAR_ID,
        http_session=fake.session,
        conn_options=APIConnectOptions(max_retry=3, retry_interval=0.0, timeout=5.0),
    )
    session = model.session()
    await session._update_session(instructions="Be brief.")
    stopped: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
    session.on(
        "error", lambda e: None if e.recoverable or stopped.done() else stopped.set_result(e)
    )
    try:
        error = await asyncio.wait_for(stopped, 5.0)
        # the first connection and 3 reconnects: 4 speech sessions, no more
        assert len(fake.calls("POST", SPEECH)) == 4
        assert "kept dropping" in str(error.error)
    finally:
        with contextlib.suppress(APIError):  # the session's own end, raised again
            await session.aclose()
        await model.aclose()


def test_a_new_speech_session_is_sent_only_a_second_of_queued_audio() -> None:
    # A speech session drops audio more than 2 s ahead of real time from its
    # start: what queued while there was none is cut to the newest second.
    from livekit.plugins.atmee.realtime import RealtimeSession

    rate = atmee.realtime._gpt_live.SAMPLE_RATE
    assert RealtimeSession._max_queued_input_audio_samples == rate
    assert atmee.realtime._gpt_live.GPTLiveSession._max_queued_input_audio_samples == 4 * rate


def test_the_history_seeding_a_new_speech_session_fits_its_limits() -> None:
    from livekit.agents.llm._realtime import gpt_live_types as t
    from livekit.plugins.atmee.realtime import _fit_history

    def item(role: str, text: str) -> Any:
        part = t.OutputTextPart(text=text) if role == "assistant" else t.InputTextPart(text=text)
        return t.InputItem(role=role, content=[part])

    # a long call: 80 turns and tool results rendered as developer items
    history = []
    for i in range(80):
        history.append(item("user", f"question {i} " + "x" * 300))
        history.append(item("developer", f"Tool get_weather returned {i} " + "y" * 500))
        history.append(item("assistant", f"answer {i} " + "z" * 300))
    kept = _fit_history(history, "Be brief. " * 300)
    assert kept is not None and 0 < len(kept) <= 50
    assert kept[-1] is history[-1]  # the newest part of the conversation
    chars = [sum(len(p.text) for p in i.content) for i in kept]
    assert sum(chars) <= 32000
    developer = sum(c for i, c in zip(kept, chars, strict=True) if i.role == "developer")
    assert developer + len("Be brief. " * 300) <= 8000
    assert _fit_history(None, None) is None


# --- the face: the agent's events, sealed prompts, render-only sessions ----


def _blob(mode: str, session: int, seq: int) -> dict[str, Any]:
    return {
        "v": 1,
        "keyId": "0123456789abcdef",
        "mode": mode,
        "session": session,
        "seq": seq,
        "nonce": "QEFCQ0RFRkdISUpLTE1OT1BRUlNUVVZX",
        "ct": "rxt1Ar+NCWKtzqXNwvUJ9+Ga2qVhND/jSEyA/MJqDjoHM8HOW1TkGHh+",
    }


class RpcRoom(FakeRoom):
    """A room whose agent records the RPCs it performs; ``answers`` scripts
    them (an ``rtc.RpcError`` is raised), else each is accepted."""

    def __init__(self) -> None:
        super().__init__()
        self.rpcs: list[tuple[str, str, Any]] = []
        self.answers: deque[Any] = deque()

        async def perform_rpc(
            *, destination_identity: str, method: str, payload: str, **_: Any
        ) -> str:
            self.rpcs.append((destination_identity, method, json.loads(payload)))
            if self.answers:
                answer = self.answers.popleft()
                if isinstance(answer, Exception):
                    raise answer
                return json.dumps(answer)
            return json.dumps({"accepted": True})

        self.local_participant = SimpleNamespace(identity="my-agent", perform_rpc=perform_rpc)


def _seq(room: RpcRoom) -> list[tuple[str, int, int]]:
    return [(b["mode"], b["session"], b["seq"]) for _, _, b in room.rpcs]


async def _ready() -> None:
    return None


def test_events_are_checked_before_anything_is_sent() -> None:
    avatar = _avatar()
    for bad in ("furious", "", None, "Amused"):
        with pytest.raises(ValueError, match="emotion must be one of"):
            avatar.set_emotion(bad)  # type: ignore[arg-type]
    for gesture, seconds in (
        ("", None),
        ("   ", None),
        ("x" * 201, None),
        ("nods", 0),
        ("nods", 21),
        ("nods", float("nan")),
        ("nods", True),
    ):
        with pytest.raises(ValueError):
            avatar.gesture(gesture, seconds=seconds)  # type: ignore[arg-type]
    assert len(atmee.EMOTIONS) == 33 and "amused" in atmee.EMOTIONS
    # nothing was opened for them
    assert avatar._face is None and avatar._emotion is None


async def test_sealed_prompts_are_relayed_in_order_and_kept_for_a_replacement() -> None:
    from livekit.plugins.atmee._face import PromptRelay

    room = RpcRoom()
    relay = PromptRelay(room, "atmee-avatar-agent", _ready)  # type: ignore[arg-type]
    for blob in (_blob("talking", 1, 1), _blob("listening", 1, 2), _blob("talking", 1, 3)):
        relay.push(blob)
    relay.push({"mode": "talking", "prompt": "smiles"})  # not a sealed blob: dropped
    await _until(lambda: len(room.rpcs) == 3)
    assert {(who, method) for who, method, _ in room.rpcs} == {
        ("atmee-avatar-agent", "avatar.set_sealed_prompt")
    }
    assert _seq(room) == [("talking", 1, 1), ("listening", 1, 2), ("talking", 1, 3)]
    # a blob is relayed as it came: the plugin cannot read or change it
    assert room.rpcs[0][2] == _blob("talking", 1, 1)

    # a replacement renderer starts with nothing: the latest of each mode first
    room.rpcs.clear()
    relay.renderer_replaced()
    relay.push(_blob("listening", 2, 1))
    await _until(lambda: len(room.rpcs) == 3)
    assert _seq(room) == [("listening", 1, 2), ("talking", 1, 3), ("listening", 2, 1)]
    await relay.aclose()


async def test_a_renderer_that_cannot_open_sealed_prompts_stops_the_relay() -> None:
    from livekit.plugins.atmee._face import PromptRelay

    room = RpcRoom()
    room.answers.append(
        rtc.RpcError(rtc.RpcError.ErrorCode.UNSUPPORTED_METHOD, "Method not supported")
    )
    relay = PromptRelay(room, "atmee-avatar-agent", _ready)  # type: ignore[arg-type]
    relay.push(_blob("talking", 1, 1))
    relay.push(_blob("listening", 1, 2))
    await _until(lambda: relay.unsupported)
    relay.push(_blob("talking", 1, 3))
    await asyncio.sleep(0.02)
    assert _seq(room) == [("talking", 1, 1)]  # asked once, then never again
    # any other failure (the renderer left mid-call) loses nothing that is kept
    room.answers.append(rtc.RpcError(rtc.RpcError.ErrorCode.RECIPIENT_DISCONNECTED, "gone"))
    relay.renderer_replaced()  # a replacement may open them: asked again
    await _until(lambda: len(room.rpcs) == 3)
    assert _seq(room)[1:] == [("listening", 1, 2), ("talking", 1, 3)]
    assert not relay.unsupported
    await relay.aclose()


async def _face_avatar(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> tuple[atmee.AvatarSession, RpcRoom, FakeAgentSession]:
    """A started avatar whose renderer is in the room, on a Causeur speech
    server that answers each start."""

    async def ready(self: Any) -> None:
        return None

    monkeypatch.setattr(_AvatarAudioOutput, "wait_ready", ready)
    fake.ws_started = True
    fake.script("POST", START, 202, STARTED)
    room, agent_session = RpcRoom(), FakeAgentSession()
    avatar = _avatar(http_session=fake.session)
    await avatar.start(agent_session, room)  # type: ignore[arg-type]
    return avatar, room, agent_session


def _render_reserved(session_id: str, token: str, link: str = SESSION_ID) -> dict[str, Any]:
    return {**_reserved(session_id, token), "mode": "render", "avatarSessionId": link}


async def test_the_first_event_opens_a_render_session_linked_to_the_avatar(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    avatar, room, _ = await _face_avatar(fake, monkeypatch)
    assert not fake.calls("POST", SPEECH)  # nothing is opened until the agent asks
    fake.ws_after_start = [
        {"type": "causeur.avatar.prompt", "blob": _blob("talking", 1, 1)},
        {"type": "causeur.avatar.prompt", "blob": _blob("listening", 1, 2)},
    ]
    fake.script("POST", SPEECH, 201, _render_reserved("spch_1", "render-token"))
    avatar.set_emotion("amused")
    avatar.gesture("waves hello", seconds=3)
    avatar.gesture("nods")
    await _until(lambda: len(fake.ws_received) == 4)

    reserved = fake.calls("POST", SPEECH)[0].json
    assert reserved["mode"] == "render" and reserved["avatarSessionId"] == SESSION_ID
    assert fake.calls("GET", "/ws")[0].headers["Authorization"] == "Bearer render-token"
    assert fake.ws_received == [
        {"type": "session.start", "session": {"model": "causeur"}},
        {"type": AVATAR_EVENT, "emotion": "amused"},
        {"type": AVATAR_EVENT, "gesture": "waves hello", "seconds": 3},
        {"type": AVATAR_EVENT, "gesture": "nods"},
    ]
    # Causeur's sealed prompts reach the renderer, in order
    await _until(lambda: len(room.rpcs) == 2)
    assert _seq(room) == [("talking", 1, 1), ("listening", 1, 2)]

    # closing ends the render-only speech session with the render
    fake.script("POST", END, 200, {})
    fake.script("POST", f"{SPEECH}/spch_1/end", 200, {})
    await avatar.aclose()
    assert fake.calls("POST", f"{SPEECH}/spch_1/end")


async def test_an_emotion_asked_for_before_the_start_applies_once_it_is_in(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def ready(self: Any) -> None:
        return None

    monkeypatch.setattr(_AvatarAudioOutput, "wait_ready", ready)
    fake.ws_started = True
    fake.script("POST", START, 202, STARTED)
    fake.script("POST", SPEECH, 201, _render_reserved("spch_1", "t"))
    avatar = _avatar(http_session=fake.session)
    avatar.set_emotion("calm")
    avatar.gesture("waves")  # no avatar yet to show it on: dropped
    await avatar.start(FakeAgentSession(), RpcRoom())  # type: ignore[arg-type]
    await _until(lambda: len(fake.ws_received) == 2)
    assert fake.ws_received[1] == {"type": AVATAR_EVENT, "emotion": "calm"}
    await asyncio.sleep(0.02)
    assert len(fake.ws_received) == 2
    fake.script("POST", END, 200, {})
    fake.script("POST", f"{SPEECH}/spch_1/end", 200, {})
    await avatar.aclose()


async def test_the_agents_playback_is_told_to_the_render_session(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    from livekit.agents.voice.io import PlaybackFinishedEvent

    avatar, _, _ = await _face_avatar(fake, monkeypatch)
    output = avatar._audio_output
    assert output is not None
    output.emit("playback_started", None)  # no render session yet: nobody to tell
    output.emit(
        "playback_finished", PlaybackFinishedEvent(playback_position=1.0, interrupted=False)
    )
    fake.script("POST", SPEECH, 201, _render_reserved("spch_1", "t"))
    avatar.set_emotion("warm")
    await _until(lambda: avatar._face is not None and avatar._face.connected)

    output.emit("playback_started", None)
    output.emit(
        "playback_finished", PlaybackFinishedEvent(playback_position=1.5, interrupted=False)
    )
    output.emit("playback_started", None)
    output.emit(
        "playback_finished", PlaybackFinishedEvent(playback_position=0.25, interrupted=True)
    )
    output.emit("playback_finished", PlaybackFinishedEvent(playback_position=9.0, interrupted=True))
    await _until(lambda: len(fake.ws_received) == 6)
    acks = [e for e in fake.ws_received if e["type"] == "causeur.playback.ack"]
    ids = [(a["delivery_id"], a["playback_id"], a["status"]) for a in acks]
    assert ids == [
        (1, "agent-1", "started"),
        (1, "agent-1", "finished"),
        (2, "agent-2", "started"),
        (2, "agent-2", "finished"),
    ]
    # positions in playback-v2 samples (24 kHz), as the renderer reported them
    assert [(a["played_samples"], a["interrupted"]) for a in acks[1::2]] == [
        (36000, False),
        (6000, True),
    ]
    assert all(a["start_sample"] == 0 for a in acks)
    fake.script("POST", END, 200, {})
    fake.script("POST", f"{SPEECH}/spch_1/end", 200, {})
    await avatar.aclose()


async def test_a_dropped_render_session_is_followed_by_one_told_the_emotion_first(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    avatar, _, _ = await _face_avatar(fake, monkeypatch)
    fake.script("POST", SPEECH, 201, _render_reserved("spch_1", "t1"))
    fake.script("POST", SPEECH, 201, _render_reserved("spch_2", "t2"))
    fake.script("POST", f"{SPEECH}/spch_1/end", 200, {})
    avatar.set_emotion("sad")
    await _until(lambda: len(fake.ws_received) == 2)
    await fake.sockets[0].close()  # dropped, no reason given
    await _until(lambda: len(fake.ws_by_socket) == 2 and len(fake.ws_by_socket[1]) == 2)
    assert fake.ws_by_socket[1] == [
        {"type": "session.start", "session": {"model": "causeur"}},
        {"type": AVATAR_EVENT, "emotion": "sad"},
    ]
    # the dropped one was ended before the next was reserved, linked as before
    order = [(r.method, r.path) for r in fake.requests if r.path.startswith(SPEECH)]
    assert order == [("POST", SPEECH), ("POST", f"{SPEECH}/spch_1/end"), ("POST", SPEECH)]
    assert fake.calls("POST", SPEECH)[1].json["avatarSessionId"] == SESSION_ID
    fake.script("POST", END, 200, {})
    fake.script("POST", f"{SPEECH}/spch_2/end", 200, {})
    await avatar.aclose()


async def test_a_render_session_that_cannot_be_linked_stops_the_events_quietly(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    avatar, _, _ = await _face_avatar(fake, monkeypatch)
    fake.script("POST", SPEECH, 503, {"error": "speech_unavailable", "message": "no"})
    avatar.set_emotion("sad")
    await _until(lambda: avatar._face is not None and avatar._face.stopped)
    avatar.gesture("nods")  # does nothing, raises nothing
    await asyncio.sleep(0.02)
    assert len(fake.calls("POST", SPEECH)) == 1 and not fake.calls("GET", "/ws")
    fake.script("POST", END, 200, {})
    await avatar.aclose()


async def test_a_replacement_renderer_takes_over_the_lost_ones_prompts(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    avatar, room, _ = await _face_avatar(fake, monkeypatch)
    room.emit("participant_connected", _renderer("PA_1"))
    fake.ws_after_start = [{"type": "causeur.avatar.prompt", "blob": _blob("talking", 1, 1)}]
    fake.script("POST", SPEECH, 201, _render_reserved("spch_1", "t"))
    avatar.set_emotion("happy")
    await _until(lambda: len(room.rpcs) == 1)

    replaced: list[Any] = []
    avatar.on("avatar_replaced", replaced.append)
    fake.script("POST", END, 200, {})
    fake.script("POST", START, 202, STARTED2)
    room.emit("participant_disconnected", _renderer("PA_1"))
    await _until(lambda: replaced)
    # it names the session it replaces, and gets the latest prompt of each mode
    assert fake.calls("POST", START)[1].json["replacesSessionId"] == SESSION_ID
    await _until(lambda: len(room.rpcs) == 2)
    assert _seq(room) == [("talking", 1, 1), ("talking", 1, 1)]
    assert len(fake.calls("POST", SPEECH)) == 1  # the render-only session goes on
    fake.script("POST", END2, 200, {})
    fake.script("POST", f"{SPEECH}/spch_1/end", 200, {})
    await avatar.aclose()


async def test_a_replacement_that_cannot_take_over_starts_on_its_own(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    avatar, room, _ = await _face_avatar(fake, monkeypatch)
    room.emit("participant_connected", _renderer("PA_1"))
    fake.script("POST", SPEECH, 201, _render_reserved("spch_1", "t1"))
    fake.script("POST", SPEECH, 201, _render_reserved("spch_2", "t2", link=SESSION_ID2))
    fake.script("POST", f"{SPEECH}/spch_1/end", 200, {})
    avatar.set_emotion("happy")
    await _until(lambda: avatar._face is not None and avatar._face.connected)

    replaced: list[Any] = []
    avatar.on("avatar_replaced", replaced.append)
    fake.script("POST", END, 200, {})
    fake.script("POST", START, 422, {"error": "replaces_other_avatar", "message": "another avatar"})
    fake.script("POST", START, 202, STARTED2)
    room.emit("participant_disconnected", _renderer("PA_1"))
    await _until(lambda: replaced)
    starts = fake.calls("POST", START)
    assert starts[1].json["replacesSessionId"] == SESSION_ID
    assert "replacesSessionId" not in starts[2].json
    # a key of its own: the agent's events go to a session linked to it
    await _until(lambda: len(fake.calls("POST", SPEECH)) == 2)
    assert fake.calls("POST", SPEECH)[1].json["avatarSessionId"] == SESSION_ID2
    await _until(lambda: len(fake.ws_by_socket) == 2 and len(fake.ws_by_socket[1]) == 2)
    assert fake.ws_by_socket[1][1] == {"type": AVATAR_EVENT, "emotion": "happy"}
    fake.script("POST", END2, 200, {})
    fake.script("POST", f"{SPEECH}/spch_2/end", 200, {})
    await avatar.aclose()


# --- text mode: atmee.TTS ----------------------------------------------------


class TextCauseur:
    """Causeur's text mode, as far as the plugin sees it: each reply, once
    done, is one playback of ``samples`` of audio with its words timed, ended
    once the client acknowledges it played, or cut off by a cancel."""

    def __init__(self, fake: FakeAtmee, *, samples: int = 2400, ack_timeout: float = 5.0) -> None:
        self.fake, self.samples, self.ack_timeout = fake, samples, ack_timeout
        self.texts: dict[str, str] = defaultdict(str)
        self.acks: list[dict[str, Any]] = []
        self.delivery = 0
        self.playing: dict[str, Any] = {}
        self.cancelled: list[str] = []
        self.hold = False  # deliver no reply's audio until released
        # acknowledgments Causeur would fail the session for
        self.violations: list[str] = []
        self.sent: dict[int, dict[str, Any]] = {}
        fake.ws_started = True
        fake.on_ws = self.handle

    def check(self, ack: dict[str, Any]) -> None:
        """Causeur's rules for a playback-v2 acknowledgment (ControlledPlayout.tick)."""
        d = self.sent.get(ack["delivery_id"])
        if d is None:
            return  # late or duplicate: ignored
        if ack["playback_id"] != d["playback_id"] or ack["start_sample"] != 0:
            self.violations.append("identity mismatch")
        if ack["status"] != "finished":
            return
        played, source = ack.get("played_samples"), ack.get("position_source")
        if source not in ("renderer_reported", "not_submitted", "renderer_lost"):
            self.violations.append(f"position source {source}")
        if type(played) is not int or played < 0 or played > d["samples"]:
            self.violations.append(f"played {played} of {d['samples']}")
        if source == "not_submitted" and played != 0:
            self.violations.append("unsubmitted audio played")
        interrupted = ack.get("interrupted")
        if not d["clearing"] and (not d["ended"] or interrupted):
            self.violations.append("unexpected completion")
        if not interrupted and played != d["samples"]:
            self.violations.append("incomplete natural completion")

    async def handle(self, ws: web.WebSocketResponse, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "causeur.text.delta":
            self.texts[event["reply_id"]] += event["delta"]
        elif kind == "causeur.text.done" and not self.hold:
            await self.play(ws, event["reply_id"])
        elif kind == "causeur.playback.ack":
            self.acks.append(event)
            self.check(event)
            playing = self.playing.get(event["delivery_id"])
            if playing is not None and event["status"] == "finished":
                del self.playing[event["delivery_id"]]
                await ws.send_json({"type": "causeur.playback.transcript_end", "reply_id": playing})
        elif kind == "playback.cancel":
            self.cancelled.append(event["reply_id"])
            for delivery, reply_id in self.playing.items():
                if reply_id == event["reply_id"]:
                    self.sent[delivery]["clearing"] = True
                    await ws.send_json({"type": "causeur.playback.clear", "delivery_id": delivery})

    async def play(self, ws: web.WebSocketResponse, reply_id: str) -> None:
        import base64
        import re

        self.delivery += 1
        d = self.delivery
        self.playing[d] = reply_id
        self.sent[d] = {
            "playback_id": 100 + d,
            "samples": self.samples,
            "ended": False,
            "clearing": False,
        }
        said = re.sub(r"\s*<[^<>]*>\s*", " ", self.texts[reply_id]).strip()
        await ws.send_json(
            {
                "type": "causeur.playback.start",
                "delivery_id": d,
                "playback_id": 100 + d,
                "start_sample": 0,
                "sample_rate": 24000,
                "reply_id": reply_id,
            }
        )
        pcm = base64.b64encode(bytes(2 * self.samples)).decode()
        await ws.send_json(
            {
                "type": "causeur.playback.audio",
                "delivery_id": d,
                "offset_samples": 0,
                "delta": pcm,
                "chunk_samples": self.samples,
            }
        )
        await ws.send_json(
            {
                "type": "causeur.text.words",
                "reply_id": reply_id,
                "playback_id": 100 + d,
                "words": [{"text": said, "start_sample": 0, "end_sample": self.samples}],
            }
        )
        self.sent[d]["ended"] = True
        await ws.send_json({"type": "causeur.playback.end", "delivery_id": d})


def _text_reserved(session_id: str, token: str, link: str | None = None) -> dict[str, Any]:
    answer = {**_reserved(session_id, token), "mode": "text"}
    if link:
        answer["avatarSessionId"] = link
    return answer


async def _speak(voice: atmee.TTS, *texts: str) -> tuple[bytes, list[Any]]:
    """Stream ``texts`` as one reply: its audio, and its timed words."""
    stream = voice.stream()
    for text in texts:
        stream.push_text(text)
    stream.end_input()
    audio, words = b"", []
    async for ev in stream:
        audio += bytes(ev.frame.data)
        if ev.frame.userdata.get("lk.timed_transcripts"):
            words += ev.frame.userdata["lk.timed_transcripts"]
    await stream.aclose()
    return audio, words


async def test_text_mode_voices_the_agents_text_and_times_its_words(fake: FakeAtmee) -> None:
    causeur = TextCauseur(fake)
    fake.script("POST", SPEECH, 201, _text_reserved("spch_t", "text-token"))
    voice = atmee.TTS(avatar_id=AVATAR_ID, http_session=fake.session, language="fr-FR")
    assert voice.capabilities.streaming and voice.capabilities.aligned_transcript
    assert (voice.provider, voice.model, voice.sample_rate) == ("atmee", "causeur", 24000)

    audio, words = await _speak(voice, "Hello <emotion:am", "used> there.")
    assert len(audio) == 2 * 2400  # Causeur's audio, as it came
    assert [str(w) for w in words] == ["Hello there."]  # no tags
    assert (words[0].start_time, words[0].end_time) == (0.0, 0.1)

    reserved = fake.calls("POST", SPEECH)[0].json
    assert reserved["mode"] == "text" and "avatarSessionId" not in reserved
    assert reserved["language"] == "fr-FR"
    sent = fake.ws_received
    assert sent[0] == {"type": "session.start", "session": {"model": "causeur"}}
    reply_id = sent[1]["reply_id"]
    assert [m["type"] for m in sent[1:4]] == [
        "causeur.text.delta",
        "causeur.text.delta",
        "causeur.text.done",
    ]
    assert causeur.texts[reply_id] == "Hello <emotion:amused> there."
    # with no renderer to say otherwise, the audio counts as played once handed on
    assert [(a["status"], a.get("played_samples")) for a in causeur.acks] == [
        ("started", None),
        ("finished", 2400),
    ]
    assert causeur.acks[1]["interrupted"] is False
    assert {(a["delivery_id"], a["playback_id"], a["start_sample"]) for a in causeur.acks} == {
        (1, 101, 0)
    }

    # one speech session serves the whole conversation
    await _speak(voice, "And again.")
    assert causeur.violations == []
    assert len(fake.calls("POST", SPEECH)) == 1
    fake.script("POST", f"{SPEECH}/spch_t/end", 200, {})
    await voice.aclose()
    assert fake.calls("POST", f"{SPEECH}/spch_t/end")


async def test_a_reply_the_agent_stops_is_cancelled(fake: FakeAtmee) -> None:
    causeur = TextCauseur(fake)
    causeur.hold = True  # Causeur has not started voicing it yet
    fake.script("POST", SPEECH, 201, _text_reserved("spch_t", "t"))
    voice = atmee.TTS(avatar_id=AVATAR_ID, http_session=fake.session)
    stream = voice.stream()
    stream.push_text("A long story.")
    stream.end_input()
    await _until(lambda: any(m["type"] == "causeur.text.done" for m in fake.ws_received))
    await stream.aclose()  # the agent was interrupted
    await _until(lambda: causeur.cancelled)
    assert causeur.cancelled == [fake.ws_received[1]["reply_id"]]
    fake.script("POST", f"{SPEECH}/spch_t/end", 200, {})
    await voice.aclose()


def test_the_words_not_yet_voiced_are_found_past_the_tags() -> None:
    from livekit.plugins.atmee.tts import _unvoiced

    text = "Hello <emotion:amused> there, [laughs] my friend. How are you?"
    assert _unvoiced(text, "") == text
    assert _unvoiced(text, "Hello there, ") == "[laughs] my friend. How are you?"
    assert _unvoiced(text, "Hello there, my friend. ") == "How are you?"
    assert _unvoiced(text, "Hello there, my friend. How are you?") == ""
    assert _unvoiced("It's <gesture:waves:2>fine", "It's ") == "<gesture:waves:2>fine"


async def test_a_dropped_text_session_goes_on_with_what_was_not_voiced(fake: FakeAtmee) -> None:
    causeur = TextCauseur(fake)
    causeur.hold = True
    fake.script("POST", SPEECH, 201, _text_reserved("spch_1", "t1"))
    fake.script("POST", SPEECH, 201, _text_reserved("spch_2", "t2"))
    fake.script("POST", f"{SPEECH}/spch_1/end", 200, {})
    voice = atmee.TTS(avatar_id=AVATAR_ID, http_session=fake.session)
    stream = voice.stream()
    stream.push_text("One <emotion:sad>two. Three four.")
    stream.end_input()
    await _until(lambda: any(m["type"] == "causeur.text.done" for m in fake.ws_received))
    first_id = fake.ws_received[1]["reply_id"]
    # Causeur voiced its first two words, then the connection dropped
    ws = fake.sockets[0]
    import base64

    await ws.send_json(
        {
            "type": "causeur.playback.start",
            "delivery_id": 1,
            "playback_id": 1,
            "start_sample": 0,
            "sample_rate": 24000,
            "reply_id": first_id,
        }
    )
    await ws.send_json(
        {
            "type": "causeur.playback.audio",
            "delivery_id": 1,
            "offset_samples": 0,
            "delta": base64.b64encode(bytes(4800)).decode(),
        }
    )
    await ws.send_json(
        {
            "type": "causeur.text.words",
            "reply_id": first_id,
            "playback_id": 1,
            "words": [{"text": "One two. ", "start_sample": 0, "end_sample": 2400}],
        }
    )
    await asyncio.sleep(0.02)
    causeur.hold = False
    await ws.close()
    audio, words = b"", []
    async for ev in stream:
        audio += bytes(ev.frame.data)
        words += ev.frame.userdata.get("lk.timed_transcripts") or []
    # the new session is told the emotion first, then what was not voiced
    second = fake.ws_by_socket[1]
    assert second[1] == {"type": AVATAR_EVENT, "emotion": "sad"}
    assert second[2]["type"] == "causeur.text.delta" and second[2]["delta"] == "Three four."
    assert second[2]["reply_id"] != first_id and second[3]["type"] == "causeur.text.done"
    # the audio received plays on, and the rest follows it
    assert len(audio) == 4800 + 2 * 2400
    assert [str(w) for w in words] == ["One two. ", "Three four."]
    assert words[1].start_time == pytest.approx(0.1)
    await stream.aclose()
    fake.script("POST", f"{SPEECH}/spch_2/end", 200, {})
    await voice.aclose()


async def test_an_avatar_is_the_face_of_an_atmee_voice_of_its_avatar(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    from livekit.agents.voice.io import PlaybackFinishedEvent

    async def ready(self: Any) -> None:
        return None

    monkeypatch.setattr(_AvatarAudioOutput, "wait_ready", ready)
    causeur = TextCauseur(fake)
    voice = atmee.TTS(avatar_id=AVATAR_ID, http_session=fake.session)
    fake.script("POST", START, 202, STARTED)
    fake.script("POST", SPEECH, 201, _text_reserved("spch_t", "t", link=SESSION_ID))
    fake.ws_after_start = [{"type": "causeur.avatar.prompt", "blob": _blob("talking", 1, 1)}]
    room, agent_session = RpcRoom(), FakeAgentSession()
    agent_session.tts = voice  # type: ignore[attr-defined]
    avatar = _avatar(http_session=fake.session)
    await avatar.start(agent_session, room)  # type: ignore[arg-type]
    assert avatar._voice is voice
    # the voice's speech session opens as soon as it has a face, linked to
    # it: the first reply does not wait for it to be reserved and started
    assert voice._text is not None
    await _until(lambda: voice._text is not None and voice._text._connection.connected)

    avatar.set_emotion("warm")  # through the voice's session: no render-only one
    stream = voice.stream()
    stream.push_text("Hi <gesture:waves hello:2> there.")
    stream.end_input()
    await _until(lambda: causeur.playing)
    reserved = fake.calls("POST", SPEECH)
    assert len(reserved) == 1 and reserved[0].json["mode"] == "text"
    assert reserved[0].json["avatarSessionId"] == SESSION_ID
    assert {"type": AVATAR_EVENT, "emotion": "warm"} in fake.ws_received
    await _until(lambda: len(room.rpcs) == 1)  # its prompts reach the renderer

    # the renderer says when the reply plays, and where it stops
    output = avatar._audio_output
    assert output is not None
    frames = []
    async for ev in stream:
        frames.append(ev)
        if sum(len(f.frame.data) for f in frames) >= 2 * 2400:
            break
    await asyncio.sleep(0.02)
    assert causeur.acks == []  # nothing is said before the renderer says it
    output.emit("playback_started", None)
    output.emit(
        "playback_finished", PlaybackFinishedEvent(playback_position=0.1, interrupted=False)
    )
    await _until(lambda: len(causeur.acks) == 2)
    assert [(a["status"], a.get("played_samples")) for a in causeur.acks] == [
        ("started", None),
        ("finished", 2400),
    ]
    async for _ in stream:
        pass
    await stream.aclose()
    assert causeur.violations == []
    fake.script("POST", END, 200, {})
    fake.script("POST", f"{SPEECH}/spch_t/end", 200, {})
    await avatar.aclose()
    await voice.aclose()


async def test_a_voice_of_another_avatar_leaves_the_face_lip_syncing(
    fake: FakeAtmee, caplog: pytest.LogCaptureFixture
) -> None:
    other = atmee.TTS(avatar_id="99999999-0000-4000-8000-000000000000", http_session=fake.session)
    fake.script("POST", START, 202, STARTED)
    agent_session = FakeAgentSession()
    agent_session.tts = other  # type: ignore[attr-defined]
    avatar = _avatar(http_session=fake.session)
    with caplog.at_level("WARNING"):
        await avatar.start(agent_session, RpcRoom())  # type: ignore[arg-type]
    assert avatar._voice is None and "another avatar" in caplog.text
    avatar.set_emotion("warm")  # does nothing: prompts fit only their avatar
    await asyncio.sleep(0.02)
    assert not fake.calls("POST", SPEECH)
    fake.script("POST", END, 200, {})
    await avatar.aclose()
    await other.aclose()


def _deliveries() -> tuple[Any, list[dict[str, Any]], list[Any]]:
    from livekit.plugins.atmee._face import Deliveries

    acks: list[dict[str, Any]] = []
    cancels: list[Any] = []
    deliveries = Deliveries(acks.append, cancel=cancels.append)
    return deliveries, acks, cancels


def _delivered(deliveries: Any, samples: int = 2400, *, hand_on: bool = True) -> Any:
    import base64

    d = deliveries.start(
        {
            "delivery_id": 1,
            "playback_id": 7,
            "start_sample": 0,
            "sample_rate": 24000,
            "reply_id": "r1",
        }
    )
    got = deliveries.audio(
        {
            "delivery_id": 1,
            "offset_samples": 0,
            "delta": base64.b64encode(bytes(2 * samples)).decode(),
        }
    )
    assert got is not None
    if hand_on:
        deliveries.emitted(d, samples)
    return d


def _finished(acks: list[dict[str, Any]]) -> list[tuple[int, bool, str]]:
    return [
        (a["played_samples"], a["interrupted"], a["position_source"])
        for a in acks
        if a["status"] == "finished"
    ]


def test_a_renderer_interrupted_before_causeur_cleared_waits_for_the_clear() -> None:
    deliveries, acks, cancels = _deliveries()
    deliveries.set_receipts(True)
    d = _delivered(deliveries)
    deliveries.segment_started()
    assert [a["status"] for a in acks] == ["started"]
    deliveries.segment_finished(0.05, True)  # the agent was interrupted
    assert cancels == [d] and _finished(acks) == []  # Causeur is asked to cut it first
    deliveries.clear({"delivery_id": 1})
    assert _finished(acks) == [(1200, True, "renderer_reported")]


def test_a_clear_before_the_renderer_stopped_waits_for_where_it_stopped() -> None:
    deliveries, acks, cancels = _deliveries()
    deliveries.set_receipts(True)
    _delivered(deliveries)
    deliveries.segment_started()
    deliveries.clear({"delivery_id": 1})
    assert _finished(acks) == []
    deliveries.segment_finished(9.0, True)  # never more than it was sent
    assert _finished(acks) == [(2400, True, "renderer_reported")] and cancels == []


def test_a_natural_finish_waits_for_causeurs_end() -> None:
    deliveries, acks, _ = _deliveries()
    deliveries.set_receipts(True)
    _delivered(deliveries)
    deliveries.segment_started()
    deliveries.segment_finished(0.1, False)
    assert _finished(acks) == []
    deliveries.end({"delivery_id": 1})
    assert _finished(acks) == [(2400, False, "renderer_reported")]


def test_a_clear_crossing_a_natural_finish_is_answered_as_interrupted() -> None:
    # Causeur takes a clear as a barrier: a natural finish already on its
    # way when it cut the reply does not answer it, so the clear is answered
    # again, or nothing plays until Causeur gives up on it (10 s)
    deliveries, acks, _ = _deliveries()
    deliveries.set_receipts(True)
    _delivered(deliveries)
    deliveries.segment_started()
    deliveries.end({"delivery_id": 1})
    deliveries.segment_finished(0.1, False)
    deliveries.clear({"delivery_id": 1})
    assert _finished(acks) == [
        (2400, False, "renderer_reported"),
        (2400, True, "renderer_reported"),
    ]
    deliveries.clear({"delivery_id": 1})  # answered once
    assert len(_finished(acks)) == 2


def test_a_lost_renderers_reply_is_sent_again_to_its_replacement() -> None:
    deliveries, acks, _ = _deliveries()
    deliveries.set_receipts(True)
    _delivered(deliveries)
    deliveries.segment_started()
    deliveries.end({"delivery_id": 1})
    deliveries.renderer_lost()
    assert _finished(acks) == []  # not taken as heard
    deliveries.set_receipts(True)  # a replacement is in: Causeur sends the rest to it
    assert _finished(acks) == [(0, True, "renderer_lost")]

    # a clear while no renderer is there is answered at once
    deliveries, acks, _ = _deliveries()
    deliveries.set_receipts(True)
    _delivered(deliveries)
    deliveries.renderer_lost()
    deliveries.clear({"delivery_id": 1})
    assert _finished(acks) == [(0, True, "renderer_reported")]

    # with no replacement to come, what waited counts as handed on
    deliveries, acks, _ = _deliveries()
    deliveries.set_receipts(True)
    _delivered(deliveries)
    deliveries.end({"delivery_id": 1})
    deliveries.renderer_lost()
    deliveries.set_receipts(False)
    assert _finished(acks) == [(2400, False, "renderer_reported")]


async def test_a_renderer_that_does_not_start_a_reply_is_reported_stuck(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from livekit.plugins.atmee import _face

    monkeypatch.setattr(_face, "STALL_TIMEOUT", 0.01)
    stalls: list[int] = []

    def deliveries() -> Any:
        d = _face.Deliveries(lambda _: None, stalled=lambda: stalls.append(1))
        d.set_receipts(True)
        return d

    d = deliveries()
    _delivered(d, samples=2400)  # 0.1 s, more to come: it cannot start yet
    await asyncio.sleep(0.03)
    assert stalls == []
    d.end({"delivery_id": 1})  # all of it is in now
    await _until(lambda: stalls == [1])

    d = deliveries()
    _delivered(d, samples=24000)  # a second of it: it could start
    d.segment_started()
    await asyncio.sleep(0.03)
    assert stalls == [1]  # it did


def test_a_delivery_cleared_before_any_was_played_played_nothing() -> None:
    deliveries, acks, _ = _deliveries()
    deliveries.set_receipts(True)
    _delivered(deliveries, hand_on=False)
    deliveries.clear({"delivery_id": 1})
    assert _finished(acks) == [(0, True, "not_submitted")]
    # handed on, but no renderer took it up: nothing heard either
    deliveries, acks, _ = _deliveries()
    deliveries.set_receipts(True)
    _delivered(deliveries)
    deliveries.clear({"delivery_id": 1})
    assert _finished(acks) == [(0, True, "not_submitted")]


def test_without_a_renderer_what_was_handed_on_counts_as_played() -> None:
    deliveries, acks, _ = _deliveries()
    d = _delivered(deliveries, hand_on=False)
    deliveries.emitted(d, 1000)
    deliveries.clear({"delivery_id": 1})
    assert _finished(acks) == [(1000, True, "renderer_reported")]
    # a renderer gone mid-delivery: what waited for its word is settled
    deliveries, acks, _ = _deliveries()
    deliveries.set_receipts(True)
    _delivered(deliveries)
    deliveries.end({"delivery_id": 1})
    assert acks == []
    deliveries.set_receipts(False)
    assert [a["status"] for a in acks] == ["started", "finished"]
    assert _finished(acks) == [(2400, False, "renderer_reported")]


def test_playback_audio_out_of_order_or_at_another_rate_is_ignored() -> None:
    import base64

    deliveries, acks, _ = _deliveries()
    assert deliveries.start({"delivery_id": 1, "playback_id": 1, "sample_rate": 16000}) is None
    _delivered(deliveries)
    pcm = base64.b64encode(bytes(20)).decode()
    assert deliveries.audio({"delivery_id": 1, "offset_samples": 5, "delta": pcm}) is None
    assert deliveries.audio({"delivery_id": 2, "offset_samples": 2400, "delta": pcm}) is None


async def test_a_failed_reservation_is_tried_again_like_a_drop(fake: FakeAtmee) -> None:
    causeur = TextCauseur(fake)
    fake.script("POST", SPEECH, 502, {"error": "bad_gateway", "message": "x"})
    fake.script("POST", SPEECH, 201, _text_reserved("spch_t", "t"))
    voice = atmee.TTS(avatar_id=AVATAR_ID, http_session=fake.session, conn_options=FAST)
    audio, _ = await _speak(voice, "Still here.")
    assert len(audio) == 2 * 2400 and len(fake.calls("POST", SPEECH)) == 2
    assert causeur.violations == []
    fake.script("POST", f"{SPEECH}/spch_t/end", 200, {})
    await voice.aclose()


async def test_a_session_refused_for_want_of_a_free_slot_says_why(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    full = {"error": "concurrent_session_limit", "message": "Concurrent session limit exceeded"}
    fake.script("POST", SPEECH, 402, full)
    voice = atmee.TTS(avatar_id=AVATAR_ID, http_session=fake.session, conn_options=FAST)
    with pytest.raises(APIError) as exc:
        await _speak(voice, "Hello.")
    assert "needs a slot of its own" in str(exc.value)
    assert len(fake.calls("POST", SPEECH)) == 1  # a refusal is not asked again
    await voice.aclose()

    avatar, _, _ = await _face_avatar(fake, monkeypatch)
    fake.script("POST", SPEECH, 402, full)
    with caplog.at_level("WARNING"):
        avatar.set_emotion("sad")
        await _until(lambda: "shares the render's slot" in caplog.text)
    fake.script("POST", END, 200, {})
    await avatar.aclose()


async def test_a_session_whose_face_atmee_does_not_direct_says_so(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    avatar, _, _ = await _face_avatar(fake, monkeypatch)
    fake.script("POST", SPEECH, 201, _render_reserved("spch_1", "t"))
    original = AVATAR_EVENT
    globals()["AVATAR_EVENT"] = "causeur.directive.set"  # no face: no events advertised
    try:
        with caplog.at_level("WARNING"):
            avatar.set_emotion("sad")
            await _until(lambda: avatar._face is not None and avatar._face.connected)
    finally:
        globals()["AVATAR_EVENT"] = original
    assert "does not direct this avatar's face" in caplog.text
    fake.script("POST", END, 200, {})
    fake.script("POST", f"{SPEECH}/spch_1/end", 200, {})
    await avatar.aclose()


def test_a_barge_in_before_the_renderer_started_cuts_the_delivery() -> None:
    deliveries, acks, cancels = _deliveries()
    deliveries.set_receipts(True)
    d = _delivered(deliveries)
    deliveries.end({"delivery_id": 1})
    deliveries.segment_finished(0.0, True)  # cleared before it ever played
    assert cancels == [d] and acks == []
    deliveries.clear({"delivery_id": 1})
    assert _finished(acks) == [(0, True, "renderer_reported")]


class Handoffs(FakeAgentSession):
    """An agent session whose current agent may bring its own TTS."""

    def __init__(self) -> None:
        super().__init__()
        self.tts: Any = None
        self.agent: Any = None

    @property
    def current_agent(self) -> Any:
        if self.agent is None:
            raise RuntimeError("VoiceAgent isn't running")
        return self.agent

    def hand_off(self, tts: Any) -> None:
        from livekit.agents.llm import AgentHandoff
        from livekit.agents.voice.events import ConversationItemAddedEvent

        self.agent = SimpleNamespace(tts=tts)
        item = AgentHandoff(old_agent_id=None, new_agent_id="next")
        self.emit("conversation_item_added", ConversationItemAddedEvent(item=item))


async def test_the_face_follows_the_agents_voice_across_handoffs(
    fake: FakeAtmee, caplog: pytest.LogCaptureFixture
) -> None:
    from livekit.agents import NOT_GIVEN

    mine = atmee.TTS(avatar_id=AVATAR_ID, http_session=fake.session)
    other = atmee.TTS(avatar_id="99999999-0000-4000-8000-000000000000", http_session=fake.session)
    fake.script("POST", START, 202, STARTED)
    agent_session = Handoffs()
    avatar = _avatar(http_session=fake.session)
    await avatar.start(agent_session, RpcRoom())  # type: ignore[arg-type]
    assert avatar._voice is None  # no Atmee voice yet

    agent_session.hand_off(mine)  # an agent with its own Atmee voice of this avatar
    assert avatar._voice is mine and mine._face is avatar
    with caplog.at_level("WARNING"):
        agent_session.hand_off(other)  # one of another avatar: warned, not linked
    assert avatar._voice is None and mine._face is None and "another avatar" in caplog.text
    agent_session.tts = mine
    agent_session.hand_off(NOT_GIVEN)  # back to the session's own voice
    assert avatar._voice is mine and avatar._mismatched is None
    agent_session.hand_off(None)  # an agent that speaks with no TTS
    agent_session.tts = None
    agent_session.hand_off(NOT_GIVEN)
    assert avatar._voice is None and avatar._mismatched is None
    fake.script("POST", END, 200, {})
    await avatar.aclose()
    await mine.aclose()
    await other.aclose()


async def test_losing_the_face_reserves_no_new_text_session(fake: FakeAtmee) -> None:
    causeur = TextCauseur(fake)
    fake.script("POST", START, 202, STARTED)
    fake.script("POST", SPEECH, 201, _text_reserved("spch_t", "t", link=SESSION_ID))
    voice = atmee.TTS(avatar_id=AVATAR_ID, http_session=fake.session)
    agent_session = FakeAgentSession()
    agent_session.tts = voice  # type: ignore[attr-defined]
    avatar = _avatar(http_session=fake.session)
    await avatar.start(agent_session, RpcRoom())  # type: ignore[arg-type]
    voice._session().ensure_started()
    await _until(lambda: voice._text is not None and voice._text._connection.connected)
    fake.script("POST", END, 200, {})
    await avatar.aclose()  # the face goes; the voice speaks on, on its session
    await asyncio.sleep(0.05)
    assert len(fake.calls("POST", SPEECH)) == 1
    assert voice._text is not None and not voice._text.deliveries.receipts
    assert causeur.violations == []
    fake.script("POST", f"{SPEECH}/spch_t/end", 200, {})
    await voice.aclose()


async def test_a_replacement_refused_by_an_api_without_the_field_starts_on_its_own(
    fake: FakeAtmee,
) -> None:
    avatar, room, _, events = await _started_avatar(fake)
    fake.script("POST", END, 200, {})
    fake.script("POST", START, 422, {"code": 422, "message": "unknown field replacesSessionId"})
    fake.script("POST", START, 202, STARTED2)
    room.emit("participant_disconnected", _renderer("PA_1"))
    await _until(lambda: events["avatar_replaced"])
    starts = fake.calls("POST", START)
    assert "replacesSessionId" in starts[1].json and "replacesSessionId" not in starts[2].json
    assert not events["avatar_lost"]
    fake.script("POST", END2, 200, {})
    await avatar.aclose()


class SpeechCauseur(TextCauseur):
    """Causeur's speech mode on a speech session linked to the avatar: it
    takes playback control when asked (``directs``), and plays each reply
    as one delivery whose transcript ends once the client acknowledged it."""

    def __init__(self, fake: FakeAtmee, *, directs: bool = True) -> None:
        super().__init__(fake)
        fake.ws_started = False  # session.start is answered here
        self.directs = directs
        self.starts: list[dict[str, Any]] = []
        self.ws: Any = None
        self.events: list[dict[str, Any]] = []
        self.ended: list[int] = []
        self.extensions = [AVATAR_EVENT]

    async def handle(self, ws: web.WebSocketResponse, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "session.start":
            self.ws = ws
            self.starts.append(event["session"])
            session: dict[str, Any] = {"id": "live_x", "extensions": list(self.extensions)}
            if self.directs and event["session"].get("playback_control") == "playback-v2":
                session["playback_control"] = "playback-v2"
            await ws.send_json({"type": "session.started", "session": session})
        elif kind == AVATAR_EVENT:
            self.events.append(event)
        elif kind == "session.close":
            await ws.send_json({"type": "session.closed", "reason": "client_closed"})
            await ws.close()
        elif kind == "causeur.playback.ack":
            self.acks.append(event)
            self.check(event)
            d = event["delivery_id"]
            if event["status"] == "finished" and d in self.playing:
                del self.playing[d]
                self.ended.append(d)
                await ws.send_json(
                    {"type": "causeur.playback.transcript_end", "stream_id": 100 + d}
                )
        elif kind == "playback.cancel":
            self.cancelled.append(event["stream_id"])
            for d in list(self.playing):
                if 100 + d == event["stream_id"]:
                    await self.clear(d)

    async def say(self, text: str, *, end: bool = True) -> int:
        import base64

        self.delivery += 1
        d = self.delivery
        self.playing[d] = text
        self.sent[d] = {"playback_id": 100 + d, "samples": self.samples}
        self.sent[d].update(ended=False, clearing=False)
        ws = self.ws
        await ws.send_json({"type": "session.output_transcript.delta", "delta": text})
        await ws.send_json(
            {
                "type": "causeur.playback.start",
                "delivery_id": d,
                "playback_id": 100 + d,
                "start_sample": 0,
                "sample_rate": 24000,
            }
        )
        pcm = base64.b64encode(bytes(2 * self.samples)).decode()
        await ws.send_json(
            {"type": "causeur.playback.audio", "delivery_id": d, "offset_samples": 0, "delta": pcm}
        )
        if end:
            self.sent[d]["ended"] = True
            await ws.send_json({"type": "causeur.playback.end", "delivery_id": d})
        return d

    async def clear(self, d: int) -> None:
        self.sent[d]["clearing"] = True
        await self.ws.send_json({"type": "causeur.playback.clear", "delivery_id": d})


class PlayedSink:
    """What the plugin plays on the avatar's output, recorded."""

    def __init__(self, output: Any) -> None:
        self.calls: list[tuple[str, int]] = []

        async def capture(frame: rtc.AudioFrame) -> None:
            self.calls.append(("audio", frame.samples_per_channel))

        output.capture_frame = capture
        output.flush = lambda: self.calls.append(("flush", 0))
        output.clear_buffer = lambda: self.calls.append(("clear", 0))


async def _speech_avatar(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch, *, directs: bool = True
) -> tuple[Any, ...]:
    """An avatar whose agent speaks with the Atmee speech-to-speech model of
    the same avatar, and the model's session, on a speech server of
    ``directs``."""
    causeur = SpeechCauseur(fake, directs=directs)
    model = atmee.realtime.RealtimeModel(avatar_id=AVATAR_ID, http_session=fake.session)
    avatar, room, agent_session = await _face_avatar(fake, monkeypatch)
    fake.ws_started = False
    agent_session.llm = model  # type: ignore[attr-defined]
    avatar._find_voice(agent_session)
    sink = PlayedSink(avatar._audio_output)
    fake.script("POST", SPEECH, 201, {**_reserved("spch_s", "t"), "avatarSessionId": SESSION_ID})
    session = model.session()
    replies: list[Any] = []
    session.on("generation_created", replies.append)
    await session._update_session(instructions="Be brief.")  # type: ignore[attr-defined]
    await _until(lambda: causeur.ws is not None)
    return model, session, avatar, room, agent_session, causeur, sink, replies


async def _close_speech(model: Any, session: Any, avatar: Any, fake: FakeAtmee) -> None:
    fake.script("POST", f"{SPEECH}/spch_s/end", 200, {})
    fake.script("POST", END, 200, {})
    await session.aclose()
    await avatar.aclose()
    await model.aclose()


async def _reply_text(ev: Any) -> str:
    text = ""
    async for message in ev.message_stream:
        async for chunk in message.text_stream:
            text += str(chunk)
    return text


async def test_a_linked_speech_session_plays_on_the_avatar_and_directs_its_face(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    from livekit.agents.voice.io import PlaybackFinishedEvent

    model, session, avatar, room, agent_session, causeur, sink, replies = await _speech_avatar(
        fake, monkeypatch
    )
    reserved = fake.calls("POST", SPEECH)[0].json
    assert reserved["mode"] == "speech" and reserved["avatarSessionId"] == SESSION_ID
    assert causeur.starts[0]["playback_control"] == "playback-v2"
    duplex = session.duplex_session
    await _until(lambda: duplex.directing)
    # the agent session has no audio of its own meanwhile
    assert agent_session.output.audio is avatar._silent
    assert not agent_session.output.audio_enabled

    avatar.set_emotion("sad")
    avatar.gesture("waves hello", seconds=2)
    await _until(lambda: len(causeur.events) == 2)
    assert causeur.events == [
        {"type": AVATAR_EVENT, "emotion": "sad"},
        {"type": AVATAR_EVENT, "gesture": "waves hello", "seconds": 2},
    ]
    assert avatar._face is None  # no render-only session beside it

    await causeur.ws.send_json({"type": "causeur.avatar.prompt", "blob": _blob("talking", 1, 1)})
    d = await causeur.say("Hello there.")
    await _until(lambda: ("flush", 0) in sink.calls)
    assert sink.calls == [("audio", 2400), ("flush", 0)]  # one segment, as Causeur paced it
    output = avatar._audio_output
    output.emit("playback_started", None)
    output.emit(
        "playback_finished", PlaybackFinishedEvent(playback_position=0.1, interrupted=False)
    )
    await _until(lambda: causeur.ended == [d])
    assert [(a["status"], a.get("played_samples")) for a in causeur.acks] == [
        ("started", None),
        ("finished", 2400),
    ]
    assert causeur.violations == []
    # the reply is the agent's, as words alone
    assert len(replies) == 1 and await _reply_text(replies[0]) == "Hello there."
    await _until(lambda: room.rpcs)
    assert room.rpcs[0][1] == "avatar.set_sealed_prompt"
    assert not [c for c in fake.calls("POST", SPEECH) if c.json.get("mode") == "render"]
    await _close_speech(model, session, avatar, fake)
    # the avatar's output is the agent's again once nothing directs it
    assert agent_session.output.audio is avatar._audio_output
    assert agent_session.output.audio_enabled


async def test_causeurs_barge_in_cuts_the_avatar_and_is_acknowledged_after_its_clear(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    from livekit.agents.voice.io import PlaybackFinishedEvent

    model, session, avatar, _, _, causeur, sink, _ = await _speech_avatar(fake, monkeypatch)
    await _until(lambda: session.duplex_session.directing)
    output = avatar._audio_output
    d = await causeur.say("A long answer", end=False)
    await _until(lambda: ("audio", 2400) in sink.calls)
    output.emit("playback_started", None)
    await causeur.clear(d)  # the user spoke over it
    await _until(lambda: ("clear", 0) in sink.calls)
    # the open segment is ended before it is cleared, as the agent's own
    # playback does: the renderer drops the rest of a cleared segment, so the
    # next reply must open a new one, or it is never heard
    assert sink.calls == [("audio", 2400), ("flush", 0), ("clear", 0)]
    output.emit(
        "playback_finished", PlaybackFinishedEvent(playback_position=0.05, interrupted=True)
    )
    await _until(lambda: causeur.ended == [d])
    assert causeur.acks[-1]["played_samples"] == 1200 and causeur.acks[-1]["interrupted"]
    assert causeur.violations == []

    # cut off by something other than Causeur: Causeur is asked to cut it too
    d = await causeur.say("Another")
    await _until(lambda: sink.calls.count(("flush", 0)) == 2)
    output.emit("playback_started", None)
    output.emit(
        "playback_finished", PlaybackFinishedEvent(playback_position=0.02, interrupted=True)
    )
    await _until(lambda: causeur.ended == [1, d])
    assert causeur.cancelled == [100 + d] and causeur.violations == []

    # Causeur sent all of it, and the avatar is still saying it when the user
    # speaks over it: the commonest barge-in
    d = await causeur.say("A third")
    await _until(lambda: sink.calls.count(("flush", 0)) == 3)
    output.emit("playback_started", None)
    clears = sink.calls.count(("clear", 0))
    await causeur.clear(d)
    await _until(lambda: sink.calls.count(("clear", 0)) == clears + 1)
    assert sink.calls.count(("flush", 0)) == 3  # ended already: only cleared
    output.emit(
        "playback_finished", PlaybackFinishedEvent(playback_position=0.04, interrupted=True)
    )
    await _until(lambda: causeur.ended == [1, 2, d])
    assert causeur.acks[-1]["played_samples"] == 960 and causeur.acks[-1]["interrupted"]
    assert causeur.violations == []
    await _close_speech(model, session, avatar, fake)


async def test_a_server_that_does_not_take_playback_control_runs_as_before(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("WARNING"):
        model, session, avatar, _, agent_session, causeur, _, _ = await _speech_avatar(
            fake, monkeypatch, directs=False
        )
        await _until(lambda: "did not take playback control" in caplog.text)
    assert not session.duplex_session.directing
    assert agent_session.output.audio is avatar._audio_output  # the model's audio lip-syncs
    # the agent's events go to a render-only session, as without a link
    fake.script("POST", SPEECH, 201, _render_reserved("spch_1", "t"))
    avatar.gesture("nods")
    await _until(lambda: any(c.json.get("mode") == "render" for c in fake.calls("POST", SPEECH)))
    fake.script("POST", f"{SPEECH}/spch_1/end", 200, {})
    await _close_speech(model, session, avatar, fake)


async def test_a_dropped_linked_session_goes_on_linked_and_is_told_the_emotion_first(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    model, session, avatar, _, _, causeur, sink, _ = await _speech_avatar(fake, monkeypatch)
    duplex = session.duplex_session
    await _until(lambda: duplex.directing)
    avatar.set_emotion("warm")
    await _until(lambda: causeur.events)
    await causeur.say("Cut")
    await _until(lambda: ("flush", 0) in sink.calls)
    avatar._audio_output.emit("playback_started", None)
    fake.script("POST", SPEECH, 201, {**_reserved("spch_t", "t2"), "avatarSessionId": SESSION_ID})
    fake.script("POST", f"{SPEECH}/spch_s/end", 200, {})
    await causeur.ws.close()  # dropped mid-reply
    await _until(lambda: len(causeur.starts) == 2 and len(causeur.events) == 2)
    assert ("clear", 0) in sink.calls  # what the lost session was playing stops
    acks = [e for e in fake.ws_by_socket[1] if e["type"] == "causeur.playback.ack"]
    assert acks == []  # nothing of the lost session's playback reaches the next
    assert causeur.events[-1] == {"type": AVATAR_EVENT, "emotion": "warm"}
    second = fake.calls("POST", SPEECH)[1].json
    assert second["mode"] == "speech" and second["avatarSessionId"] == SESSION_ID
    assert causeur.starts[1]["playback_control"] == "playback-v2"
    fake.script("POST", f"{SPEECH}/spch_t/end", 200, {})
    await _close_speech(model, session, avatar, fake)


async def test_the_model_goes_on_unlinked_once_the_avatar_is_closed(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    model, session, avatar, _, _, causeur, _, _ = await _speech_avatar(fake, monkeypatch)
    await _until(lambda: session.duplex_session.directing)
    fake.script("POST", f"{SPEECH}/spch_s/end", 200, {})
    fake.script("POST", END, 200, {})
    fake.script("POST", SPEECH, 201, _reserved("spch_u", "t3"))
    await avatar.aclose()
    await _until(lambda: len(causeur.starts) == 2)
    unlinked = fake.calls("POST", SPEECH)[1].json
    assert "mode" not in unlinked and "avatarSessionId" not in unlinked
    assert "playback_control" not in causeur.starts[1]
    await _until(lambda: not session.duplex_session.directing)
    fake.script("POST", f"{SPEECH}/spch_u/end", 200, {})
    await session.aclose()
    await model.aclose()


async def test_an_avatar_started_after_the_model_links_its_next_speech_session(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    causeur = SpeechCauseur(fake)
    model = atmee.realtime.RealtimeModel(avatar_id=AVATAR_ID, http_session=fake.session)
    fake.script("POST", SPEECH, 201, _reserved("spch_u", "t1"))
    session = model.session()
    await session._update_session(instructions="Be brief.")  # type: ignore[attr-defined]
    await _until(lambda: causeur.ws is not None)
    assert "playback_control" not in causeur.starts[0]  # no avatar yet

    fake.script("POST", f"{SPEECH}/spch_u/end", 200, {})
    fake.script("POST", SPEECH, 201, {**_reserved("spch_s", "t2"), "avatarSessionId": SESSION_ID})
    avatar, _, agent_session = await _face_avatar(fake, monkeypatch)
    fake.ws_started = False
    agent_session.llm = model  # type: ignore[attr-defined]
    avatar._find_voice(agent_session)  # as at the agent's handoff
    await _until(lambda: len(causeur.starts) == 2)
    assert fake.calls("POST", SPEECH)[1].json["avatarSessionId"] == SESSION_ID
    assert causeur.starts[1]["playback_control"] == "playback-v2"
    await _until(lambda: session.duplex_session.directing)
    await _close_speech(model, session, avatar, fake)


async def test_the_users_words_come_as_whole_messages(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    model, session, avatar, _, _, causeur, _, _ = await _speech_avatar(fake, monkeypatch)
    assert causeur.starts[0]["input_transcript"] == "causeur.input_transcript.v1"
    duplex = session.duplex_session
    heard: list[Any] = []
    duplex.on("input_audio_transcription_completed", heard.append)
    for text, final in [("What should", False), ("What should I cook", False)]:
        await causeur.ws.send_json(
            {"type": "causeur.input_transcript", "text": text, "final": final}
        )
    await causeur.ws.send_json(
        {"type": "causeur.input_transcript", "text": "What should I cook tonight?", "final": True}
    )
    await _until(lambda: len(heard) == 3)
    # one message, its words replaced as they grow, over when the server says
    assert len({h.item_id for h in heard}) == 1
    assert [h.is_final for h in heard] == [False, False, True]
    messages = [m for m in duplex._history.items if getattr(m, "role", None) == "user"]
    assert [m.text_content for m in messages] == ["What should I cook tonight?"]
    await causeur.ws.send_json(
        {"type": "causeur.input_transcript", "text": "Thanks", "final": True}
    )
    await _until(lambda: len(heard) == 4)
    assert heard[3].item_id != heard[0].item_id  # the next message is one of its own
    await _close_speech(model, session, avatar, fake)


async def test_the_app_directs_the_conversation_live(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    model, session, avatar, _, _, causeur, _, _ = await _speech_avatar(
        fake, monkeypatch, directs=False
    )
    duplex = session.duplex_session
    await _until(lambda: duplex._session_started_fut.done())
    adapter = avatar._model
    with caplog.at_level("WARNING"):
        adapter.set_directive("Find out what they study.")
    assert "does not take this control" in caplog.text  # an older server is sent none

    duplex._extensions = frozenset({"causeur.directive.set", "causeur.emotion.set"})
    adapter.set_directive("Suggest a club.")
    adapter.set_emotion("happy")  # no face to write: the replies' feeling
    adapter.add_note("They just opened the clubs page.")
    adapter.mute()
    adapter.mute(False)
    with pytest.raises(ValueError):
        adapter.set_emotion("grumpy")
    kinds = [
        "causeur.directive.set",
        "causeur.emotion.set",
        "session.thinking.append",
        "session.input_audio.mute",
        "session.input_audio.unmute",
    ]
    await _until(lambda: [e["type"] for e in fake.ws_received if e["type"] in kinds] == kinds)
    sent = {e["type"]: e for e in fake.ws_received}
    assert sent["causeur.directive.set"]["directive"] == "Suggest a club."
    assert sent["causeur.emotion.set"]["emotion"] == "happy"

    # a later speech session is told the emotion again (causeur.emotion.set)
    causeur.extensions = ["causeur.directive.set", "causeur.emotion.set"]
    fake.script("POST", SPEECH, 201, {**_reserved("spch_e", "t2"), "avatarSessionId": SESSION_ID})
    fake.script("POST", f"{SPEECH}/spch_s/end", 200, {})
    await causeur.ws.close()
    await _until(lambda: len(causeur.starts) == 2)
    emotions = [e for e in fake.ws_by_socket[1] if e.get("type") == "causeur.emotion.set"]
    assert emotions and emotions[0]["emotion"] == "happy"
    fake.script("POST", f"{SPEECH}/spch_e/end", 200, {})
    await _close_speech(model, session, avatar, fake)


async def test_commentary_refused_while_someone_has_the_floor_is_sent_again(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(atmee.realtime, "_COMMENTARY_RETRY_S", 0.01)
    model, session, avatar, _, _, causeur, _, _ = await _speech_avatar(fake, monkeypatch)
    asked: list[dict[str, Any]] = []
    handle = causeur.handle

    async def busy_once(ws: Any, event: dict[str, Any]) -> None:
        if event.get("type") != "session.commentary.append":
            await handle(ws, event)
            return
        asked.append(event)
        if len(asked) == 1:
            error = {"message": "Append commentary between turns", "client_event_id": ""}
            error["client_event_id"] = event["event_id"]
            await ws.send_json({"type": "error", "error": error})
        else:
            await ws.send_json(
                {"type": "session.commentary.appended", "client_event_id": event["event_id"]}
            )

    fake.on_ws = busy_once
    duplex = session.duplex_session
    await _until(lambda: duplex._session_started_fut.done())
    duplex._generate_reply(instructions="Tell them about the weather.")
    await _until(lambda: len(asked) == 2)
    assert asked[0]["content"] == asked[1]["content"]
    await _until(lambda: duplex._commentary == {})
    await _close_speech(model, session, avatar, fake)


async def test_a_linked_speech_session_waits_for_the_renderer(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    joined = asyncio.Event()

    async def ready(self: Any) -> None:
        await joined.wait()

    causeur = SpeechCauseur(fake)
    model = atmee.realtime.RealtimeModel(avatar_id=AVATAR_ID, http_session=fake.session)
    avatar, _, agent_session = await _face_avatar(fake, monkeypatch)
    monkeypatch.setattr(_AvatarAudioOutput, "wait_ready", ready)
    fake.ws_started = False
    agent_session.llm = model  # type: ignore[attr-defined]
    avatar._find_voice(agent_session)
    fake.script("POST", SPEECH, 201, {**_reserved("spch_s", "t"), "avatarSessionId": SESSION_ID})
    session = model.session()
    await session._update_session(instructions="Be brief.")  # type: ignore[attr-defined]
    await asyncio.sleep(0.05)
    assert causeur.ws is None  # its greeting would play to no one
    joined.set()
    await _until(lambda: causeur.ws is not None)
    await _close_speech(model, session, avatar, fake)


@pytest.mark.usefixtures("no_replacement")
async def test_a_renderer_that_never_starts_the_reply_is_taken_as_lost(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    from livekit.plugins.atmee import _face

    monkeypatch.setattr(_face, "STALL_TIMEOUT", 0.01)
    model, session, avatar, _, _, causeur, _, _ = await _speech_avatar(fake, monkeypatch)
    await _until(lambda: session.duplex_session.directing)
    lost: list[Any] = []
    avatar.on("avatar_lost", lost.append)
    fake.script("POST", END, 200, {})
    await causeur.say("Hello there.")  # handed on whole; the renderer never says it started
    await _until(lambda: lost)
    await _close_speech(model, session, avatar, fake)


async def test_a_renderer_replaced_while_the_model_directs_the_face(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    model, session, avatar, room, agent_session, causeur, _, _ = await _speech_avatar(
        fake, monkeypatch
    )
    duplex = session.duplex_session
    await _until(lambda: duplex.directing)
    room.emit("participant_connected", _renderer("PA_1"))

    # it takes over the seal chain: the speech session goes on, playing on it
    replaced: list[Any] = []
    avatar.on("avatar_replaced", replaced.append)
    fake.script("POST", END, 200, {})
    fake.script("POST", START, 202, STARTED2)
    room.emit("participant_disconnected", _renderer("PA_1"))
    await _until(lambda: replaced)
    assert len(fake.calls("POST", SPEECH)) == 1
    assert duplex.player.sink is avatar._audio_output
    assert agent_session.output.audio is avatar._silent
    assert not agent_session.output.audio_enabled

    # one with a key of its own: the next speech session is linked to it
    room.emit("participant_connected", _renderer("PA_2"))
    fake.script("POST", END2, 200, {})
    fake.script("POST", START, 422, {"error": "replaces_other_avatar", "message": "another avatar"})
    fake.script("POST", START, 202, {**STARTED2, "sessionId": "sess_3"})
    fake.script("POST", f"{SPEECH}/spch_s/end", 200, {})
    fake.script("POST", SPEECH, 201, {**_reserved("spch_t", "t2"), "avatarSessionId": "sess_3"})
    room.emit("participant_disconnected", _renderer("PA_2"))
    await _until(lambda: len(replaced) == 2)
    await _until(lambda: len(causeur.starts) == 2)
    assert fake.calls("POST", SPEECH)[1].json["avatarSessionId"] == "sess_3"
    await _until(lambda: duplex.directing)
    fake.script("POST", "/v1/avatar_sessions/sess_3/end", 200, {})
    fake.script("POST", f"{SPEECH}/spch_t/end", 200, {})
    await session.aclose()
    await avatar.aclose()
    await model.aclose()


async def test_prewarm_opens_the_text_session_before_the_first_reply(fake: FakeAtmee) -> None:
    causeur = TextCauseur(fake)
    fake.script("POST", SPEECH, 201, _text_reserved("spch_t", "t"))
    voice = atmee.TTS(avatar_id=AVATAR_ID, http_session=fake.session)
    voice.prewarm()  # as the agent session starts
    voice.prewarm()  # asked again: the same session
    await _until(lambda: voice._text is not None and voice._text._connection.connected)
    assert len(fake.calls("POST", SPEECH)) == 1
    audio, _ = await _speak(voice, "Hello there.")
    assert audio and len(fake.calls("POST", SPEECH)) == 1  # the reply used it
    assert causeur.violations == []
    fake.script("POST", f"{SPEECH}/spch_t/end", 200, {})
    await voice.aclose()


async def test_a_prewarm_that_cannot_reserve_leaves_the_first_reply_to_try(
    fake: FakeAtmee,
) -> None:
    causeur = TextCauseur(fake)
    fake.script("POST", SPEECH, 403, {"code": "forbidden", "message": "no"})
    voice = atmee.TTS(avatar_id=AVATAR_ID, http_session=fake.session)
    voice.prewarm()  # never raises
    await _until(lambda: voice._text is not None and voice._text.stopped)
    fake.script("POST", SPEECH, 201, _text_reserved("spch_t", "t"))
    audio, _ = await _speak(voice, "Hello there.")  # a new session, for the reply
    assert audio and len(fake.calls("POST", SPEECH)) == 2
    assert causeur.violations == []
    fake.script("POST", f"{SPEECH}/spch_t/end", 200, {})
    await voice.aclose()


async def test_a_face_that_comes_while_the_prewarm_reserves_is_linked(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the agent session started first: its prewarm reserves, unlinked, as the
    # avatar comes; the session it gets is dropped for one linked to the face
    async def ready(self: Any) -> None:
        return None

    monkeypatch.setattr(_AvatarAudioOutput, "wait_ready", ready)
    causeur = TextCauseur(fake)
    voice = atmee.TTS(avatar_id=AVATAR_ID, http_session=fake.session)
    fake.script("POST", SPEECH, 201, _text_reserved("spch_a", "a"), delay=0.3)
    fake.script("POST", SPEECH, 201, _text_reserved("spch_t", "t", link=SESSION_ID))
    fake.script("POST", f"{SPEECH}/spch_a/end", 200, {})
    fake.script("POST", START, 202, STARTED)
    voice.prewarm()
    await _until(lambda: len(fake.calls("POST", SPEECH)) == 1)
    room, agent_session = RpcRoom(), FakeAgentSession()
    agent_session.tts = voice  # type: ignore[attr-defined]
    avatar = _avatar(http_session=fake.session)
    await avatar.start(agent_session, room)  # type: ignore[arg-type]
    assert avatar._voice is voice and len(fake.calls("POST", SPEECH)) == 1  # still reserving
    await _until(
        lambda: (
            voice._text is not None
            and voice._text._connection.connected
            and voice._text._connection.speech_session_id == "spch_t"
        )
    )
    reserved = fake.calls("POST", SPEECH)
    assert "avatarSessionId" not in reserved[0].json
    assert reserved[1].json["avatarSessionId"] == SESSION_ID
    assert len(fake.calls("POST", f"{SPEECH}/spch_a/end")) == 1
    # the session dropped while reserved was never connected to
    assert len([c for c in fake.requests if c.path == "/ws"]) == 1
    audio, _ = await _speak(voice, "Hello there.")
    assert audio and len(reserved) == 2
    assert causeur.violations == []
    fake.script("POST", END, 200, {})
    fake.script("POST", f"{SPEECH}/spch_t/end", 200, {})
    await avatar.aclose()
    await voice.aclose()
