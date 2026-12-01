"""Unit tests for the Atmee avatar plugin: the ``AtmeeAPI`` client against a local
scripted Atmee API, and the ``AvatarSession`` lifecycle in a faked LiveKit room."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import re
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

import livekit.plugins.atmee._face as atmee_face
import livekit.plugins.atmee.api as atmee_api
import livekit.plugins.atmee.avatar as atmee_avatar
import livekit.plugins.atmee.tts as atmee_tts
from livekit import api as lk_api, rtc
from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    Plugin,
    llm,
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


class FakeCauseur:
    """Speech sessions' WebSockets: each connection is started, records what
    the plugin sends, and lets the test send it events."""

    def __init__(self) -> None:
        self.connections: list[SimpleNamespace] = []
        # answers the plugin's events, as a speech server of some mode does
        self.respond: Any = None

    async def handle(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(protocols=("atmee-live",))
        await ws.prepare(request)
        conn = SimpleNamespace(ws=ws, received=[], headers=dict(request.headers))
        self.connections.append(conn)
        async for message in ws:
            event = json.loads(message.data)
            conn.received.append(event)
            if event["type"] == "session.start":
                await ws.send_json({"type": "session.started", "session": {}})
            elif event["type"] == "session.close":
                await ws.send_json({"type": "session.closed", "reason": "close_requested"})
                await ws.close()
            elif self.respond is not None:
                await self.respond(conn, event)
        return ws

    def sent(self, n: int = -1, kind: str | None = None) -> list[dict[str, Any]]:
        events = self.connections[n].received if self.connections else []
        return [e for e in events if kind is None or e["type"] == kind]

    async def close(self, reason: str | None, n: int = -1) -> None:
        ws = self.connections[n].ws
        if reason is not None:
            await ws.send_json({"type": "session.closed", "reason": reason})
        await ws.close()


class FakeAtmee:
    """A scripted Atmee API: answers each (method, path) from a queue and records
    every request; ``session`` is an HTTP client for it."""

    def __init__(self) -> None:
        self.causeur = FakeCauseur()
        self.ws_url = ""
        self.requests: list[SimpleNamespace] = []
        self.answers: dict[tuple[str, str], deque[dict[str, Any]]] = defaultdict(deque)
        self.session: aiohttp.ClientSession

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
        if a["payload"] is not None:
            return web.json_response(a["payload"], status=a["status"], headers=a.get("headers"))
        return web.Response(status=a["status"], text=a.get("body", ""), headers=a.get("headers"))


@pytest.fixture(autouse=True)
def _fresh_engine_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    atmee_api._ENGINE_CACHE.clear()
    monkeypatch.setattr(atmee_api, "_JOIN_POLL_INTERVAL", 0.01)


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ATMEE_API_KEY", "sk_atmee_test")
    monkeypatch.setenv("LIVEKIT_URL", "wss://dev.livekit.cloud")
    monkeypatch.setenv("LIVEKIT_API_KEY", "APIdevkey")
    monkeypatch.setenv("LIVEKIT_API_SECRET", LIVEKIT_SECRET)


@pytest_asyncio.fixture
async def fake(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[FakeAtmee]:
    fa, app = FakeAtmee(), web.Application()
    app.router.add_get("/ws", fa.causeur.handle)
    app.router.add_route("*", "/{tail:.*}", fa.handle)
    async with TestServer(app) as server, aiohttp.ClientSession() as fa.session:
        monkeypatch.setenv("ATMEE_API_URL", str(server.make_url("")).rstrip("/"))
        fa.ws_url = str(server.make_url("/ws"))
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


async def test_create_avatar_refuses_what_cannot_build(
    fake: FakeAtmee, caplog: pytest.LogCaptureFixture
) -> None:
    api = AtmeeAPI(session=fake.session, conn_options=FAST)
    with pytest.raises(ValueError, match="voice"):
        await api.create_avatar("Val", b"jpeg", engine="v2")
    with pytest.raises(ValueError, match="engine"):
        await api.create_avatar("Val", b"jpeg", engine="v3")  # type: ignore[arg-type]
    assert fake.requests == []
    # avatar_version is ignored, as it always was here: a v1 avatar
    fake.script("POST", "/v1/avatars", 201, {"avatarId": AVATAR_ID, "status": "ready"})
    assert await api.create_avatar("Val", b"jpeg", avatar_version="v2") == AVATAR_ID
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
    fake.script("POST", START, 202, STARTED)
    fake.script("GET", SESSION, 200, {"status": "pending"})
    fake.script("GET", SESSION, 200, {"status": "active", "avatarJoinedAt": "2026-11-30T10:00:00Z"})
    fake.script("POST", START, 202, {"status": "initializing"})
    avatar = _avatar(
        http_session=fake.session,
        wait_for="avatar_joined",
        max_duration_seconds=600,
        avatar_participant_identity="val",
    )
    await avatar.start(FakeAgentSession(), FakeRoom())  # type: ignore[arg-type]
    call = fake.calls("POST", START)[0]
    # acknowledged first, then read until the avatar is in: a request held
    # open for a cold v2 avatar would outlast the proxies on the way
    assert call.query == {} and call.json["maxDurationSeconds"] == 600
    assert len(fake.calls("GET", SESSION)) == 2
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

SESSION2 = f"/v1/avatar_sessions/{SESSION_ID2}"
END2 = f"{SESSION2}/end"
STARTED2 = {**STARTED, "sessionId": SESSION_ID2}
JOINED = {"status": "active", "avatarJoinedAt": "2026-11-30T10:00:00Z"}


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
    fake.script("GET", SESSION2, 200, JOINED)
    room.emit("participant_disconnected", _renderer("PA_1"))
    await _until(lambda: events["avatar_replaced"])

    # the dead render is ended first, then a new one is asked for, in the room
    # before the agent's voice moves to it, within what is left of the ceiling
    assert _paths(fake) == [("POST", START), ("POST", END), ("POST", START)]
    again = fake.calls("POST", START)[1]
    assert again.json["replacesSessionId"] == SESSION_ID  # its sealed prompts carry over
    assert fake.calls("GET", SESSION2)  # in the room before the voice moves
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
    fake.script("GET", SESSION2, 200, JOINED)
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
    fake.script("GET", SESSION2, 200, JOINED)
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
    fake.script("GET", SESSION2, 200, JOINED)
    fake.script("POST", END2, 200, {})
    room.emit("participant_disconnected", _renderer("PA_1"))
    await _until(lambda: fake.calls("POST", START)[1:])
    await asyncio.wait_for(avatar.aclose(), timeout=0.15)  # never waits for the request
    await _until(lambda: fake.calls("POST", END2))  # the render it opened is ended
    await _until(lambda: avatar._api._session is None)
    assert not events["avatar_replaced"]


async def test_a_start_whose_avatar_never_joins_ends_it_and_raises(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        atmee_api, "_START_TOTAL_TIMEOUT", {g: {"avatar_joined": 0.1} for g in ("v1", "v2")}
    )
    fake.script("POST", START, 202, STARTED, times=2)
    fake.script("GET", SESSION, 200, {"status": "pending"}, times=100)
    fake.script("POST", END, 200, {}, times=2)
    api = AtmeeAPI(session=fake.session, conn_options=FAST)
    with pytest.raises(AtmeeException) as exc:
        await _start(api, wait_for="avatar_joined")
    assert exc.value.code == "avatar_join_timeout" and len(fake.calls("POST", END)) == 1

    # one that fails before its avatar joins is ended the same way
    fake.answers[("GET", SESSION)].clear()
    fake.script("GET", SESSION, 200, {"status": "failed", "failureCode": "AVATAR_DID_NOT_JOIN"})
    with pytest.raises(AtmeeException) as exc:
        await _start(api, wait_for="avatar_joined")
    assert exc.value.code == "avatar_did_not_join" and len(fake.calls("POST", END)) == 2


# --- the face: render-only events and sealed prompts ---------------------------------

SPEECH = "/v1/speech_sessions"


def _speech(fake: FakeAtmee, n: int = 1) -> None:
    """Script ``n`` speech-session reservations, each to the fake Causeur."""
    for i in range(n):
        fake.script(
            "POST",
            SPEECH,
            201,
            {
                "sessionId": f"speech-{len(fake.calls('POST', SPEECH)) + i + 1}",
                "url": fake.ws_url,
                "token": "one-connection-token",
                "actualDurationSeconds": 600,
                "mode": "render",
                "avatarSessionId": SESSION_ID,
            },
        )


class RpcRoom(FakeRoom):
    """A room whose renderer answers RPCs: each call is recorded."""

    def __init__(self, answer: Any = None) -> None:
        super().__init__()
        self.calls: list[tuple[str, Any]] = []
        self.answer = answer
        self.remote_participants = {"atmee-avatar-agent": _renderer("PA_1")}
        room = self

        class Local:
            identity = "my-agent"

            async def perform_rpc(
                self,
                *,
                destination_identity: str,
                method: str,
                payload: str,
                response_timeout: float,
            ) -> str:
                room.calls.append((method, json.loads(payload)))
                if isinstance(room.answer, Exception):
                    raise room.answer
                return json.dumps({"accepted": True})

        self.local_participant = Local()  # type: ignore[assignment]


def _blob(mode: str, seq: int, session: int = 1) -> dict[str, Any]:
    return {
        "v": 1,
        "keyId": "0123456789abcdef",
        "mode": mode,
        "session": session,
        "seq": seq,
        "nonce": "n",
        "ct": f"c{seq}",
    }


async def test_events_open_a_render_session_on_first_use(fake: FakeAtmee) -> None:
    fake.script("POST", START, 202, STARTED)
    avatar = _avatar(http_session=fake.session)
    avatar.set_emotion("amused")  # before the start: sent once it has started
    _speech(fake)
    await avatar.start(FakeAgentSession(), RpcRoom())  # type: ignore[arg-type]
    await _until(lambda: fake.causeur.sent(kind="causeur.avatar.event"))
    reserved = fake.calls("POST", SPEECH)[0].json
    assert reserved["mode"] == "render" and reserved["avatarSessionId"] == SESSION_ID
    assert reserved["avatarId"] == AVATAR_ID and reserved["maxDurationSeconds"] >= 60
    conn = fake.causeur.connections[0]
    assert conn.headers["Authorization"] == "Bearer one-connection-token"  # never the API key
    assert conn.received[0] == {"type": "session.start", "session": {"model": "causeur"}}
    avatar.gesture("waves  hello", seconds=3)
    await _until(lambda: len(fake.causeur.sent(kind="causeur.avatar.event")) >= 3)
    events = fake.causeur.sent(kind="causeur.avatar.event")
    assert {"type": "causeur.avatar.event", "emotion": "amused"} in events
    assert events[-1] == {"type": "causeur.avatar.event", "gesture": "waves hello", "seconds": 3}
    for bad in (
        lambda: avatar.set_emotion("ecstatic"),
        lambda: avatar.gesture(" "),
        lambda: avatar.gesture("nods", seconds=25),
    ):
        with pytest.raises(ValueError):
            bad()
    fake.script("POST", f"{SPEECH}/speech-1/end", 200, {})
    fake.script("POST", END, 200, {})
    await avatar.aclose()
    assert fake.calls("POST", f"{SPEECH}/speech-1/end")  # free, but ended at once
    avatar.set_emotion("sad")  # after close: nothing
    await asyncio.sleep(0.02)
    assert len(fake.calls("POST", SPEECH)) == 1


async def test_without_events_no_speech_session_is_opened(fake: FakeAtmee) -> None:
    fake.script("POST", START, 202, STARTED)
    fake.script("POST", END, 200, {})
    avatar = _avatar(http_session=fake.session)
    await avatar.start(FakeAgentSession(), RpcRoom())  # type: ignore[arg-type]
    await avatar.aclose()
    assert not fake.calls("POST", SPEECH)


async def test_sealed_prompts_are_relayed_in_order_and_replayed_to_a_replacement() -> None:
    room = RpcRoom()
    relay = atmee_face.PromptRelay(room, "atmee-avatar-agent")  # type: ignore[arg-type]
    for blob in (_blob("talking", 1), _blob("listening", 2), _blob("talking", 3)):
        relay.prompt(blob)
    await _until(lambda: len(room.calls) == 3)
    assert [(m, b["seq"]) for m, b in room.calls] == [
        ("avatar.set_sealed_prompt", 1),
        ("avatar.set_sealed_prompt", 2),
        ("avatar.set_sealed_prompt", 3),
    ]
    relay.replay()  # a replacement starts with no prompt: the latest of each mode
    await _until(lambda: len(room.calls) == 5)
    assert [(b["mode"], b["seq"]) for _, b in room.calls[3:]] == [("listening", 2), ("talking", 3)]
    await relay.aclose()


async def test_a_renderer_that_cannot_open_sealed_prompts_gets_no_more(
    caplog: pytest.LogCaptureFixture,
) -> None:
    room = RpcRoom(answer=rtc.RpcError(rtc.RpcError.ErrorCode.UNSUPPORTED_METHOD, "no"))
    relay = atmee_face.PromptRelay(room, "atmee-avatar-agent")  # type: ignore[arg-type]
    relay.prompt(_blob("talking", 1))
    await _until(lambda: relay.unsupported)
    relay.prompt(_blob("talking", 2))
    await asyncio.sleep(0.02)
    assert len(room.calls) == 1 and caplog.text.count("cannot open sealed prompts") == 1
    await relay.aclose()


async def test_prompts_wait_for_the_renderer_to_join() -> None:
    room = RpcRoom()
    room.remote_participants = {}
    relay = atmee_face.PromptRelay(room, "atmee-avatar-agent")  # type: ignore[arg-type]
    relay.prompt(_blob("talking", 1))
    await asyncio.sleep(0.02)
    assert not room.calls
    room.remote_participants = {"atmee-avatar-agent": _renderer("PA_1")}
    room.emit("participant_connected", _renderer("PA_1"))
    await _until(lambda: room.calls)
    await relay.aclose()


async def test_prompts_from_causeur_reach_the_renderer_and_playback_reaches_causeur(
    fake: FakeAtmee,
) -> None:
    fake.script("POST", START, 202, STARTED)
    room = RpcRoom()
    avatar = _avatar(http_session=fake.session)
    _speech(fake)
    await avatar.start(FakeAgentSession(), room)  # type: ignore[arg-type]
    avatar.set_emotion("warm")
    await _until(lambda: fake.causeur.sent(kind="causeur.avatar.event"))
    await fake.causeur.connections[0].ws.send_json(
        {"type": "causeur.avatar.prompt", "blob": _blob("talking", 1)}
    )
    await _until(lambda: room.calls)
    assert room.calls[0] == ("avatar.set_sealed_prompt", _blob("talking", 1))
    # the renderer's receipts for the agent's audio, as playback-v2
    output = avatar._audio_output
    assert output is not None
    output.emit("playback_started", SimpleNamespace(created_at=0.0))
    output.emit("playback_finished", SimpleNamespace(playback_position=1.5, interrupted=True))
    await _until(lambda: len(fake.causeur.sent(kind="causeur.playback.ack")) == 2)
    started, finished = fake.causeur.sent(kind="causeur.playback.ack")
    assert started == {
        "type": "causeur.playback.ack",
        "status": "started",
        "delivery_id": 1,
        "playback_id": "agent-1",
        "start_sample": 0,
    }
    assert finished["status"] == "finished" and finished["played_samples"] == 36000
    assert finished["interrupted"] is True and finished["position_source"] == "renderer_reported"
    fake.script("POST", f"{SPEECH}/speech-1/end", 200, {})
    fake.script("POST", END, 200, {})
    await avatar.aclose()


async def test_the_render_session_is_renewed_and_retried_within_limits(
    fake: FakeAtmee, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake.script("POST", START, 202, STARTED)
    fake.script("POST", f"{SPEECH}/speech-1/end", 200, {}, times=10)
    avatar = _avatar(http_session=fake.session)
    _speech(fake, 6)
    await avatar.start(FakeAgentSession(), RpcRoom())  # type: ignore[arg-type]
    avatar.set_emotion("curious")
    await _until(lambda: fake.causeur.sent(kind="causeur.avatar.event"))
    # it ran its length: the next one at once, the emotion held sent first
    await fake.causeur.close("expired")
    await _until(
        lambda: (
            len(fake.causeur.connections) == 2 and fake.causeur.sent(kind="causeur.avatar.event")
        )
    )
    assert fake.causeur.sent(kind="causeur.avatar.event")[0]["emotion"] == "curious"
    # drops and the server's trouble: at most 3 in 10 minutes, then it stops
    for reason in ("server_error", None, "drained", "server_error"):
        n = len(fake.causeur.connections)
        await fake.causeur.close(reason)
        await asyncio.sleep(0.05)
        if n < 5:
            await _until(lambda n=n: len(fake.causeur.connections) == n + 1)
    await asyncio.sleep(0.05)
    assert len(fake.calls("POST", SPEECH)) == 5  # the first, the renewal, 3 retries
    fake.script("POST", END, 200, {})
    await avatar.aclose()


async def test_a_final_end_stops_the_render_session(fake: FakeAtmee) -> None:
    fake.script("POST", START, 202, STARTED)
    fake.script("POST", f"{SPEECH}/speech-1/end", 200, {}, times=3)
    avatar = _avatar(http_session=fake.session)
    _speech(fake, 2)
    await avatar.start(FakeAgentSession(), RpcRoom())  # type: ignore[arg-type]
    avatar.set_emotion("calm")
    await _until(lambda: fake.causeur.sent(kind="causeur.avatar.event"))
    await fake.causeur.close("balance_exhausted")
    await asyncio.sleep(0.05)
    assert len(fake.calls("POST", SPEECH)) == 1
    fake.script("POST", END, 200, {})
    await avatar.aclose()


# --- text mode: atmee.TTS ---------------------------------------------------------------


class TextCauseur:
    """A text-mode speech server: voices each reply once it is done, 0.1 s of
    audio a word, with the words' timings; a cancel clears its delivery."""

    def __init__(self, *, hold: bool = False) -> None:
        self.texts: dict[str, str] = {}
        self.hold = hold  # deliveries stay open until released
        self.deliveries: dict[str, int] = {}
        self.next_delivery = 1

    async def __call__(self, conn: SimpleNamespace, event: dict[str, Any]) -> None:
        ws, kind = conn.ws, event["type"]
        if kind == "causeur.text.delta":
            self.texts[event["reply_id"]] = self.texts.get(event["reply_id"], "") + event["delta"]
        elif kind == "causeur.text.done":
            reply_id = event["reply_id"]
            said = re.sub(r"<[^>]*>|\[[^\]]*\]", "", self.texts.get(reply_id, ""))
            words = said.split()
            if not words:
                await ws.send_json(
                    {"type": "causeur.playback.transcript_end", "reply_id": reply_id}
                )
                return
            delivery = self.next_delivery
            self.next_delivery += 1
            self.deliveries[reply_id] = delivery
            samples = 2400 * len(words)
            await ws.send_json(
                {
                    "type": "causeur.playback.start",
                    "delivery_id": delivery,
                    "playback_id": f"p{delivery}",
                    "start_sample": 0,
                    "sample_rate": 24000,
                    "reply_id": reply_id,
                }
            )
            await ws.send_json(
                {
                    "type": "causeur.text.words",
                    "reply_id": reply_id,
                    "playback_id": f"p{delivery}",
                    "words": [
                        {"text": w + " ", "start_sample": 2400 * i, "end_sample": 2400 * (i + 1)}
                        for i, w in enumerate(words)
                    ],
                }
            )
            await ws.send_json(
                {
                    "type": "causeur.playback.audio",
                    "delivery_id": delivery,
                    "offset_samples": 0,
                    "chunk_samples": samples,
                    "delta": base64.b64encode(bytes(2 * samples)).decode(),
                }
            )
            if not self.hold:
                await ws.send_json({"type": "causeur.playback.end", "delivery_id": delivery})
                await ws.send_json(
                    {"type": "causeur.playback.transcript_end", "reply_id": reply_id}
                )
        elif kind == "playback.cancel":
            delivery = self.deliveries.get(event["reply_id"])
            if delivery is not None:
                await ws.send_json({"type": "causeur.playback.clear", "delivery_id": delivery})
        elif (
            kind == "causeur.playback.ack"
            and event["status"] == "finished"
            and event.get("interrupted")
        ):
            reply_id = next(r for r, d in self.deliveries.items() if d == event["delivery_id"])
            await ws.send_json({"type": "causeur.playback.transcript_end", "reply_id": reply_id})


def _text_speech(fake: FakeAtmee, n: int = 1, linked: str | None = None) -> None:
    for i in range(n):
        fake.script(
            "POST",
            SPEECH,
            201,
            {
                "sessionId": f"text-{i + 1}",
                "url": fake.ws_url,
                "token": "t",
                "actualDurationSeconds": 600,
                "mode": "text",
                **({"avatarSessionId": linked} if linked else {}),
            },
        )


async def _voice(tts: atmee.TTS, text: str) -> tuple[int, list[str], list[float]]:
    """Stream ``text`` as one reply: samples heard, timed words, their ends."""
    stream = tts.stream()
    stream.push_text(text)
    stream.end_input()
    samples, words, ends = 0, [], []
    async with stream:
        async for ev in stream:
            samples += ev.frame.samples_per_channel
            for timed in ev.frame.userdata.get("lk.timed_transcripts", []):
                words.append(str(timed))
                ends.append(timed.end_time)
    return samples, words, ends


async def test_text_mode_voices_the_agents_text(fake: FakeAtmee) -> None:
    fake.causeur.respond = TextCauseur()
    _text_speech(fake)
    tts = atmee.TTS(avatar_id=AVATAR_ID, http_session=fake.session)
    assert (tts.sample_rate, tts.capabilities.aligned_transcript) == (24000, True)
    samples, words, ends = await _voice(tts, "Hello <emotion:amused>there, [laughs] friend.")
    # the audio in the avatar's voice, and what was said, timed and without tags
    assert samples == 3 * 2400
    assert "".join(words) == "Hello there, friend. " and ends == pytest.approx([0.1, 0.2, 0.3])
    reserved = fake.calls("POST", SPEECH)[0].json
    assert reserved == {"avatarId": AVATAR_ID, "mode": "text"}  # no face: not linked
    sent = fake.causeur.sent()
    assert sent[0]["session"] == {"model": "causeur", "playback_control": "playback-v2"}
    reply_ids = {e["reply_id"] for e in sent if e["type"].startswith("causeur.text.")}
    assert len(reply_ids) == 1
    assert "".join(e["delta"] for e in sent if e["type"] == "causeur.text.delta") == (
        "Hello <emotion:amused>there, [laughs] friend."
    )
    # with nothing that reports playback, it acknowledges its own deliveries
    acks = [e for e in sent if e["type"] == "causeur.playback.ack"]
    await _until(lambda: len(fake.causeur.sent(kind="causeur.playback.ack")) == 2)
    acks = fake.causeur.sent(kind="causeur.playback.ack")
    assert [a["status"] for a in acks] == ["started", "finished"]
    assert acks[1]["played_samples"] == 3 * 2400 and acks[1]["interrupted"] is False
    # one speech session serves every reply
    samples, words, _ = await _voice(tts, "Again.")
    assert samples == 2400 and len(fake.calls("POST", SPEECH)) == 1
    fake.script("POST", f"{SPEECH}/text-1/end", 200, {})
    await tts.aclose()
    assert fake.calls("POST", f"{SPEECH}/text-1/end")


async def test_a_reply_with_no_words_ends_without_audio(fake: FakeAtmee) -> None:
    fake.causeur.respond = TextCauseur()
    _text_speech(fake)
    tts = atmee.TTS(avatar_id=AVATAR_ID, http_session=fake.session)
    # nothing said: 10 ms of silence, so LiveKit takes it for a reply, not a failure
    assert (await _voice(tts, "<gesture:waves:3>"))[0] == 240
    fake.script("POST", f"{SPEECH}/text-1/end", 200, {})
    await tts.aclose()


async def test_a_cut_reply_is_cancelled_and_its_clear_answered(fake: FakeAtmee) -> None:
    fake.causeur.respond = TextCauseur(hold=True)
    _text_speech(fake)
    tts = atmee.TTS(avatar_id=AVATAR_ID, http_session=fake.session)
    stream = tts.stream()
    stream.push_text("A long reply the agent cuts off.")
    stream.end_input()
    async for _ in stream:
        break  # the first audio plays; then the user cuts in
    await stream.aclose()
    await _until(lambda: fake.causeur.sent(kind="playback.cancel"))
    await _until(
        lambda: [
            a for a in fake.causeur.sent(kind="causeur.playback.ack") if a["status"] == "finished"
        ]
    )
    finished = fake.causeur.sent(kind="causeur.playback.ack")[-1]
    assert finished["interrupted"] is True and finished["position_source"] == "renderer_reported"
    assert 0 <= finished["played_samples"] <= 7 * 2400
    fake.script("POST", f"{SPEECH}/text-1/end", 200, {})
    await tts.aclose()


async def test_words_not_yet_said_go_to_the_next_session() -> None:
    reply = atmee_tts._Reply(id="r")
    reply.text = ["Hello <emotion:amused>there, ", "[laughs] my friend."]
    reply.voiced = ["Hello ", "there, "]
    assert reply.unvoiced() == " [laughs] my friend."
    reply.voiced = []
    assert reply.unvoiced() == "Hello <emotion:amused>there, [laughs] my friend."


async def test_an_avatar_session_links_the_voice_and_plays_it(fake: FakeAtmee) -> None:
    # Started after the agent session: the voice's session is replaced once,
    # linked; the renderer's receipts are its playback state; its prompts reach
    # the renderer.
    fake.causeur.respond = TextCauseur()
    _text_speech(fake, 2, linked=SESSION_ID)
    tts = atmee.TTS(avatar_id=AVATAR_ID, http_session=fake.session)
    tts.prewarm()
    await _until(lambda: fake.causeur.connections)
    agent_session = FakeAgentSession()
    agent_session.tts = tts  # type: ignore[attr-defined]
    fake.script("POST", START, 202, STARTED)
    room = RpcRoom()
    avatar = _avatar(http_session=fake.session)
    await avatar.start(agent_session, room)  # type: ignore[arg-type]
    await _until(lambda: len(fake.causeur.connections) == 2)
    assert fake.calls("POST", SPEECH)[1].json["avatarSessionId"] == SESSION_ID
    await fake.causeur.connections[1].ws.send_json(
        {"type": "causeur.avatar.prompt", "blob": _blob("talking", 1)}
    )
    await _until(lambda: room.calls)
    assert room.calls[0][0] == "avatar.set_sealed_prompt"

    voicing = asyncio.create_task(_voice(tts, "Hi there."))
    await _until(lambda: fake.causeur.sent(kind="causeur.text.done"))
    await asyncio.sleep(0.05)
    assert not fake.causeur.sent(kind="causeur.playback.ack")  # the renderer has not played it
    output = avatar._audio_output
    assert output is not None
    output.emit("playback_started", SimpleNamespace(created_at=0.0))
    output.emit("playback_finished", SimpleNamespace(playback_position=0.2, interrupted=False))
    await voicing
    await _until(lambda: len(fake.causeur.sent(kind="causeur.playback.ack")) == 2)
    assert fake.causeur.sent(kind="causeur.playback.ack")[1]["played_samples"] == 2 * 2400
    fake.script("POST", END, 200, {})
    fake.script("POST", f"{SPEECH}/text-2/end", 200, {}, times=2)
    await avatar.aclose()
    await tts.aclose()


async def test_a_voice_of_another_avatar_is_not_linked(
    fake: FakeAtmee, caplog: pytest.LogCaptureFixture
) -> None:
    agent_session = FakeAgentSession()
    agent_session.tts = atmee.TTS(avatar_id="another-avatar", http_session=fake.session)  # type: ignore[attr-defined]
    fake.script("POST", START, 202, STARTED)
    avatar = _avatar(http_session=fake.session)
    await avatar.start(agent_session, RpcRoom())  # type: ignore[arg-type]
    assert avatar._voice is None and "another avatar's" in caplog.text
    fake.script("POST", END, 200, {})
    await avatar.aclose()


# --- speech-to-speech: atmee.realtime.RealtimeModel ---------------------------------------

REALTIME_CONN = APIConnectOptions(max_retry=5, retry_interval=0.0, timeout=5.0)


def _speech_sessions(fake: FakeAtmee, n: int, linked: str | None = None) -> None:
    for i in range(n):
        fake.script(
            "POST",
            SPEECH,
            201,
            {
                "sessionId": f"s2s-{i + 1}",
                "url": fake.ws_url,
                "token": f"token-{i + 1}",
                "actualDurationSeconds": 600,
                **({"mode": "speech", "avatarSessionId": linked} if linked else {}),
            },
        )


async def _configured(model: Any, **kwargs: Any) -> Any:
    session = model.session()
    ctx = llm.ChatContext.empty()
    ctx.add_message(role="user", content="Hi there")
    ctx.add_message(role="assistant", content="Hello! How can I help?")
    await session._update_session(instructions="Be kind.", chat_ctx=ctx, tools=[], **kwargs)
    return session


async def test_realtime_model_starts_what_a_public_session_takes(fake: FakeAtmee) -> None:
    _speech_sessions(fake, 1)
    model = atmee.realtime.RealtimeModel(
        avatar_id=AVATAR_ID,
        http_session=fake.session,
        conn_options=REALTIME_CONN,
        settings={"persona": "a guide"},
    )
    assert (model.provider, model.model) == ("atmee", "causeur")
    session = await _configured(model)
    await _until(lambda: fake.causeur.sent(kind="session.start"))
    assert fake.calls("POST", SPEECH)[0].json == {
        "avatarId": AVATAR_ID,
        "settings": {"persona": "a guide"},
    }
    assert fake.causeur.connections[0].headers["Authorization"] == "Bearer token-1"
    start = fake.causeur.sent(kind="session.start")[0]["session"]
    # no voice (the avatar's), no backend model, no triggers; the history seeds it
    assert start["model"] == "causeur"
    assert start["audio"] == {"format": {"type": "audio/pcm", "rate": 24000}}
    assert start["delegation"] == {"type": "responses"}
    assert "triggers" not in start and "playback_control" not in start
    assert start["instructions"] == "Be kind." and len(start["input"]) == 2
    await session.aclose()
    await model.aclose()


async def test_realtime_sessions_are_renewed_retried_and_stopped(fake: FakeAtmee) -> None:
    _speech_sessions(fake, 6)
    model = atmee.realtime.RealtimeModel(
        avatar_id=AVATAR_ID, http_session=fake.session, conn_options=REALTIME_CONN
    )
    session = await _configured(model)
    errors: list[Any] = []
    session.on("error", errors.append)
    await _until(lambda: fake.causeur.sent(kind="session.start"))
    # it ran its length: the next one, seeded from the conversation
    await fake.causeur.close("expired")
    await _until(
        lambda: len(fake.causeur.connections) == 2 and fake.causeur.sent(kind="session.start")
    )
    assert len(fake.causeur.sent(kind="session.start")[0]["session"]["input"]) == 2
    # dropped connections: at most 3 in 10 minutes, then it stops
    for _ in range(3):
        n = len(fake.causeur.connections)
        await fake.causeur.close(None)
        await _until(
            lambda n=n: (
                len(fake.causeur.connections) == n + 1 and fake.causeur.sent(kind="session.start")
            )
        )
    await fake.causeur.close(None)
    await _until(lambda: any(not e.recoverable for e in errors))
    assert len(fake.calls("POST", SPEECH)) == 5
    with pytest.raises(APIError):  # the engine's close reports the error that stopped it
        await session.aclose()
    await model.aclose()


async def test_a_final_end_stops_the_realtime_model(fake: FakeAtmee) -> None:
    _speech_sessions(fake, 2)
    model = atmee.realtime.RealtimeModel(
        avatar_id=AVATAR_ID, http_session=fake.session, conn_options=REALTIME_CONN
    )
    session = await _configured(model)
    errors: list[Any] = []
    session.on("error", errors.append)
    await _until(lambda: fake.causeur.sent(kind="session.start"))
    await fake.causeur.close("balance_exhausted")
    await _until(lambda: any(not e.recoverable for e in errors))
    assert len(fake.calls("POST", SPEECH)) == 1  # no new billed session
    with pytest.raises(APIError):
        await session.aclose()
    await model.aclose()


async def test_with_a_face_replies_are_paced_acknowledged_and_their_prompts_relayed(
    fake: FakeAtmee,
) -> None:
    _speech_sessions(fake, 1, linked=SESSION_ID)
    model = atmee.realtime.RealtimeModel(
        avatar_id=AVATAR_ID, http_session=fake.session, conn_options=REALTIME_CONN
    )
    prompts: list[Any] = []
    model._attach_face(SimpleNamespace(session_id=SESSION_ID, _relay_prompt=prompts.append))  # type: ignore[arg-type]
    session = await _configured(model)
    await _until(lambda: fake.causeur.sent(kind="session.start"))
    reserved = fake.calls("POST", SPEECH)[0].json
    assert reserved["mode"] == "speech" and reserved["avatarSessionId"] == SESSION_ID
    assert (
        fake.causeur.sent(kind="session.start")[0]["session"]["playback_control"] == "playback-v2"
    )
    ws = fake.causeur.connections[0].ws
    await ws.send_json({"type": "causeur.avatar.prompt", "blob": _blob("talking", 1)})
    await ws.send_json(
        {
            "type": "causeur.playback.start",
            "delivery_id": 1,
            "playback_id": "p1",
            "start_sample": 0,
            "sample_rate": 24000,
        }
    )
    await ws.send_json(
        {
            "type": "causeur.playback.audio",
            "delivery_id": 1,
            "offset_samples": 0,
            "chunk_samples": 2400,
            "delta": base64.b64encode(bytes(4800)).decode(),
        }
    )
    await ws.send_json({"type": "causeur.playback.end", "delivery_id": 1})
    heard = 0
    stream = session.audio_stream
    async with asyncio.timeout(2):
        async for audio in stream:
            heard += audio.frame.samples_per_channel
            if heard >= 2400:
                break
    assert heard == 2400 and prompts == [_blob("talking", 1)]
    await _until(lambda: len(fake.causeur.sent(kind="causeur.playback.ack")) == 2)
    started, finished = fake.causeur.sent(kind="causeur.playback.ack")
    assert (started["status"], finished["status"]) == ("started", "finished")
    assert finished["played_samples"] == 2400 and finished["interrupted"] is False
    # a cut: what was not released is dropped, and the clear answered
    await ws.send_json(
        {
            "type": "causeur.playback.start",
            "delivery_id": 2,
            "playback_id": "p2",
            "start_sample": 0,
            "sample_rate": 24000,
        }
    )
    await ws.send_json(
        {
            "type": "causeur.playback.audio",
            "delivery_id": 2,
            "offset_samples": 0,
            "chunk_samples": 24000 * 5,
            "delta": base64.b64encode(bytes(2 * 24000 * 5)).decode(),
        }
    )
    await asyncio.sleep(0.1)
    await ws.send_json({"type": "causeur.playback.clear", "delivery_id": 2})
    await _until(lambda: len(fake.causeur.sent(kind="causeur.playback.ack")) == 4)
    cut = fake.causeur.sent(kind="causeur.playback.ack")[-1]
    assert cut["interrupted"] is True and 0 < cut["played_samples"] < 24000
    await session.aclose()
    await model.aclose()


async def test_an_avatar_attached_later_relinks_the_realtime_session(fake: FakeAtmee) -> None:
    _speech_sessions(fake, 1)
    _speech_sessions(fake, 1, linked=SESSION_ID)
    model = atmee.realtime.RealtimeModel(
        avatar_id=AVATAR_ID, http_session=fake.session, conn_options=REALTIME_CONN
    )
    session = await _configured(model)
    await _until(lambda: fake.causeur.sent(kind="session.start"))
    model._attach_face(SimpleNamespace(session_id=SESSION_ID, _relay_prompt=lambda b: None))  # type: ignore[arg-type]
    await _until(lambda: fake.causeur.sent(n=0, kind="session.close"))
    await _until(
        lambda: len(fake.causeur.connections) == 2 and fake.causeur.sent(kind="session.start")
    )
    assert fake.calls("POST", SPEECH)[1].json["avatarSessionId"] == SESSION_ID
    await session.aclose()
    await model.aclose()


async def test_an_avatar_session_finds_the_realtime_model(fake: FakeAtmee) -> None:
    model = atmee.realtime.RealtimeModel(avatar_id=AVATAR_ID, http_session=fake.session)
    agent_session = FakeAgentSession()
    agent_session.llm = model  # type: ignore[attr-defined]
    fake.script("POST", START, 202, STARTED)
    avatar = _avatar(http_session=fake.session)
    await avatar.start(agent_session, RpcRoom())  # type: ignore[arg-type]
    assert avatar._voice is model and model._face is avatar
    fake.script("POST", END, 200, {})
    await avatar.aclose()
    assert model._face is None
    await model.aclose()


async def test_with_a_voice_events_go_on_its_session_not_a_second_one(fake: FakeAtmee) -> None:
    # two sessions sealing for one renderer would contend: the voice's own takes the events
    fake.causeur.respond = TextCauseur()
    _text_speech(fake, 1, linked=SESSION_ID)
    tts = atmee.TTS(avatar_id=AVATAR_ID, http_session=fake.session)
    agent_session = FakeAgentSession()
    agent_session.tts = tts  # type: ignore[attr-defined]
    fake.script("POST", START, 202, STARTED)
    avatar = _avatar(http_session=fake.session)
    avatar.set_emotion("warm")  # before the start: held, then sent on the voice's session
    await avatar.start(agent_session, RpcRoom())  # type: ignore[arg-type]
    avatar.gesture("nods")
    await _until(lambda: len(fake.causeur.sent(kind="causeur.avatar.event")) >= 2)
    events = fake.causeur.sent(kind="causeur.avatar.event")
    assert {"type": "causeur.avatar.event", "emotion": "warm"} in events
    assert events[-1] == {"type": "causeur.avatar.event", "gesture": "nods"}
    assert [c.json.get("mode") for c in fake.calls("POST", SPEECH)] == ["text"]  # no render one
    fake.script("POST", END, 200, {})
    fake.script("POST", f"{SPEECH}/text-1/end", 200, {})
    await avatar.aclose()
    await tts.aclose()


async def test_with_a_realtime_model_events_go_on_its_sessions(fake: FakeAtmee) -> None:
    _speech_sessions(fake, 1, linked=SESSION_ID)
    model = atmee.realtime.RealtimeModel(
        avatar_id=AVATAR_ID, http_session=fake.session, conn_options=REALTIME_CONN
    )
    agent_session = FakeAgentSession()
    agent_session.llm = model  # type: ignore[attr-defined]
    fake.script("POST", START, 202, STARTED)
    avatar = _avatar(http_session=fake.session)
    await avatar.start(agent_session, RpcRoom())  # type: ignore[arg-type]
    session = await _configured(model)
    await _until(lambda: fake.causeur.sent(kind="session.start"))
    avatar.set_emotion("amused")
    await _until(lambda: fake.causeur.sent(kind="causeur.avatar.event"))
    assert fake.causeur.sent(kind="causeur.avatar.event")[0]["emotion"] == "amused"
    assert all(c.json.get("mode") == "speech" for c in fake.calls("POST", SPEECH))
    fake.script("POST", END, 200, {})
    await avatar.aclose()  # the job ends: no new session is reserved for the model
    await asyncio.sleep(0.05)
    assert len(fake.calls("POST", SPEECH)) == 1
    await session.aclose()
    await model.aclose()
