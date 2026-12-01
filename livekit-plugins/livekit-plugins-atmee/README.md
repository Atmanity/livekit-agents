# Atmee plugin for LiveKit Agents

Give a LiveKit voice agent a face, and if you want a voice and a persona, with an
[Atmee](https://www.atmee.ai/) avatar. The avatar joins the room as its own participant and speaks
the agent's audio with lips in sync. The plugin works in three modes:

| Mode | Who writes the words | Who voices them | Plugin API |
| --- | --- | --- | --- |
| [Render-only](#render-only) | your agent's LLM | your agent's TTS | `atmee.AvatarSession` |
| [Speech-to-speech](#speech-to-speech) | the avatar, in its persona, with your agent's tools | the avatar's voice | `atmee.realtime.RealtimeModel`, plus `AvatarSession` for a face |
| [Text mode](#text-mode) | your agent's LLM, with tags for the face | the avatar's voice | `atmee.TTS`, plus `AvatarSession` |

Wherever there is a face, Atmee directs it: it writes what the renderer draws, sealed for that
renderer, and the plugin relays it without being able to read it. Your agent asks for an emotion or
a gesture; it never writes a prompt.

Any Atmee avatar renders by its id, v1 (a talking head generated from a single portrait) or v2
(moves as a whole). Create avatars in the [Atmee studio](https://www.atmee.ai/docs/studio/create-an-avatar),
with the [Atmee API](https://www.atmee.ai/docs/api/create-avatar), or with
`AtmeeAPI.create_avatar()` (see [Create an avatar](#create-an-avatar)).

See the [Atmee integration docs](https://docs.livekit.io/agents/models/avatar/plugins/atmee/) for more information.

## Installation

```bash
pip install livekit-plugins-atmee
```

## Pre-requisites

You'll need an API key from Atmee, created at [atmee.ai/studio/api-keys](https://www.atmee.ai/studio/api-keys).
It can be set as an environment variable: `ATMEE_API_KEY`

The plugin mints the avatar participant's join token with your own LiveKit credentials
(`LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`); only that token is sent to Atmee.

## Render-only

```python
from livekit.plugins import atmee

avatar = atmee.AvatarSession(avatar_id="...")  # ATMEE_API_KEY from env
await avatar.start(session, room=ctx.room)  # before session.start
await session.start(agent=Agent(...), room=ctx.room)
```

`start()` returns once Atmee's rendering worker has acknowledged the session; the avatar's video
and audio tracks appear in the room a few seconds later. Inside a job, `start()` may run before
`ctx.connect()`, so a slow v2 start overlaps connecting (with the default `wait_for`: the avatar
joins only once your agent is in the room). It first reads the avatar's generation:
a v1 start may take up to 1 minute (3 with `wait_for="avatar_joined"`). The first v2 session after
a quiet period can take a few minutes, so a v2 start may take up to 5 (7.5). The session ends when
your agent leaves the room, when `aclose()` runs (registered as a job shutdown callback), or at
`max_duration_seconds`. If `aclose()` runs while `start()` is still waiting, the render that start
opens is ended and `start()` raises `atmee.AtmeeException` with `code="closed"`.

The avatar's join token grants it only what it needs: it publishes video and audio and sends data,
and subscribes to no one in your room.

### Emotions and gestures

The agent can direct the face with short events: `set_emotion()` shows one of
[the 33 emotions](#emotions-and-tags) until the next, and `gesture()` shows a gesture described in
a few words, for up to 20 seconds. Each shows about 2 seconds after it is sent.

```python
avatar.set_emotion("amused")
avatar.gesture("waves hello", seconds=3)
```

In render-only, the first call opens a render-only speech session for the avatar, which is free
(the avatar session bills the render); an agent that never calls them opens none. With an Atmee
voice of the same avatar (speech-to-speech, text mode), the events go on the voice's own speech
session instead, so only one session directs the face. While it is open, the
avatar's playback is reported to it, so the face talks and listens at the right moments. With a
renderer that cannot open sealed prompts, the calls do nothing but log one warning, and the face
keeps lip-syncing. `examples/atmee/avatar_agent.py` gives the methods to the LLM as tools.

### If the avatar's renderer is lost

When the avatar's renderer is lost (the avatar participant leaves the room, its heartbeat stops,
or it announces that it is retiring), the session starts a new render under the same identity and
moves the agent's voice to it once it is in the room, emitting `avatar_replaced` with the new
session's info. A retiring renderer keeps playing until its replacement takes over; a dead one's
render is ended first. Each replacement is billed as a render of its own, within what is left of
`max_duration_seconds`, and a renderer that keeps dying is replaced at most 3 times in 10 minutes.

Until the replacement is in, and for good if none can be had, the agent never waits on the lost
avatar: what it was saying ends as interrupted. If the avatar took over a voice the agent already
had (see below), the agent speaks with that voice again; started before the agent session, the
avatar replaced nothing, and the agent goes on without audio. `avatar_lost` (with the error, if
any) says no replacement is coming; handle it to end the call:

```python
avatar.on("avatar_lost", lambda _error: session.shutdown())
```

### Start the agent first

Started before `session.start()`, the avatar carries the agent's voice from the first word, but a
slow v2 start keeps the user waiting with no agent. To let the agent talk right away and give it a
face once the avatar is in the room, start the avatar after the session, without awaiting it:

```python
await session.start(agent=Agent(...), room=ctx.room)  # the agent speaks with its own voice

async def attach_avatar() -> None:
    avatar = atmee.AvatarSession(avatar_id=avatar_id, wait_for="avatar_joined")
    try:
        await avatar.start(session, room=ctx.room)  # the agent's voice moves to the avatar
    except atmee.AtmeeException:
        logger.warning("continuing without an avatar", exc_info=True)

attach_task = asyncio.create_task(attach_avatar())  # keep a reference
```

### Parameters

| Parameter | Default | Description |
| --- | --- | --- |
| `avatar_id` | required | The Atmee avatar to render. |
| `api_key` | `ATMEE_API_KEY` | Your Atmee API key. |
| `api_url` | `ATMEE_API_URL` or `https://api.atmanity.us` | Atmee API base URL. |
| `avatar_participant_identity` | `"atmee-avatar-agent"` | The LiveKit identity the avatar joins under. Must be unique per concurrent avatar in a room. |
| `avatar_participant_name` | `"atmee-avatar-agent"` | The LiveKit display name the avatar joins under. |
| `max_duration_seconds` | `3600` | Hard ceiling of the session. |
| `wait_for` | `"initializing"` | `"avatar_joined"` makes `start()` block until the avatar is in the room. |
| `metadata` | `None` | Free-form JSON stored with the session on the Atmee side. |

Every failure raises `atmee.AtmeeException`, a `livekit.agents.APIError`, with `status_code`,
`code`, `message` and `retryable`. An error answer from the API is an `atmee.AtmeeStatusError`
(also an `APIStatusError`, with the response in `body`); no answer is an
`atmee.AtmeeConnectionError` (also an `APIConnectionError`). Subclasses worth handling:

- `atmee.AtmeeNoCapacityError`: every rendering worker is busy; try again after `retry_after`.
- `atmee.AtmeeAvatarWarmingError`: a v2 avatar was still getting ready when the start's wait ran
  out; nothing was billed, and you can try again after `retry_after`.
- `atmee.AtmeeAvatarNotReadyError`: the avatar has nothing to render yet.
- `atmee.AtmeeAvatarBusyError`: the avatar is in another live session of your account
  (`live_session_id`); end it, or try again once it has ended.

## Speech-to-speech

```python
from livekit.plugins import atmee

session = AgentSession(llm=atmee.realtime.RealtimeModel(avatar_id="..."))
avatar = atmee.AvatarSession(avatar_id="...")  # optional: a face for the voice
await avatar.start(session, room=ctx.room)
await session.start(agent=Agent(instructions="...", tools=[...]), room=ctx.room)
```

The avatar's speech server hears the user, decides when their turn is over and answers in the
avatar's persona and voice (the avatar must have one), while your agent's tools run in the agent.
Your instructions add to the persona; `settings=` pins `session.start` fields for every session.
Billed at half a credit a minute of speech, plus the avatar session with a face.

The agent holds the conversation. A speech session that runs its length is followed by a new one,
seeded from the agent's chat context (the newest 50 items and 32,000 characters). A dropped
connection or the server's own trouble reconnects the same way, at most 3 times in 10 minutes; a
final end (out of balance, a limit, ended by you) stops the model instead of reserving another
billed session.

With an `AvatarSession` of the same avatar, started before or after the agent session, the face
lip-syncs the replies and Atmee gives it emotions and gestures that fit their words; the agent's
own `set_emotion()` and `gesture()` events are taken too. The AvatarSession finds the model in the
agent session, and again after a handoff to an agent with a model of its own. A model of another
avatar gets one warning and a face that only lip-syncs, since prompts fit only the avatar they
were written for.

## Text mode

```python
from livekit.plugins import atmee

session = AgentSession(
    stt=..., llm=...,
    tts=atmee.TTS(avatar_id="..."),
    use_tts_aligned_transcript=True,  # captions and history without tags
)
avatar = atmee.AvatarSession(avatar_id="...")
await avatar.start(session, room=ctx.room)
```

Your agent's LLM writes the replies; the avatar's speech server voices them in the avatar's voice
(the avatar must have one), and the [tags](#emotions-and-tags) the LLM writes in them become the
face's emotions and gestures. Voice cues in brackets (`[laughs]`) reach the voice. The tags never
reach the captions or the chat history when the session takes its transcript from the TTS
(`use_tts_aligned_transcript=True`; the plugin warns when it does not). Putting the tags in the
agent's instructions is up to you: `examples/atmee/text_mode.py` shows one way. One speech session
serves the whole conversation; after a drop, the next is sent the words not yet said. Billed at
half a credit a minute of speech generated, plus the avatar session.

## Emotions and tags

The emotions `set_emotion()` and the `<emotion:...>` tag take, also in `atmee.EMOTIONS`:
neutral, calm, thoughtful, curious, amused, playful, warm, happy, excited, proud, grateful,
relieved, hopeful, impressed, determined, surprised, confused, skeptical, embarrassed, shy,
apologetic, nervous, afraid, worried, sympathetic, sad, disappointed, tired, bored, frustrated,
annoyed, angry, disgusted.

| Tag (text mode) | Event (every mode with a face) | Shows |
| --- | --- | --- |
| `<emotion:amused>` | `avatar.set_emotion("amused")` | the emotion, until the next |
| `<gesture:waves hello:3>` | `avatar.gesture("waves hello", seconds=3)` | a gesture of a few words (at most 200 characters), for up to 20 s (3 by default) |

In text mode, a reply takes one gesture tag: a later one in the same reply is dropped. In
speech-to-speech, Atmee also picks its own, and takes yours and its own in the order they come.

## Create an avatar

`AtmeeAPI.create_avatar()` creates an avatar from a portrait and, for v2, a voice sample. Each is a
file path, the file's bytes or an `https://` URL:

```python
api = atmee.AtmeeAPI()
avatar_id = await api.create_avatar("Val", "val.png")  # v1: ready at once

avatar_id = await api.create_avatar("Val", "val.png", voice="val.mp3", engine="v2")
await api.wait_until_ready(avatar_id)  # a v2 avatar builds for minutes
```

A v2 (`"v2"`) or V2 HD (`"v2hd"`) avatar needs a 10 to 60 second voice sample and a plan that
includes it (`403 v2_access_required` / `v2hd_access_required` otherwise). Its lip sync is best
when your agent speaks with that voice. `wait_until_ready()` raises `AtmeeAvatarNotReadyError` when
the build stops where waiting does not help (`code` is the avatar's status: `failed`, `stalled`,
`draft` or `awaiting_selection`).

## Examples

`examples/atmee/` in the LiveKit Agents repository has one example per mode
(`avatar_agent.py`, `speech_to_speech.py`, `text_mode.py`) and `create_avatar.py`.
