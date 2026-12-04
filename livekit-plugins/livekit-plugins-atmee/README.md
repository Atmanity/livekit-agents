# Atmee plugin for LiveKit Agents

Give a LiveKit voice agent a face with an [Atmee](https://www.atmee.ai/) avatar. The avatar joins
the room as its own participant and speaks with lips in sync. There are three ways to drive it:

- **Your agent's speech** (`atmee.AvatarSession`): your agent keeps its own speech recognition,
  model and voice, and the avatar lip-syncs the agent's audio.
- **Atmee's speech-to-speech model** (`atmee.realtime.RealtimeModel`): the avatar listens and
  answers by itself, with the persona and voice it was given in Atmee, and with your agent's
  instructions and tools. Add an `AvatarSession` with the same avatar for its face, which Atmee
  then directs too. See [Speech-to-speech](#speech-to-speech).
- **The avatar's voice as your agent's TTS** (`atmee.TTS`): your agent's LLM writes the reply,
  emotion and gesture tags included, and the avatar voices it. See [Text mode](#text-mode).

In every mode, users can talk or type: typed messages are answered out loud too.

Any Atmee avatar works by its id, v1 (a talking head generated from a single portrait) or v2
(moves as a whole). Create avatars in the [Atmee studio](https://www.atmee.ai/docs/studio/create-an-avatar),
with the [Atmee API](https://www.atmee.ai/docs/api/create-avatar), or with
`AtmeeAPI.create_avatar()` (see [Create an avatar](#create-an-avatar)). Runnable examples of all
three are in [`examples/atmee`](https://github.com/livekit/agents/tree/main/examples/atmee).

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

## Usage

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
a quiet period can take a few minutes, so a v2 start may take up to 5 (7.5). With
`wait_for="avatar_joined"`, the start is acknowledged at once and the session is then watched
until the avatar is in the room; if it does not get there in time (`code="avatar_join_timeout"`),
or the session fails first, the session is ended before `start()` raises.

The session ends when your agent leaves the room, when `aclose()` runs (registered as a job
shutdown callback), or at `max_duration_seconds`. The key's or the plan's limit may grant less
than you ask for (`session_info.max_duration_seconds` says what was granted). If `aclose()` runs
while `start()` is still waiting, the render that start opens is ended and `start()` raises
`atmee.AtmeeException` with `code="closed"`.

The avatar's join token grants it only what it needs: it publishes video and audio and sends data,
and subscribes to no one in your room.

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

### Emotions and gestures

The agent sets the avatar's emotion and asks for gestures:

```python
avatar.set_emotion("amused")  # held until the next one
avatar.gesture("waves hello", seconds=3)  # a few free words; seconds 0-20, 3 by default
```

An emotion is one of the 33 in `atmee.EMOTIONS` (`neutral`, `calm`, `curious`, `amused`, `happy`,
`sad`, ...); a gesture is a few short words of your own, at most 200 characters. Atmee writes the
prompts the avatar draws from them, and seals them so that only its renderer can read them: the
plugin relays them to it unread. They show about 2 seconds after the call. The first call opens a
render-only Atmee speech session for the avatar, which is not billed; an agent that never calls
them opens none. With Atmee's [speech-to-speech model](#speech-to-speech) or its
[TTS](#text-mode) for the same avatar, they go through that model's or voice's own speech session
instead. A renderer too old to take sealed prompts logs one warning, and the avatar then only
lip-syncs.

## Parameters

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

`atmee.realtime.RealtimeModel` is the avatar as a speech-to-speech model: it hears the user,
decides when their turn is over, answers in the avatar's voice and persona, and can be
interrupted. Pass it as the agent session's `llm`. Your agent's `instructions` add to the
avatar's persona, and its function tools run in your agent as usual:

```python
avatar_id = "..."
session = AgentSession(llm=atmee.realtime.RealtimeModel(avatar_id=avatar_id))

avatar = atmee.AvatarSession(avatar_id=avatar_id)  # its face, which Atmee directs
await avatar.start(session, room=ctx.room)
await session.start(agent=Agent(instructions="...", tools=[...]), room=ctx.room)
```

With an `AvatarSession` of the same avatar, each speech session is linked to the avatar's
session, and Atmee directs the face as it speaks: its expressions follow what it says, and
`avatar.set_emotion()` and `avatar.gesture()` go to the same speech session. Its audio then goes
to the avatar as Atmee paces it, not through the agent session: the agent session's audio output
is off meanwhile, so `session.interrupt()` does not cut the avatar off (the avatar's own
turn-taking does, when the user speaks over it), though the chat history then records the reply
as interrupted. Replies, captions and the chat history are the model's words as usual, captions
shown as they come rather than timed to the audio. An `AvatarSession` started after the agent
session links the next speech session, once the avatar is done speaking; when the avatar is closed
or lost for good, the model goes on in an unlinked speech session. With an `AvatarSession` of
another avatar, the avatar only lip-syncs the model's audio.

It speaks with the avatar's own voice: a v2 avatar's, or the one given it in the studio (an avatar
with none may be refused with `avatar_has_no_voice`). It greets the user by itself unless
`settings={"welcome": False}`. `settings` pins `persona`, `facts`, `scenario`, `agenda`,
`directive`, `avatar_name`, `user_name`, `self_introduction`, `welcome`, `checkin_after_s` and the
time zones for every session, over the avatar's own. `language` sets the conversation's language.

With a face, the speech session connects once the avatar is in the room, so that its greeting is
seen and heard. The user's words come as whole messages, replaced as they grow and over when
the avatar's turn-taking says. If the avatar's renderer is lost, or does not start a reply within
5 seconds of when it could, it is replaced; what it had not played yet is said again by the new
one.

While the call runs, your app can steer it through the model:

```python
model = atmee.realtime.RealtimeModel(avatar_id=avatar_id)  # the agent session's llm
...
model.set_directive("They chose a club: help them sign up.")  # replaces the last; "" clears it
model.set_emotion("happy")  # its replies' feeling, and its face if it has one
model.add_note("They just opened the clubs page.")  # known, not said
model.mute()  # it hears silence until model.mute(False)
```

`session.generate_reply(instructions=...)` asks the avatar to say something in its own words;
if someone has the floor, it is asked again once they are done, for up to 20 seconds.

With `vision=True` and the room's video input on
(`session.start(..., room_options=room_io.RoomOptions(video_input=True))`), the avatar sees the
user's camera: the latest frame goes to the speech session, which shows it to the model for 5
seconds. A speech server that does not take images starts without them, with a warning, and the
conversation goes on.

Each connection is a speech session, billed by the minute while connected. A session lasts
`max_duration_seconds` (60 to 3600, default 3600; the key's or the plan's limit may grant less).
When one runs out, the model opens the next one, seeded with the conversation so far.

## Text mode

`atmee.TTS` is the avatar's voice as your agent's TTS: it voices your agent's replies word for
word, over one Atmee speech session for the whole conversation, billed for the time it spends
voicing. With an `AvatarSession` of the same avatar, the avatar is its face, and the reply's tags
become the avatar's emotions and gestures:

```python
avatar_id = "..."
session = AgentSession(
    stt=..., llm=...,
    tts=atmee.TTS(avatar_id=avatar_id),
    use_tts_aligned_transcript=True,  # captions and history without the tags
)
avatar = atmee.AvatarSession(avatar_id=avatar_id)  # finds the TTS, and follows handoffs
await avatar.start(session, room=ctx.room)
await session.start(agent=Agent(instructions="..."), room=ctx.room)
```

The reply may carry `<emotion:NAME>` (one of `atmee.EMOTIONS`, held until the next),
`<gesture:WHAT:SECONDS>` (a few words; one per reply, as Atmee takes them) and the voice's own
directions (`[laughs]`). Atmee takes the tags out of what is said; with
`use_tts_aligned_transcript=True`, captions and the chat history are built from the words it
voiced and timed, without them. Putting the tags in your agent's instructions is up to you.
`set_emotion()` and `gesture()` work too, through the same speech session. A TTS of another
avatar than the `AvatarSession`'s gets one warning, and the avatar then only lip-syncs: its
prompts fit only the avatar they were written for.

If the connection drops mid-reply, a new speech session is opened and sent the emotion last
asked for and the words not yet voiced; the audio already received plays on.

## Emotions, gestures and tags

| What | As a method (every mode with a face) | As a tag (text mode) |
| --- | --- | --- |
| An emotion, held until the next | `avatar.set_emotion("amused")` | `<emotion:amused>` |
| A gesture, shown now | `avatar.gesture("waves hello", seconds=3)` | `<gesture:waves hello:3>` |
| A direction to the voice | | `[laughs]`, `[sad]` |

The 33 emotions (`atmee.EMOTIONS`): `neutral`, `calm`, `thoughtful`, `curious`, `amused`, `playful`, `warm`, `happy`, `excited`, `proud`, `grateful`, `relieved`, `hopeful`, `impressed`, `determined`, `surprised`, `confused`, `skeptical`, `embarrassed`, `shy`, `apologetic`, `nervous`, `afraid`, `worried`, `sympathetic`, `sad`, `disappointed`, `tired`, `bored`, `frustrated`, `annoyed`, `angry`, `disgusted`.

A gesture is a few free words, at most 200 characters, lasting more than 0 and at most 20
seconds (3 by default). In text mode Atmee takes one gesture tag a reply (a later one is
dropped), places it on the words that follow it, and takes every tag out of what is said;
render-only has no tags (the `avatar_agent.py` example takes them out of its model's
replies itself and calls the methods). Atmee shows a prompt about 2 seconds after it is asked
for: a gesture from a method trails the call by that much, while a tag's is timed to its words.
The agent's events and the ones Atmee picks itself are taken in the order they come; neither
overrides the other.

## Create an avatar

`AtmeeAPI.create_avatar()` creates an avatar from a portrait and, for v2, a voice sample. Each is a
file path, the file's bytes or an `https://` URL:

```python
api = atmee.AtmeeAPI()
avatar_id = await api.create_avatar("Val", "val.png")  # v1: ready in seconds

avatar_id = await api.create_avatar("Val", "val.png", voice="val.mp3", engine="v2")
await api.wait_until_ready(avatar_id)  # a v2 avatar takes a minute or more to build
```

A v2 (`"v2"`) or V2 HD (`"v2hd"`) avatar needs a 10 to 60 second voice sample and a plan that
includes it (`403 v2_access_required` / `v2hd_access_required` otherwise). Its lip sync is best
when your agent speaks with that voice. `wait_until_ready()` raises `AtmeeAvatarNotReadyError` when
the build stops where waiting does not help (`code` is the avatar's status: `failed`, `stalled`,
`draft` or `awaiting_selection`).
