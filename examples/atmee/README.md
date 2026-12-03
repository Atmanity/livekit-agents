# Atmee avatars

Give a LiveKit agent a face with an [Atmee](https://www.atmee.ai/) avatar, v1 (a talking
head from one portrait) or v2 (moves as a whole). In every example the user can talk or
type: typed messages are answered out loud too.

| Example | What drives the avatar |
| --- | --- |
| [`avatar_agent.py`](./avatar_agent.py) | Your agent's speech: your own STT, LLM and TTS; the avatar lip-syncs your TTS, and tools set its emotions and gestures. |
| [`text_mode.py`](./text_mode.py) | Your agent's words in the avatar's voice (`atmee.TTS`): your own STT and LLM, whose emotion and gesture tags drive the face. |
| [`speech_to_speech.py`](./speech_to_speech.py) | Atmee's speech-to-speech model: the avatar's own persona, voice, turn-taking and expressions, with your agent's tools. |
| [`create_avatar.py`](./create_avatar.py) | Creates a v1 or v2 avatar from a portrait and a voice sample. |

## Setup

You need a LiveKit Cloud project (`LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`;
the examples use LiveKit Inference for speech and language) and an Atmee API key with the
`sessions` scope, plus `avatars:write` to create avatars, from
[atmee.ai/studio/api-keys](https://www.atmee.ai/studio/api-keys). Put them in a `.env` file
here or in the environment:

```bash
ATMEE_API_KEY=sk_atmee_...
ATMEE_AVATAR_ID=...          # an avatar of your account; see below to create one
```

From the repository root, `uv sync --all-extras --dev` installs everything.

## Create an avatar

```bash
# v1: ready at once
uv run create_avatar.py --name Val --image val.png

# v2: needs a 10 to 60 s sample of the voice it should speak with; takes a minute or more to build
uv run create_avatar.py --name Val --image val.png --voice val.mp3 --engine v2
```

It prints the `ATMEE_AVATAR_ID` to use. Building spends no credits; a v2 avatar needs a
plan that includes it.

## Run an agent

```bash
uv run avatar_agent.py dev        # or text_mode.py, or speech_to_speech.py
```

Each example registers under a name (`atmee-avatar`, `atmee-text-mode`,
`atmee-speech-to-speech`) and joins only the rooms it is dispatched to, not every room of
your project. Dispatch it with your client's token (a room configuration naming the agent),
or to a room with the LiveKit CLI, then join that room from any LiveKit client:

```bash
lk dispatch create --room my-room --agent-name atmee-avatar
```

- **Your own voice stack (`avatar_agent.py`).** For a v2 avatar, lip sync is best in the
  voice the avatar was built with: set `TTS_VOICE` to a clone of it.
- **Text mode (`text_mode.py`).** The avatar needs a voice (a v2 avatar's, or one given it
  in the studio). The model is taught the tags in its instructions (`TAGS`); Atmee takes
  them out of what is said, and the captions come from the words the avatar voiced.
- **Atmee's speech-to-speech (`speech_to_speech.py`).** The avatar speaks with its own voice
  (a v2 avatar's, or the one given it in the studio). Its persona comes from the Atmee studio;
  the agent's instructions add to it, and `settings` pins fields over it. Atmee directs the
  face as the avatar speaks; the agent's own audio output stays silent meanwhile. With
  `vision=True` and the room's video input on, the avatar sees the user's camera, where the
  Atmee speech server takes images.

The avatar session is billed by the minute while the avatar is in the room, the
speech-to-speech model by the minute while connected, and text mode by the time the avatar's
voice spends speaking. The emotions and gestures of `avatar_agent.py` cost nothing more. All
end when the agent leaves.
