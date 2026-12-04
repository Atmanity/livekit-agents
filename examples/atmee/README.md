# Atmee avatars

Give a LiveKit agent a face with an [Atmee](https://www.atmee.ai/) avatar, v1 (a talking
head from one portrait) or v2 (moves as a whole). In every example the user can talk or
type: typed messages are answered out loud too.

| Example | What drives the avatar |
| --- | --- |
| [`avatar_agent.py`](./avatar_agent.py) | Your agent's speech: your own STT, LLM and TTS; the avatar lip-syncs your TTS, and the model's emotion and gesture tags, taken out by the agent, drive the face. |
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
  voice the avatar was built with: set `TTS_VOICE` to a clone of it. The model writes the same
  tags as in text mode; the agent takes them out of what is said and shown, and calls
  `set_emotion()` and `gesture()` with them, which costs no second model call as a tool would.
- **Text mode (`text_mode.py`).** The avatar needs a voice (a v2 avatar's, or one given it
  in the studio). The model is taught the tags in its instructions (`TAGS`); Atmee takes
  them out of what is said, and the captions come from the words the avatar voiced.
- **Atmee's speech-to-speech (`speech_to_speech.py`).** The avatar speaks with its own voice
  (a v2 avatar's, or the one given it in the studio). Its persona comes from the Atmee studio;
  the agent's instructions add to it, and `settings` pins fields over it. Atmee directs the
  face as the avatar speaks; the agent's own audio output stays silent meanwhile. With
  `vision=True` and the room's video input on, the avatar sees the user's camera, where the
  Atmee speech server takes images. With `livekit-plugins-ai-coustics` installed
  (`uv pip install livekit-plugins-ai-coustics`), the user's microphone is cleaned of
  background noise first, so that noise does not cut the avatar off.

The avatar session is billed by the minute while the avatar is in the room, the
speech-to-speech model by the minute while connected, and text mode by the time the avatar's
voice spends speaking. The emotions and gestures of `avatar_agent.py` cost no more credits. All
end when the agent leaves.

## Latency

`avatar_agent.py` and `text_mode.py` are set up for the shortest wait between the user's
last word and the avatar's first:

- **A fast model.** `google/gemma-4-31b-it`, LiveKit Inference's most optimized model, reaches
  its first token in about 0.3 s (`gpt-4.1-mini`: about 0.9 s), and writes the tags.
- **An earlier end of turn.** `endpointing={"min_delay": 0.2}` lowers the turn detector's floor
  from 0.3 s: the agent answers sooner, and cuts in more often on a user who pauses.
- **Preemptive generation.** The reply is written while the end of the user's turn is still
  being confirmed. In `avatar_agent.py` its audio is made then too (`preemptive_tts`), and
  `cartesia/sonic-3.5` starts its audio a little sooner than Sonic 3. Text mode voices a reply
  only once it is confirmed: Atmee would otherwise voice, bill and show the tags of a reply the
  agent drops.

The agent's log shows each turn's latencies (end of turn, the model's first token, the voice's
first audio). The avatar adds its own rendering time on top, and it is shortest when the
agent runs near the LiveKit and Atmee regions it uses.
