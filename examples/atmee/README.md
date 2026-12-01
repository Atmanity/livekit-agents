# Atmee avatars

Examples for `livekit-plugins-atmee`, one per mode. Each reads `ATMEE_API_KEY` and
`ATMEE_AVATAR_ID` from the environment, beside your LiveKit credentials.

| Example | Mode |
| --- | --- |
| `avatar_agent.py` | Render-only: your agent's own voice, with a face whose emotions and gestures the LLM sets through tools |
| `speech_to_speech.py` | Speech-to-speech: the avatar answers in its persona and voice, with its face |
| `text_mode.py` | Text mode: your LLM writes, the avatar voices and acts out the tags |
| `create_avatar.py` | Create a v1 avatar from a portrait, or a v2 one from a portrait and a voice sample |

```bash
python avatar_agent.py dev
```
