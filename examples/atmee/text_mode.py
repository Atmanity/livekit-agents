"""Text mode: your agent's LLM writes the replies; the avatar voices them and acts them out.

Atmee's speech server is the agent's TTS: it speaks each reply in the avatar's voice, and
the tags the LLM writes in it (<emotion:amused>, <gesture:waves hello:3>) become the face's
emotions and gestures. Voice cues such as [laughs] reach the voice. The tags never reach
the captions or the chat history, since the session takes its transcript from what was said.

Env: LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET, ATMEE_API_KEY, ATMEE_AVATAR_ID (an
avatar with a voice).

Run:
    python text_mode.py dev
"""

import logging
import os

from dotenv import load_dotenv

from livekit.agents import Agent, AgentServer, AgentSession, JobContext, cli, inference
from livekit.plugins import atmee

logger = logging.getLogger("atmee-text-example")
logger.setLevel(logging.INFO)

load_dotenv()

server = AgentServer()

INSTRUCTIONS = f"""You are a cheerful guide with a face and a voice. Keep replies short.

You can direct your face with tags in your replies; they are never read aloud:
- <emotion:NAME> sets the emotion you show from there on. NAME is one of:
  {", ".join(atmee.EMOTIONS)}.
- <gesture:WHAT:SECONDS> makes a gesture described in a few words, for SECONDS (up to 20),
  for example <gesture:waves hello:3>. At most one gesture per reply.
You can also write voice cues in brackets, such as [laughs] or [sighs].
"""


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    avatar_id = os.environ["ATMEE_AVATAR_ID"]
    session = AgentSession(
        stt=inference.STT("deepgram/nova-3"),
        llm=inference.LLM("google/gemini-2.5-flash"),
        tts=atmee.TTS(avatar_id=avatar_id),
        # captions and the chat history come from what was said: no tags
        use_tts_aligned_transcript=True,
    )

    avatar = atmee.AvatarSession(avatar_id=avatar_id)
    await avatar.start(session, room=ctx.room)

    await session.start(agent=Agent(instructions=INSTRUCTIONS), room=ctx.room)
    session.generate_reply(instructions="Greet the user with a wave.")


if __name__ == "__main__":
    cli.run_app(server)
