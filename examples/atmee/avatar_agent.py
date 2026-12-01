"""Render-only: an Atmee avatar gives your own agent's voice a face.

The agent keeps its own speech recognition, model and voice (here through LiveKit
Inference); the avatar joins the room and lip-syncs the agent's audio. Two function tools
let the model set the avatar's emotion and ask for a gesture, which Atmee turns into what
the face does.

Env: LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET, ATMEE_API_KEY, ATMEE_AVATAR_ID.

Run:
    python avatar_agent.py dev
"""

import logging
import os

from dotenv import load_dotenv

from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    RunContext,
    cli,
    function_tool,
    inference,
)
from livekit.plugins import atmee

logger = logging.getLogger("atmee-avatar-example")
logger.setLevel(logging.INFO)

load_dotenv()

server = AgentServer()


class Assistant(Agent):
    def __init__(self, avatar: atmee.AvatarSession) -> None:
        super().__init__(
            instructions=(
                "You are a warm, curious assistant with a face. Keep replies short. "
                "Show how you feel with set_emotion when the mood of the conversation changes, "
                "and use gesture now and then, for a greeting or to make a point."
            )
        )
        self._avatar = avatar

    @function_tool
    async def set_emotion(self, context: RunContext, emotion: str) -> str:
        """Show an emotion on your face until the next one.

        Args:
            emotion: one of neutral, calm, thoughtful, curious, amused, playful, warm, happy,
                excited, proud, grateful, relieved, hopeful, impressed, determined, surprised,
                confused, skeptical, embarrassed, shy, apologetic, nervous, afraid, worried,
                sympathetic, sad, disappointed, tired, bored, frustrated, annoyed, angry,
                disgusted.
        """
        try:
            self._avatar.set_emotion(emotion)
        except ValueError as e:
            return str(e)
        return "shown"

    @function_tool
    async def gesture(self, context: RunContext, what: str) -> str:
        """Make a short gesture now, described in a few words (for example "waves hello").

        Args:
            what: the gesture, in a few words.
        """
        try:
            self._avatar.gesture(what)
        except ValueError as e:
            return str(e)
        return "shown"


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    session = AgentSession(
        stt=inference.STT("deepgram/nova-3"),
        llm=inference.LLM("google/gemini-2.5-flash"),
        tts=inference.TTS("cartesia/sonic-3"),
    )

    avatar = atmee.AvatarSession(avatar_id=os.environ["ATMEE_AVATAR_ID"])
    # started before the agent session, the avatar speaks from the agent's first word
    await avatar.start(session, room=ctx.room)
    avatar.on("avatar_lost", lambda _error: session.shutdown())

    await session.start(agent=Assistant(avatar), room=ctx.room)
    session.generate_reply(instructions="Greet the user and offer your help.")


if __name__ == "__main__":
    cli.run_app(server)
