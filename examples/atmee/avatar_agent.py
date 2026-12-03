"""A voice agent with an Atmee avatar: your agent's speech drives the avatar's face.

Works with any Atmee avatar, v1 (a talking head from one portrait) or v2 (moves as
a whole). Your agent keeps its own speech recognition, model and voice; the avatar
joins the room and speaks the agent's audio with lips in sync. The user can talk or
type: typed messages (LiveKit's ``lk.chat``) are answered the same way, out loud.

The agent also gives the avatar emotions and gestures, with two tools that call
``AvatarSession.set_emotion`` and ``AvatarSession.gesture``.

    ATMEE_API_KEY=sk_atmee_... ATMEE_AVATAR_ID=... uv run avatar_agent.py dev

For a v2 avatar, lip sync is best when the agent speaks with the voice the avatar
was built with: set ``TTS_VOICE`` to a clone of it (a Cartesia voice id here).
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
    TurnHandlingOptions,
    cli,
    inference,
)
from livekit.agents.llm import function_tool
from livekit.plugins import atmee

logger = logging.getLogger("atmee-avatar-agent")

load_dotenv()

# a Cartesia voice; for a v2 avatar, use a clone of the voice it was built with
DEFAULT_VOICE = "9626c31c-bec5-4cca-baa8-f8ba9e84c8bc"


class Assistant(Agent):
    def __init__(self, avatar: atmee.AvatarSession) -> None:
        super().__init__(
            instructions="You are a friendly assistant with a face. Keep your answers to a "
            "sentence or two, and speak naturally: no lists, markdown or emojis. Show how you "
            "feel with set_emotion when the conversation's mood changes, and use gesture now and "
            "then, as a person would.",
        )
        self._avatar = avatar

    @function_tool
    async def set_emotion(self, context: RunContext, emotion: str) -> str:
        """Show an emotion on your face from now on, until you set another.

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
        return f"you now look {emotion}"

    @function_tool
    async def gesture(self, context: RunContext, what: str) -> str:
        """Make a short gesture now, such as "waves hello" or "nods slowly".

        Args:
            what: a few words saying what you do.
        """
        try:
            self._avatar.gesture(what)
        except ValueError as e:
            return str(e)
        return "done"


server = AgentServer()


# named, so it joins only the rooms it is dispatched to
@server.rtc_session(agent_name="atmee-avatar")
async def entrypoint(ctx: JobContext) -> None:
    session = AgentSession(
        stt=inference.STT("deepgram/nova-3", language="en"),
        llm=inference.LLM("openai/gpt-4.1-mini"),
        tts=inference.TTS("cartesia/sonic-3", voice=os.getenv("TTS_VOICE", DEFAULT_VOICE)),
        # the avatar cannot pause mid-word: an interruption stops it instead
        turn_handling=TurnHandlingOptions(interruption={"resume_false_interruption": False}),
    )

    avatar = atmee.AvatarSession(avatar_id=os.environ["ATMEE_AVATAR_ID"])

    # If the avatar's renderer is lost and no replacement can be had, the agent
    # cannot be seen or heard any more: end the call.
    @avatar.on("avatar_lost")
    def _on_avatar_lost(error: Exception | None) -> None:
        logger.warning("the avatar is gone; ending the call", exc_info=error)
        session.shutdown()

    # Started before the agent session, the avatar speaks the agent's first words.
    # It only waits for Atmee to acknowledge the start; the avatar's video appears
    # a few seconds later (a v2 avatar's first start after a quiet period can take
    # a few minutes).
    await avatar.start(session, room=ctx.room)

    await session.start(agent=Assistant(avatar), room=ctx.room)
    session.generate_reply(instructions="Greet the user and offer your help.")


if __name__ == "__main__":
    cli.run_app(server)
