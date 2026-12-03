"""An Atmee avatar's voice and face for your agent's words (Atmee text mode).

Your agent keeps its own speech recognition and model; ``atmee.TTS`` voices its
replies word for word in the avatar's voice, and an ``AvatarSession`` with the same
avatar is that voice's face. The model writes the avatar's emotions and gestures
into its replies as tags, which Atmee takes out of what is said and turns into the
avatar's expressions. The user can talk or type.

    ATMEE_API_KEY=sk_atmee_... ATMEE_AVATAR_ID=... uv run text_mode.py dev

The avatar needs a voice: a v2 avatar's, or one given it in the Atmee studio.
"""

import logging
import os

from dotenv import load_dotenv

from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    TurnHandlingOptions,
    cli,
    inference,
)
from livekit.plugins import atmee

logger = logging.getLogger("atmee-text-mode")

load_dotenv()

# How the model writes the avatar's expressions: putting this in the agent's
# instructions is up to you.
TAGS = (
    "You have a face. Show how you feel by writing <emotion:NAME> where your mood changes, "
    f"NAME being one of: {', '.join(atmee.EMOTIONS)}; it holds until the next one. At most "
    "once a reply, make a gesture by writing <gesture:WHAT:SECONDS> just before the words it "
    "goes with, WHAT being a few words (waves hello, nods slowly) and SECONDS 1 to 5. These "
    "tags are never spoken. You may also write voice directions such as [laughs]."
)

server = AgentServer()


# named, so it joins only the rooms it is dispatched to
@server.rtc_session(agent_name="atmee-text-mode")
async def entrypoint(ctx: JobContext) -> None:
    avatar_id = os.environ["ATMEE_AVATAR_ID"]

    session = AgentSession(
        stt=inference.STT("deepgram/nova-3", language="en"),
        llm=inference.LLM("openai/gpt-4.1-mini"),
        tts=atmee.TTS(avatar_id=avatar_id),
        # captions and the chat history come from the words the avatar said,
        # without the tags
        use_tts_aligned_transcript=True,
        # the avatar cannot pause mid-word: an interruption stops it instead
        turn_handling=TurnHandlingOptions(interruption={"resume_false_interruption": False}),
    )

    # finds the Atmee TTS of the same avatar and becomes its face
    avatar = atmee.AvatarSession(avatar_id=avatar_id)

    @avatar.on("avatar_lost")
    def _on_avatar_lost(error: Exception | None) -> None:
        logger.warning("the avatar is gone; ending the call", exc_info=error)
        session.shutdown()

    await avatar.start(session, room=ctx.room)
    await session.start(
        agent=Agent(
            instructions="You are a friendly assistant. Keep your answers to a sentence or "
            "two, and speak naturally: no lists, markdown or emojis. " + TAGS,
        ),
        room=ctx.room,
    )
    session.generate_reply(instructions="Greet the user warmly and offer your help.")


if __name__ == "__main__":
    cli.run_app(server)
