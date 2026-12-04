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
    ConversationItemAddedEvent,
    JobContext,
    TurnHandlingOptions,
    cli,
    inference,
)
from livekit.agents.llm import ChatMessage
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

    session: AgentSession = AgentSession(
        stt=inference.STT("deepgram/nova-3", language="en"),
        # LiveKit Inference's most optimized model: about 0.3 s to its first token,
        # and it writes the tags.
        llm=inference.LLM("google/gemma-4-31b-it"),
        tts=atmee.TTS(avatar_id=avatar_id),
        # captions and the chat history come from the words the avatar said,
        # without the tags
        use_tts_aligned_transcript=True,
        turn_handling=TurnHandlingOptions(
            # The turn detector's floor after the user stops (0.3 s by default):
            # lower answers sooner, and cuts in more often on a user who pauses.
            endpointing={"min_delay": 0.2},
            # The reply is written while the turn is still being confirmed, but only
            # voiced once it is: Atmee would voice (and bill) a reply the agent then
            # drops, and show its tags on the face.
            preemptive_generation={"enabled": True, "preemptive_tts": False},
            # the avatar cannot pause mid-word: an interruption stops it instead
            interruption={"resume_false_interruption": False},
        ),
    )

    # each turn's latencies in the log: the user's end of turn, then the model's
    # first token and the voice's first audio
    @session.on("conversation_item_added")
    def _on_item_added(ev: ConversationItemAddedEvent) -> None:
        if isinstance(ev.item, ChatMessage) and ev.item.metrics:
            latencies = {
                k: round(v, 3)
                for k, v in ev.item.metrics.items()
                if k.endswith(("_delay", "_ttft", "_ttfb", "_latency")) and isinstance(v, float)
            }
            if latencies:
                logger.info(f"{ev.item.role} turn latencies", extra=latencies)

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
