"""An Atmee avatar end to end: its own persona, voice, turn-taking and face.

``atmee.realtime.RealtimeModel`` is Atmee's speech-to-speech model: the avatar
listens and answers in real time with the persona and voice it was given in the
Atmee studio, and decides by itself when the user's turn is over. Your agent adds
instructions and tools; the tools run in your agent. An ``AvatarSession`` with
the same avatar gives it a face, whose expressions Atmee directs as it speaks. The
user can talk or type, and the avatar sees the user's camera.

    ATMEE_API_KEY=sk_atmee_... ATMEE_AVATAR_ID=... uv run speech_to_speech.py dev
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
    room_io,
)
from livekit.agents.llm import function_tool
from livekit.plugins import atmee

logger = logging.getLogger("atmee-speech-to-speech")

load_dotenv()


class Concierge(Agent):
    def __init__(self) -> None:
        super().__init__(
            # added to the avatar's own persona
            instructions="You help visitors plan their day. Use your tools for the weather."
        )

    @function_tool
    async def get_weather(self, context: RunContext, city: str) -> str:
        """Look up the current weather in a city.

        Args:
            city: The city to look up.
        """
        logger.info("looking up the weather in %s", city)
        return f"It is 21 degrees and sunny in {city}."


server = AgentServer()


# named, so it joins only the rooms it is dispatched to
@server.rtc_session(agent_name="atmee-speech-to-speech")
async def entrypoint(ctx: JobContext) -> None:
    avatar_id = os.environ["ATMEE_AVATAR_ID"]

    session: AgentSession = AgentSession(
        llm=atmee.realtime.RealtimeModel(
            avatar_id=avatar_id,
            # pinned for every speech session, over the avatar's own settings
            settings={"user_name": "there"},
            # the avatar sees the user's camera (with the room's video input below)
            vision=True,
        ),
    )

    # the model's face: Atmee plays its audio on the avatar and directs its expressions
    avatar = atmee.AvatarSession(avatar_id=avatar_id)

    @avatar.on("avatar_lost")
    def _on_avatar_lost(error: Exception | None) -> None:
        logger.warning("the avatar is gone; ending the call", exc_info=error)
        session.shutdown()

    await avatar.start(session, room=ctx.room)
    # the avatar greets the user by itself once it is in the room
    await session.start(
        agent=Concierge(),
        room=ctx.room,
        room_options=room_io.RoomOptions(video_input=True, audio_input=_microphone()),
    )


def _microphone() -> room_io.AudioInputOptions:
    """The user's microphone, cleaned of background noise before the avatar hears it,
    so that noise does not cut the avatar off: with livekit-plugins-ai-coustics if it
    is installed (it runs on LiveKit Cloud's credentials), as it comes otherwise."""
    try:
        from livekit.plugins import ai_coustics
    except ImportError:
        return room_io.AudioInputOptions()
    # the gain control stays on: RoomIO turns it off when given a filter
    return room_io.AudioInputOptions(
        noise_cancellation=ai_coustics.audio_enhancement(), auto_gain_control=True
    )


if __name__ == "__main__":
    cli.run_app(server)
