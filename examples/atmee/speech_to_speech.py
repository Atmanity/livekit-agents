"""Speech-to-speech: the avatar answers in its own persona and voice, with its face.

Atmee's speech server is the agent's model and voice: it hears the user, decides when
their turn is over and replies as the avatar, while the agent's tools run here. With the
AvatarSession, the avatar's face lip-syncs the replies, and Atmee gives it emotions and
gestures that fit its words. Without it, the agent is voice only.

Env: LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET, ATMEE_API_KEY, ATMEE_AVATAR_ID (an
avatar with a voice).

Run:
    python speech_to_speech.py dev
"""

import logging
import os
from datetime import datetime, timezone

from dotenv import load_dotenv

from livekit.agents import Agent, AgentServer, AgentSession, JobContext, cli, function_tool
from livekit.plugins import atmee

logger = logging.getLogger("atmee-speech-example")
logger.setLevel(logging.INFO)

load_dotenv()

server = AgentServer()


class Assistant(Agent):
    def __init__(self) -> None:
        # the persona is the avatar's own; these instructions add to it
        super().__init__(instructions="Help the user plan their day. Keep replies short.")

    @function_tool
    async def current_time(self) -> str:
        """The current time, in UTC."""
        return datetime.now(timezone.utc).strftime("%H:%M UTC")


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    avatar_id = os.environ["ATMEE_AVATAR_ID"]
    session = AgentSession(llm=atmee.realtime.RealtimeModel(avatar_id=avatar_id))

    # the face: found by the AvatarSession in the agent session, linked to the model
    avatar = atmee.AvatarSession(avatar_id=avatar_id)
    await avatar.start(session, room=ctx.room)

    await session.start(agent=Assistant(), room=ctx.room)


if __name__ == "__main__":
    cli.run_app(server)
