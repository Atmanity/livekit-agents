"""A voice agent with an Atmee avatar: your agent's speech drives the avatar's face.

Works with any Atmee avatar, v1 (a talking head from one portrait) or v2 (moves as
a whole). Your agent keeps its own speech recognition, model and voice; the avatar
joins the room and speaks the agent's audio with lips in sync. The user can talk or
type: typed messages (LiveKit's ``lk.chat``) are answered the same way, out loud.

The model writes the avatar's emotions and gestures into its replies as tags, as in
text mode; the agent takes them out of what is said and shown, and passes them to
``AvatarSession.set_emotion`` and ``AvatarSession.gesture``. Unlike a tool call, a tag
needs no second model call before the reply is spoken.

The session is set up for the shortest wait between the user's last word and the
avatar's first: see the comments in ``entrypoint``.

    ATMEE_API_KEY=sk_atmee_... ATMEE_AVATAR_ID=... uv run avatar_agent.py dev

For a v2 avatar, lip sync is best when the agent speaks with the voice the avatar
was built with: set ``TTS_VOICE`` to a clone of it (a Cartesia voice id here).
"""

import logging
import os
import re
from collections.abc import AsyncGenerator, AsyncIterable, Callable

from dotenv import load_dotenv

from livekit import rtc
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    ConversationItemAddedEvent,
    JobContext,
    ModelSettings,
    TurnHandlingOptions,
    cli,
    inference,
)
from livekit.agents.llm import ChatMessage
from livekit.plugins import atmee

logger = logging.getLogger("atmee-avatar-agent")

load_dotenv()

# a Cartesia voice; for a v2 avatar, use a clone of the voice it was built with
DEFAULT_VOICE = "9626c31c-bec5-4cca-baa8-f8ba9e84c8bc"

# How the model writes the avatar's expressions: the same tags as text mode.
# Each new emotion or gesture makes the avatar's renderer prepare a new prompt,
# which slows the next replies' start: they are asked for only when they matter.
TAGS = (
    "You have a face. Only when your mood clearly changes, write <emotion:NAME> where it "
    f"does, NAME being one of: {', '.join(atmee.EMOTIONS)}; it holds until the next one, so "
    "do not repeat it. Now and then, when a gesture adds something, write "
    "<gesture:WHAT:SECONDS> just before the words it goes with, WHAT being a few words "
    "(waves hello, nods slowly) and SECONDS 1 to 5; most replies have none. These tags are "
    "never spoken."
)

_TAG = re.compile(r"<(emotion|gesture):([^<>]*)>\s*")
_KINDS = ("emotion:", "gesture:")


async def _without_tags(
    text: AsyncIterable[str], on_tag: Callable[[str, str], None] | None = None
) -> AsyncGenerator[str, None]:
    """``text`` without its tags, passing each one to ``on_tag``. A tag may be
    split across chunks: what may be the start of one is held back."""

    pending = ""
    after_tag = False  # the spaces after a tag go with it, in whichever chunk they come
    async for chunk in text:
        pending += chunk
        if after_tag:
            pending = pending.lstrip()
            if not pending:
                continue
            after_tag = False
        kept, end = [], 0
        for match in _TAG.finditer(pending):
            kept.append(pending[end : match.start()])
            end = match.end()
            if on_tag is not None:
                on_tag(match.group(1), match.group(2))
        after_tag = 0 < end == len(pending)
        pending = "".join(kept) + pending[end:]
        cut = pending.rfind("<")
        head = pending[cut + 1 :] if cut != -1 else ""
        if cut != -1 and len(head) < 220 and any(k.startswith(head[:8]) for k in _KINDS):
            out, pending = pending[:cut], pending[cut:]
        else:
            out, pending = pending, ""
        if out:
            yield out
    if pending:
        yield pending


class Assistant(Agent):
    def __init__(self, avatar: atmee.AvatarSession) -> None:
        super().__init__(
            instructions="You are a friendly assistant. Keep your answers to a sentence or "
            "two, and speak naturally: no lists, markdown or emojis. " + TAGS,
        )
        self._avatar = avatar
        self._emotion: str | None = None

    def _show(self, kind: str, value: str) -> None:
        try:
            if kind == "emotion":
                if value.strip() != self._emotion:  # the one shown already holds
                    self._avatar.set_emotion(value.strip())
                    self._emotion = value.strip()
                return
            what, _, seconds = value.rpartition(":")
            try:
                self._avatar.gesture(what.strip(), seconds=float(seconds))
            except ValueError:
                self._avatar.gesture(value.strip())  # no usable length: the default
        except ValueError as e:
            logger.debug("ignoring an avatar tag", extra={"tag": f"{kind}:{value}", "error": e})

    async def tts_node(
        self, text: AsyncIterable[str], model_settings: ModelSettings
    ) -> AsyncGenerator[rtc.AudioFrame, None]:
        # the voice never says the tags
        async for frame in Agent.default.tts_node(self, _without_tags(text), model_settings):
            yield frame

    async def transcription_node(
        self, text: AsyncIterable[str], model_settings: ModelSettings
    ) -> AsyncGenerator[str, None]:
        # This node runs only for a reply that is spoken (not for a preemptive one
        # that was dropped), so its tags are the ones shown. Captions and the chat
        # history get the reply without them.
        async for delta in Agent.default.transcription_node(
            self, _without_tags(text, self._show), model_settings
        ):
            yield delta


server = AgentServer()


# named, so it joins only the rooms it is dispatched to
@server.rtc_session(agent_name="atmee-avatar")
async def entrypoint(ctx: JobContext) -> None:
    session: AgentSession = AgentSession(
        stt=inference.STT("deepgram/nova-3", language="en"),
        # LiveKit Inference's most optimized model: about 0.3 s to its first token,
        # and it writes the tags.
        llm=inference.LLM("google/gemma-4-31b-it"),
        # Sonic 3.5 started its audio a little sooner than Sonic 3 when measured.
        tts=inference.TTS("cartesia/sonic-3.5", voice=os.getenv("TTS_VOICE", DEFAULT_VOICE)),
        turn_handling=TurnHandlingOptions(
            # The turn detector's floor after the user stops (0.3 s by default):
            # lower answers sooner, and cuts in more often on a user who pauses.
            endpointing={"min_delay": 0.2},
            # The reply's words and its audio are both made while the turn is still
            # being confirmed. A reply dropped because the user went on is never
            # played, but its synthesis is still paid for.
            preemptive_generation={"enabled": True, "preemptive_tts": True},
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
