"""Create an Atmee avatar from a portrait (and, for v2, a voice sample).

    # v1: a talking head from one portrait, ready at once
    uv run create_avatar.py --name Val --image val.png

    # v2: moves as a whole; needs a 10 to 60 s voice sample, builds for a few minutes
    uv run create_avatar.py --name Val --image val.png --voice val.mp3 --engine v2

Each file may also be an https:// URL. Prints the avatar's id: use it as
``ATMEE_AVATAR_ID`` for the other examples. Building spends no credits.
"""

import argparse
import asyncio
import time

from dotenv import load_dotenv

from livekit.plugins import atmee

load_dotenv()


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--name", required=True)
    parser.add_argument("--image", required=True, help="portrait: a file or an https:// URL")
    parser.add_argument("--voice", help="voice sample, 10 to 60 s (required for v2)")
    parser.add_argument("--engine", choices=["v1", "v2", "v2hd"], default="v1")
    args = parser.parse_args()

    async with atmee.AtmeeAPI() as client:  # ATMEE_API_KEY from the environment
        started = time.monotonic()
        avatar_id = await client.create_avatar(
            args.name, args.image, voice=args.voice, engine=args.engine
        )
        print(f"created {avatar_id}; waiting until it is ready...")
        # raises AtmeeAvatarNotReadyError if the build fails or needs you in the studio
        info = await client.wait_until_ready(avatar_id)
        print(
            f"ready in {time.monotonic() - started:.0f} s: {info.name} "
            f"({info.engine}, {info.kind})\n\nATMEE_AVATAR_ID={avatar_id}"
        )


if __name__ == "__main__":
    asyncio.run(main())
