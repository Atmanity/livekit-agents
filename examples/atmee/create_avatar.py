"""Create an Atmee avatar from a portrait (v1), or a portrait and a voice sample (v2).

A v1 avatar is ready at once. A v2 avatar builds for about a minute or more; this waits for
it. Each file may be a path or an https:// URL.

Env: ATMEE_API_KEY.

Run:
    python create_avatar.py "Val" portrait.png
    python create_avatar.py "Val" portrait.png --voice sample.mp3 --engine v2
"""

import argparse
import asyncio

from dotenv import load_dotenv

from livekit.plugins import atmee

load_dotenv()


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name")
    parser.add_argument("portrait", help="a front-facing photo: path or https:// URL")
    parser.add_argument("--voice", help="a 10 to 60 second voice sample (needed for v2)")
    parser.add_argument("--engine", choices=["v1", "v2", "v2hd"], default="v1")
    args = parser.parse_args()

    async with atmee.AtmeeAPI() as api:
        avatar_id = await api.create_avatar(
            args.name, args.portrait, voice=args.voice, engine=args.engine
        )
        print(f"created {avatar_id}; waiting until it is ready")
        info = await api.wait_until_ready(avatar_id)
        print(f"ready: {info.avatar_id} ({info.engine or 'v1'})")


if __name__ == "__main__":
    asyncio.run(main())
