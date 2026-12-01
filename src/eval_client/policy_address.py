"""Validate a WebSocket policy URL and resolve its TCP address."""

import argparse
from urllib.parse import urlsplit


def policy_address(url: str) -> tuple[str, int]:
    error = "Expected a ws:// or wss:// policy URL with a hostname, no credentials, and no fragment"
    if any(character.isspace() for character in url):
        raise ValueError(error)
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError as exc:
        raise ValueError(error) from exc
    if (
        parsed.scheme not in ("ws", "wss")
        or not parsed.hostname
        or parsed.username is not None
        or "#" in url
        or port == 0
    ):
        raise ValueError(error)
    return parsed.hostname, port or (443 if parsed.scheme == "wss" else 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    try:
        print(*policy_address(parser.parse_args().url))
    except ValueError as exc:
        parser.error(str(exc))
