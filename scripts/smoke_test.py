"""Check the gateway and print a real generation response."""

import argparse
import sys

import httpx


def smoke_test(client: httpx.Client) -> str:
    for path in ("/healthz", "/readyz"):
        client.get(path).raise_for_status()
    response = client.post(
        "/v1/generate",
        json={
            "prompt": "In one short sentence, explain what a CPU cache does.",
            "max_tokens": 48,
            "temperature": 0.0,
        },
    )
    response.raise_for_status()
    payload = response.json()
    text = payload.get("text") if isinstance(payload, dict) else None
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Gateway returned no generated text")
    return text.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    try:
        with httpx.Client(
            base_url=args.url, timeout=httpx.Timeout(150.0, connect=5.0)
        ) as client:
            print(smoke_test(client))
    except (httpx.HTTPError, httpx.InvalidURL, ValueError) as error:
        print(f"Smoke test failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
