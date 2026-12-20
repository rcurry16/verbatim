# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Ask a model on any server with an OpenAI-style API. It can run on this Mac, such as oMLX, LM Studio or Ollama, or online.

live.py runs this file as a separate process, as it does claude.py. It reads the system and user messages as JSON from
stdin, and prints the answer. With --answer it prints the answer as it is written. The exit codes are in tidy.py. The server's own error goes to the terminal.

It prints the model's name when the server accepts the request, and what the call used at the end, if the server says.
Each is JSON between two of tidy.USAGE_MARK.
"""

import http.client
import json
import os
import re
import sys
import urllib.error
import urllib.request
from collections.abc import Iterable, Iterator

import tidy

MAX_TOKENS = 8000  # some servers stop at a few hundred unless told. Thinking counts towards it
TIMEOUT = 300  # seconds without a word from the server. A large model can take minutes to load
THINK = "<think>"


def print_usage(model: str, used: dict | None = None) -> None:
    """Print what the call has used as JSON, between two marks. Only the model is known until the server says."""
    used = used or {}
    counts = {
        "model": model,
        "input_tokens": used.get("prompt_tokens"),
        "cache_creation_input_tokens": 0 if used else None,
        "cache_read_input_tokens": 0 if used else None,
        "output_tokens": used.get("completion_tokens"),
    }
    print(tidy.USAGE_MARK + json.dumps(counts) + tidy.USAGE_MARK, end="", flush=True)


def without_thinking(texts: Iterable[str]) -> Iterator[str]:
    """Leave out a <think> block at the start. Some models write their thinking there, and some servers pass it on."""
    held, answering = "", False
    for text in texts:
        if not answering:
            held = re.sub(r"^\s*<think>.*?</think>", "", held + text, flags=re.DOTALL).lstrip()
            if not held or THINK.startswith(held) or held.startswith(THINK):
                continue
            answering, text = True, held
        yield text
    if not answering and held and not held.startswith(THINK):
        yield held


class NoRedirects(urllib.request.HTTPRedirectHandler):
    """Refuse a redirect, because the text and the key are meant only for the server that .env names."""

    def redirect_request(self, *args: object) -> None:
        return None


def send(body: dict) -> http.client.HTTPResponse:
    """Send the request to the server that .env names."""
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("TRANSCRIBE_MODEL_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    address = os.environ["TRANSCRIBE_MODEL_URL"].rstrip("/") + "/chat/completions"
    handlers: list[urllib.request.BaseHandler] = [NoRedirects()]
    if tidy.on_this_mac(address):
        handlers.append(urllib.request.ProxyHandler({}))  # a proxy set for the Mac would take the text off it
    request = urllib.request.Request(address, json.dumps(body).encode(), headers)
    return urllib.request.build_opener(*handlers).open(request, timeout=TIMEOUT)


def start(body: dict) -> http.client.HTTPResponse:
    """Send the request, and stop with an exit code if the server refuses it."""
    try:
        return send({**body, "max_tokens": MAX_TOKENS})
    except urllib.error.HTTPError as error:
        said, code = error.read().decode(errors="replace"), error.code
    if code == 400 and "max_completion_tokens" in said:  # OpenAI's newer models use this name
        try:
            return send({**body, "max_completion_tokens": MAX_TOKENS})
        except urllib.error.HTTPError as error:
            said, code = error.read().decode(errors="replace"), error.code
    print(f"The model server said {code}: {said[:2000]}", file=sys.stderr)
    if code == 404 or 300 <= code < 400:  # a redirect means the address is not quite right
        sys.exit(tidy.MODEL_MISSING)
    sys.exit(tidy.NO_KEY if code in {401, 403} else tidy.REJECTED)


def main() -> None:
    """Read the messages from stdin and print the model's answer."""
    system, user = json.load(sys.stdin)
    model = os.environ["TRANSCRIBE_MODEL"]
    used: dict | None = None
    finish = None
    streamed, other = False, ""  # whether a reply came in the form asked for, and anything else that came

    def words(reply: http.client.HTTPResponse) -> Iterator[str]:
        nonlocal used, finish, streamed, other
        for line in reply:
            data = line.removeprefix(b"data:").strip()
            if not line.startswith(b"data:"):
                other = (other + data.decode(errors="replace"))[:2000]
                continue
            streamed = True
            if data == b"[DONE]":
                finish = finish or "stop"
                continue
            chunk = json.loads(data)
            if chunk.get("error"):
                print(f"The model server said: {chunk['error']}", file=sys.stderr)
                sys.exit(tidy.REJECTED)
            used = chunk.get("usage") or used
            for choice in chunk.get("choices") or []:
                finish = choice.get("finish_reason") or finish
                if text := (choice.get("delta") or {}).get("content"):
                    yield text.replace(tidy.USAGE_MARK, "")

    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        with start({"model": model, "messages": messages, "stream": True, "stream_options": {"include_usage": True}}) as reply:
            print_usage(model)
            if sys.argv[1:] == ["--answer"]:
                for text in without_thinking(words(reply)):
                    print(text, end="", flush=True)
            else:  # a draft is read only when it is whole, so thinking with no <think> before it can go too
                print(re.sub(r"^.*?</think>\s*", "", "".join(without_thinking(words(reply))), flags=re.DOTALL), end="")
    except (OSError, http.client.HTTPException) as error:
        print(f"Could not reach the model server: {error}", file=sys.stderr)
        sys.exit(tidy.OFFLINE)
    if not streamed:
        print(f"The model server did not send a reply in the form Verbatim asked for: {other}", file=sys.stderr)
        sys.exit(tidy.MODEL_MISSING)
    if used:
        print_usage(model, used)
    if finish is None or finish == "error":
        print("The model server's reply stopped part way.", file=sys.stderr)
        sys.exit(tidy.REJECTED)
    if finish == "content_filter":
        sys.exit(tidy.REFUSED)
    if finish in {"length", "model_length"}:
        sys.exit(tidy.TOO_LONG)


if __name__ == "__main__":
    main()
