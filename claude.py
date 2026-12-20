# /// script
# requires-python = ">=3.11"
# dependencies = ["anthropic==2.18.0"]
# ///
"""Ask Claude for a draft or an answer. The transcript and notes are sent to Anthropic.

live.py runs this file as a separate process, as it does model_server.py. It reads the system and user messages as JSON
from stdin and prints Claude's answer. The exit codes are in tidy.py.

With --answer it answers the user's own question about a session, and prints the answer as it is written.

Each way it prints what the call used so far when Claude starts to reply, and the total at the end, so live.py can
record a call that is cut short. Each is JSON between two of tidy.USAGE_MARK.
"""

import json
import sys

import anthropic
from anthropic.types.beta import BetaMessage, BetaOutputConfigParam, BetaTextBlockParam

import tidy

MODEL_ID = tidy.claude_model()
MAX_TOKENS = 16000  # thinking counts towards this, as well as the answer
ANSWER_MAX_TOKENS = 4000  # the prompt asks for under about 400 words


def print_usage(message: BetaMessage, finished: bool) -> None:
    """Print what a call has used as JSON, between two marks. The output is not known until the reply has finished."""
    used = {
        "model": message.model,  # the API may have used another model, so not MODEL_ID
        "input_tokens": message.usage.input_tokens,
        "cache_creation_input_tokens": message.usage.cache_creation_input_tokens or 0,
        "cache_read_input_tokens": message.usage.cache_read_input_tokens or 0,
        "output_tokens": message.usage.output_tokens if finished else None,
    }
    print(tidy.USAGE_MARK + json.dumps(used) + tidy.USAGE_MARK, end="", flush=True)


def main() -> None:
    """Read the messages from stdin and print Claude's answer."""
    system, user = json.load(sys.stdin)
    if not tidy.has_credentials():  # without a key or a sign-in the SDK fails with a plain TypeError
        sys.exit(tidy.NO_KEY)
    answering = sys.argv[1:] == ["--answer"]
    client = anthropic.Anthropic()
    # Low effort starts an answer in under a second. The system message holds any reference files, so it is cached, and a
    # second question within five minutes reads them faster and for less
    cached: BetaTextBlockParam = {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
    config: BetaOutputConfigParam = {"effort": "low" if answering else "medium"}
    try:
        with client.beta.messages.stream(
            model=MODEL_ID,
            max_tokens=ANSWER_MAX_TOKENS if answering else MAX_TOKENS,
            system=[cached] if answering else system,
            messages=[{"role": "user", "content": user}],
            output_config=config,
            # If Claude declines, the API tries another model in the same request
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        ) as stream:
            for event in stream:
                if event.type == "message_start":
                    print_usage(event.message, finished=False)
                elif event.type == "text" and answering:
                    print(event.text.replace(tidy.USAGE_MARK, ""), end="", flush=True)
            message: BetaMessage = stream.get_final_message()
    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError):
        sys.exit(tidy.NO_KEY)
    except anthropic.APIConnectionError:
        sys.exit(tidy.OFFLINE)
    if not answering and message.stop_reason != "refusal":
        print("".join(block.text for block in message.content if block.type == "text").replace(tidy.USAGE_MARK, ""), end="")
    # Before the exit codes, because a reply that was refused or cut short is still billed
    print_usage(message, finished=True)
    if message.stop_reason == "refusal":
        sys.exit(tidy.REFUSED)
    if message.stop_reason == "max_tokens":
        sys.exit(tidy.TOO_LONG)


if __name__ == "__main__":
    main()
