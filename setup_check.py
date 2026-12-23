"""Say what is set up on this Mac, for live.py: the steps in SETUP.md, and the models and helpers they install.

It only looks. It loads no model, installs nothing and does not use the network.
"""

import contextlib
import os
import subprocess
from pathlib import Path

import tidy

HERE = Path(__file__).parent
MODEL_ID = "CohereLabs/cohere-transcribe-2.0-nano"
MODEL_FILE = "model.safetensors"  # the largest file of the model, so a download that stopped early lacks it
SPEAKER_MODEL_ID = "pyannote/speaker-diarization-community-1"
LANGUAGE = "en"  # used unless TRANSCRIBE_LANGUAGE is set, for example in .env
CALL_AUDIO_APP = HERE / "call_audio" / "CallAudio.app"
TITLE_WRITER = HERE / "title_writer" / "TitleWriter"
TITLE_CHECK_TIMEOUT = 10  # seconds for the title helper to say whether the model is ready


def chosen_language() -> str:
    """Return the code of the language people speak. load_env passes on what .env sets."""
    return os.environ.get("TRANSCRIBE_LANGUAGE") or LANGUAGE


def model_ready(model: str, file: str) -> bool:
    """Say whether a model has been downloaded, so it can be used without the network. The file is one of its files."""
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache(model, file), str)


def speaker_model_ready() -> bool:
    """Say whether the speaker model has been downloaded, so speakers can be labelled without the network."""
    return model_ready(SPEAKER_MODEL_ID, "config.yaml")


def packages_ready(script: str) -> bool:
    """Say whether a script's packages are installed, so live.py can run it without the network. Changes nothing."""
    command = ["uv", "sync", "--offline", "--check", "--script", str(HERE / script)]
    return subprocess.run(command, capture_output=True, check=False).returncode == 0


def macos_version() -> int:
    """Return the first number of this Mac's macOS version, such as 26."""
    # Python's own answer can be an older number, which macOS gives programs that were built before it
    version = subprocess.run(["sw_vers", "-productVersion"], capture_output=True, text=True, check=True).stdout
    return int(version.split(".")[0])


def title_state() -> str:
    """Say whether titles can be written on this Mac, as a line of the set-up report. It writes no title."""
    if macos_version() < 26:
        return "not available. It needs macOS 26 or later."
    language, said = chosen_language(), ""
    with contextlib.suppress(OSError, subprocess.TimeoutExpired):  # it is not built, or does not run
        command = [str(TITLE_WRITER), "--check", language]
        said = subprocess.run(command, capture_output=True, text=True, timeout=TITLE_CHECK_TIMEOUT, check=False).stdout.strip()
    states = {
        "ready": "done",
        "off": "not done. Still to do: turn on Apple Intelligence in System Settings.",
        "waiting": "not done. Still to do: wait for this Mac to download Apple's model, then run this again.",
        "language": f'not available. Apple\'s model does not know the language "{language}".',
        "unavailable": "not available. This Mac cannot run Apple's model.",
    }
    return states.get(said, "not done. Still to do: run `./title_writer/build.sh`.")


def check_setup() -> tuple[str, bool]:
    """Return a report on steps 1 to 6 in SETUP.md, and whether step 1, the only one needed, is done.

    Each step is a line that says done, or what is still to do. It only reports. It loads no model and installs
    nothing. It does not check that the model answers, because that can be billed, or that Claude is connected in step 5.
    """
    model = tidy.chosen_model()
    download = "run `uvx --from huggingface_hub hf download {}`"
    steps = [
        (
            "Transcribe",
            [
                (packages_ready("transcribe.py"), "run `uv sync --script transcribe.py`"),
                (model_ready(MODEL_ID, MODEL_FILE), download.format(MODEL_ID)),
            ],
        ),
        ("Label speakers", [(speaker_model_ready(), "follow step 2 in SETUP.md")]),
        ("Record an app", [((CALL_AUDIO_APP / "Contents" / "MacOS" / "CallAudio").exists(), "run `./call_audio/build.sh`")]),
        (
            "Connect a model",
            [
                (model is not None, "add a key, or the address and name of a model, as step 4 in SETUP.md says"),
                (not model or model.script != "claude.py" or packages_ready("claude.py"), "run `uv sync --script claude.py`"),
            ],
        ),
        ("Search from Claude", [(packages_ready("mcp_server.py"), "follow step 5 in SETUP.md")]),
    ]
    lines = []
    for number, (title, checks) in enumerate(steps, 1):
        todo = ", then ".join(fix for done, fix in checks if not done)
        state = f"not done. Still to do: {todo}." if todo else "done"
        lines.append(f"{number}. {title}: {state}")
    lines.append(f"{len(steps) + 1}. Write titles: {title_state()}")
    lines.append(f"Language: {chosen_language()}")
    lines.append(f"Model: {model.name}, through {model.place}" if model else "Model: none")
    return "\n".join(lines), all(done for done, _ in steps[0][1])
