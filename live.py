# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "transformers[torch,audio] @ git+https://github.com/huggingface/transformers@39bae62e69e3d9414f6bbe397c6c7feddd8efeb7",
#   "starlette",
#   "uvicorn",
#   "websockets",
# ]
# ///
"""Transcribe your microphone, an app's sound, or both, live in the browser."""

import asyncio
import contextlib
import csv
import io
import itertools
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import wave
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import uvicorn
from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from starlette.routing import Route, WebSocketRoute
from starlette.types import ASGIApp, Receive, Scope, Send
from starlette.websockets import WebSocket, WebSocketDisconnect

import setup_check
import tidy
from live_session import SAMPLE_RATE, LiveTrack, Paragraph, Segment, Transcribe, Word, ends_sentence, group_paragraphs
from models import (
    REFERENCE_TYPES,
    UNKNOWN,
    AnswerError,
    Ask,
    Generate,
    Usage,
    build_question_prompt,
    format_answer,
    format_cost,
    format_total,
    format_usage,
    read_record,
    read_reference,
    run_answer,
    run_tidy,
)
from sessions import FILE_TYPES, NAME_PATTERN, RECORDING, audio_path, needs_title, session_kind, title_sample

TRANSCRIPT_MODE = "verbatim"
PORT = 8778
ORIGIN = f"http://localhost:{PORT}"
HERE = Path(__file__).parent
MODES = {"me", "call", "listen"}  # your microphone, your microphone and an app, an app only
MAX_GAP = 0.5  # seconds a stream can fall behind before the gap is filled with silence
TITLE_TIMEOUT = 30  # seconds for Apple's model to write a title. It takes 2 to 8
FILE_TIMEOUT = 1800  # seconds. A 16-minute recording takes about 25 with speakers
TRACKS = {"you", "them", "file"}  # the microphone, the app, an uploaded file
NAME_MAX = 40  # characters in a speaker's name
SAVED = {"transcript": "", "tidy": "-tidy"}  # the files the page can show in Finder, and how each one's name ends
TRASH = Path("/usr/bin/trash")  # it comes with macOS 15

USAGE_HEADER = (
    "Time,Session,Call,Model,Input tokens,Cache write tokens,Cache read tokens,Output tokens,Estimated cost (USD)\n"
)

TranscribeAny = Callable[[np.ndarray, bool, bool], tuple[str, list[Word]]]
"""Takes audio, whether to time each word, and whether to drop filler words and repeats. Returns the text and words."""

WriteTitle = Callable[[str], Awaitable[str]]
"""Takes part of a transcript. Returns a title, or nothing if there is none. It may hold several lines."""

TranscribeFile = Callable[[Path, bool, bool], Awaitable[list[Segment]]]
"""Takes an audio file, whether to label speakers, and whether to drop filler words. Returns its sentences, or raises
FileError."""


class FileError(Exception):
    """A file could not be transcribed. The message tells the user what to do."""


class FileTooLong(FileError):
    """Transcribing a file was stopped for taking too long."""


class NameProblem(Exception):
    """A speaker cannot be given a name. The message tells the user what to do."""


def load_transcriber() -> TranscribeAny:
    """Load the model and return a function that transcribes one clip at a time."""
    import torch
    from huggingface_hub import snapshot_download
    from jinja2 import TemplateError
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    path = snapshot_download(setup_check.MODEL_ID)
    processor = AutoProcessor.from_pretrained(path)
    language = setup_check.chosen_language()
    try:
        # Before the model loads, so a wrong code is reported in a second or two. The processor's template refuses it
        processor.apply_transcription_request(np.zeros(SAMPLE_RATE, dtype=np.float32), language=language)
    except TemplateError as problem:
        fix = "Change TRANSCRIBE_LANGUAGE in .env, or in the terminal if you set it there, then start live.py again."
        sys.exit(tidy.language_error(language, problem, fix))
    model = AutoModelForSpeechSeq2Seq.from_pretrained(path, device_map="auto")
    lock = threading.Lock()

    def transcribe(audio: np.ndarray, timestamps: bool, clean: bool) -> tuple[str, list[Word]]:
        mode = "clean" if clean else TRANSCRIPT_MODE
        with lock, torch.inference_mode():
            inputs = processor.apply_transcription_request(audio, language=language, transcript_mode=mode)
            inputs = inputs.to(model.device, dtype=model.dtype)
            chunks = inputs["audio_chunk_index"]
            if not timestamps:
                outputs = model.generate(**inputs)
                return processor.decode(outputs, skip_special_tokens=True, audio_chunk_index=chunks)[0], []
            outputs = model.generate(**inputs, return_alignment_logits=True)
            text = processor.decode(outputs.sequences, skip_special_tokens=True, audio_chunk_index=chunks)[0]
            timed = processor.align_word_timestamps(
                [text], outputs.alignment_logits, inputs["attention_mask"], language=language, audio_chunk_index=chunks
            )[0]
            return text, [Word(word["text"], *word["timestamp"]) for word in timed["chunks"]]

    transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), True, False)  # the first run is slow, so get it over with
    return transcribe


class Stream:
    """One source of sound: saves it to a WAV file and passes it to a LiveTrack.

    Gaps are filled with silence, so every stream keeps time with the session clock.
    """

    def __init__(self, speaker: str, transcribe: Transcribe, path: Path):
        self.track = LiveTrack(speaker, transcribe)
        self.heard = False
        self._level = 0.0
        self._received = 0
        self._stopped = False
        self._wav = wave.open(str(path), "wb")  # noqa: SIM115 (stop() closes it)
        self._wav.setnchannels(1)
        self._wav.setsampwidth(2)
        self._wav.setframerate(SAMPLE_RATE)

    def feed(self, samples: np.ndarray) -> None:
        """Save and transcribe 16 kHz mono audio. Ignored once the stream has stopped."""
        if self._stopped or not len(samples):
            return
        self._received += len(samples)
        self._level = max(self._level, float(np.abs(samples).max()))
        self.heard = self.heard or self._level > 0
        # writeframes keeps the file's length up to date, so it still plays after a crash
        self._wav.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
        self.track.feed(samples)

    def take_level(self) -> float:
        """Return the loudest sound since the last call, from 0 to 1."""
        level, self._level = self._level, 0.0
        return level

    def fill_gap(self, elapsed: float) -> None:
        """Add silence if less audio has arrived than the seconds elapsed."""
        behind = int(elapsed * SAMPLE_RATE) - self._received
        if behind > MAX_GAP * SAMPLE_RATE:
            self.feed(np.zeros(behind, dtype=np.float32))

    def stop(self) -> None:
        """Close the WAV file and let the track commit what it has."""
        if not self._stopped:
            self._stopped = True
            self._wav.close()
            self.track.stop()

    async def transcribe(self) -> None:
        """Run the track until it finishes."""
        while not self.track.finished:
            if not await asyncio.to_thread(self.track.step):
                await asyncio.sleep(0.05)


@contextlib.asynccontextmanager
async def capture_call(bundle_id: str, stream: Stream) -> AsyncIterator[None]:
    """Feed an app's sound to the stream, using the CallAudio helper.

    macOS gives the helper silence unless it runs as its own app, so `open` starts it and it
    sends the sound back over a socket. It quits when the socket closes.
    """
    connections: list[asyncio.StreamWriter] = []

    async def receive(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        connections.append(writer)
        with contextlib.suppress(asyncio.IncompleteReadError, ConnectionError):
            while True:
                stream.feed(np.frombuffer(await reader.readexactly(4 * 320), dtype=np.float32))

    with tempfile.TemporaryDirectory() as folder:
        path = f"{folder}/call.sock"
        server = await asyncio.start_unix_server(receive, path)
        try:
            opener = await asyncio.create_subprocess_exec(
                "open", "-g", "-n", str(setup_check.CALL_AUDIO_APP), "--args", bundle_id, path
            )
            if await opener.wait() != 0:
                raise RuntimeError("Could not start CallAudio.app")
            yield
        finally:
            server.close()
            for writer in connections:
                writer.close()


def format_transcript(paragraphs: list[Paragraph], started: datetime, source: str = "") -> str:
    """Return the committed text as markdown, with a time and any speaker name on each paragraph.

    The source is the name of the file it came from, if any.
    """
    lines = [f"# Transcript{f' of {source}' if source else ''}, {tidy.format_date(started)}"]
    lines += [format_paragraph(paragraph) for paragraph in paragraphs if paragraph.final]
    return "\n\n".join(lines) + "\n"


def format_paragraph(paragraph: Paragraph) -> str:
    """Return a paragraph's committed text as one line of a transcript, with its time and any speaker name."""
    name = f"{paragraph.speaker}: " if paragraph.speaker else ""
    return f"{tidy.format_clock(paragraph.start)} {name}{paragraph.final}"


def replace_app_text(text: str, said: list[Segment], microphone: bool) -> tuple[str, list[Paragraph]]:
    """Return a saved transcript with what was said in the app in place of its paragraphs, and the paragraphs for the page.

    Everything else stays as the file has it: the heading, what You said, and any line the user added or renamed.
    The app's paragraphs are the ones marked Them or Speaker 1, 2 and so on. In a session with no microphone and no
    paragraph marked You or Them, they are every paragraph that starts with a time, because Listen saves no names.
    Names the user gave on the page go too, with the line that lists them, because the voices are numbered afresh.
    """
    named = "".join(f"|{re.escape(name)}" for name in tidy.speaker_names(text))
    text = tidy.SPEAKERS_LINE.sub("", text)
    call = microphone or bool(re.search(r"^\[\d+:\d\d:\d\d\] (?:You|Them): ", text, re.MULTILINE))
    kept: list[tuple[int, str]] = []  # the whole second each kept block belongs to, and its text
    replies: list[Segment] = []  # when You spoke, so the app's text is cut there as it was in the session
    app_first: dict[int, bool] = {}  # whether the app's paragraph came first in a second, as the session saved it
    second = -1  # so the heading stays first
    for block in re.split(r"\n\s*\n", text.strip()):
        lines, at = [], None
        for line in block.split("\n"):  # by line, so a note typed straight under the app's paragraph is kept
            timed = re.match(rf"\[(\d+):(\d\d):(\d\d)\] (?:(Them|Speaker \d+{named}): )?", line)
            if timed:
                hours, minutes, seconds, speaker = timed.groups()
                second = int(hours) * 3600 + int(minutes) * 60 + int(seconds)
                from_app = bool(speaker) if call else True
                app_first.setdefault(second, from_app)
                if from_app:
                    continue
                at = second if at is None else at
                # A block starts about half a second before its first word, and its saved time is rounded down
                replies.append(Segment("You", second + 1, second + 1, "", True))
            lines.append(line)
        if lines:
            kept.append((second if at is None else at, "\n".join(lines)))
    found = [paragraph for paragraph in group_paragraphs([*replies, *said]) if paragraph.final]
    # A saved time is a whole second, so paragraphs that start in the same second keep the order the session gave them.
    # sorted() is stable, so blocks with the same rank stay in the order they were in
    blocks: list[tuple[int, int, str, Paragraph | None]] = [
        *((second, 2 if app_first.get(second) else 0, block, None) for second, block in kept),
        *((int(paragraph.start), 1, format_paragraph(paragraph), paragraph) for paragraph in found),
    ]
    blocks.sort(key=lambda block: block[:2])
    shown: list[Paragraph] = []
    for _, _, block, paragraph in blocks:
        if paragraph:
            shown.append(paragraph)
        else:  # a block with no time, such as the heading, is not shown
            shown += [Paragraph(line.speaker, line.start, line.start, line.text, "") for line in tidy.read_transcript(block)[:1]]
    return "\n\n".join(block for _, _, block, _ in blocks) + "\n", shown


def saved_paragraphs(text: str) -> list[Paragraph]:
    """Return a saved transcript's paragraphs for the page to show. The file has no end times, so each ends where it starts."""
    return [Paragraph(line.speaker, line.start, line.start, line.text, "") for line in tidy.read_transcript(text)]


def name_speaker(text: str, old: str, new: str) -> str:
    """Return a saved transcript with a speaker renamed on every line, and listed on a line of its own.

    Raises NameProblem if the name cannot be used.
    """
    new = " ".join(new.split())
    speakers = {line.speaker for line in tidy.read_transcript(text)}
    if old not in speakers - {"", "You"}:
        raise NameProblem(f"{old} is not in the saved transcript any more. Open the session again.")
    if not new or len(new) > NAME_MAX or re.search("[:,]", new):
        raise NameProblem(f"Use a name of 1 to {NAME_MAX} characters, with no colon or comma.")
    if new in {"You", "Them"} or tidy.NUMBERED.fullmatch(new):
        raise NameProblem(f'"{new}" is a label Verbatim uses. Choose another name.')
    if new in speakers - {old}:
        raise NameProblem(f"Someone else in this session is called {new}. Choose another name.")
    names = [*(name for name in tidy.speaker_names(text) if name != old), new]
    text = re.sub(rf"^(\[\d+:\d\d:\d\d\] ){re.escape(old)}: ", lambda found: f"{found[1]}{new}: ", text, flags=re.MULTILINE)
    line = f"Speakers named in Verbatim: {', '.join(names)}"
    if tidy.SPEAKERS_LINE.search(text):
        return tidy.SPEAKERS_LINE.sub(lambda _: line, text, count=1)
    first = re.search(r"^\[\d+:\d\d:\d\d\] ", text, re.MULTILINE)
    at = first.start() if first else 0
    return f"{text[:at]}{line}\n\n{text[at:]}"


def save(path: Path, text: str) -> None:
    """Replace a file in one step, so a crash cannot leave it half written. Its folder may have been moved."""
    path.parent.mkdir(exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def read_chosen(sent: dict) -> list[tuple[str, str]]:
    """Return the name and text of the file chosen on the page, if any. Raises an error if the page's message is malformed."""
    chosen = sent.get("file")
    # The name goes in the prompt and the record, so it must be one line
    return [(" ".join(Path(chosen["name"]).name.split()), chosen["text"].strip())] if chosen else []


def log_usage(path: Path, name: str, call: str, usage: Usage) -> None:
    """Add a row to the log of every call to a model: the session, the kind of call, and what it used and cost.

    If the row cannot be written, the terminal says why. The user still gets their answer.
    """
    row = io.StringIO()
    cells = [f"{datetime.now():%Y-%m-%d %H:%M:%S}", name, call, *asdict(usage).values(), format_cost(usage)]
    csv.writer(row, lineterminator="\n").writerow("unknown" if cell is None else cell for cell in cells)
    try:
        text = path.read_text() if path.exists() else ""
        if text and not text.endswith("\n"):  # the user may have edited it
            text += "\n"
        save(path, (text or USAGE_HEADER) + row.getvalue())
    except (OSError, UnicodeError) as error:
        print(f"Could not add a row to {path.name}: {error}", file=sys.stderr, flush=True)


def sent_files(files: list[tuple[str, str]]) -> dict[str, str]:
    """Return a header that tells the page which files were sent. JSON keeps any name within plain ASCII."""
    return {"X-Files": json.dumps([name for name, _ in files])}


def sentences(words: list[dict]) -> list[Segment]:
    """Group timed words from transcribe.py into sentences, starting a new one at each change of speaker."""
    found: list[Segment] = []
    ended = True
    for word in words:
        text, speaker = word["text"], word["speaker"]
        timed = Word(text, word["start"], word["end"])
        if ended or found[-1].speaker != speaker:
            found.append(Segment(speaker, timed.start, timed.end, text, True, (timed,)))
        else:
            last = found[-1]
            found[-1] = replace(last, end=timed.end, text=f"{last.text} {text}", words=(*last.words, timed))
        ended = ends_sentence(text)
    return found


async def run_transcribe(path: Path, speakers: bool, clean: bool) -> list[Segment]:
    """Run transcribe.py on a file as its own process, so its models' memory is freed when it ends.

    Never uses the network, so the models must already be downloaded.
    """
    process = await asyncio.create_subprocess_exec(
        *("uv", "run", "--offline", "--quiet", "--script", str(HERE / "transcribe.py"), str(path), "--json"),
        *(["--speakers"] if speakers else []),
        *(["--clean"] if clean else []),
        stdout=asyncio.subprocess.PIPE,
        env={**os.environ, "HF_HUB_OFFLINE": "1"},
    )
    try:
        async with asyncio.timeout(FILE_TIMEOUT):
            output, _ = await process.communicate()
    except TimeoutError:
        raise FileTooLong("Transcribing took too long. Try a shorter file.") from None
    finally:
        if process.returncode is None:
            process.terminate()  # uv passes this on to transcribe.py
            await process.wait()
    failed = FileError(
        "Could not transcribe the file. Check that it plays, then try again. If it still fails, repeat the "
        "set-up steps in SETUP.md. The terminal running live.py shows the error."
    )
    lines = output.decode().splitlines()
    if process.returncode or not lines:
        raise failed
    try:
        return sentences(json.loads(lines[-1]))
    except (ValueError, KeyError, TypeError):
        raise failed from None


async def write_title(text: str) -> str:
    """Write a title with Apple's model on this Mac, using the TitleWriter helper. Returns nothing if that fails.

    The user did not ask for a title, so the terminal says why there is none, and the page does not.
    """
    if not setup_check.TITLE_WRITER.exists():  # it is an optional step
        return ""
    process = await asyncio.create_subprocess_exec(
        setup_check.TITLE_WRITER, setup_check.chosen_language(), stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE
    )
    try:
        async with asyncio.timeout(TITLE_TIMEOUT):
            output, _ = await process.communicate(text.encode())
    except TimeoutError:
        print("No title was written: Apple's model took too long.", file=sys.stderr, flush=True)
        return ""
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    return "" if process.returncode else output.decode(errors="replace")


async def title_session(folder: Path, name: str, write: WriteTitle) -> str:
    """Write a title for a session and save it in its transcript. Returns the title, or nothing if there is none.

    The transcript is read again after the wait, so changes made meanwhile are kept, and one that has gone stays gone.
    """
    path = folder / f"{name}.md"
    try:
        title = tidy.clean_title(await write(title_sample(path.read_text())))
        if not title or not path.exists():
            return ""
        save(path, tidy.set_title(path.read_text(), tidy.TITLE_WRITTEN, title))
    except (OSError, UnicodeError) as error:
        print(f"Could not write a title for {path.name}: {error}", file=sys.stderr, flush=True)
        return ""
    return title


async def title_earlier(folder: Path) -> None:
    """Write a title for each saved session that needs one, newest first, and print it."""
    names = sorted((path.stem for path in folder.glob("*.md") if re.fullmatch(NAME_PATTERN, path.stem)), reverse=True)
    wanted = [name for name in names if needs_title(folder, name)]
    for name in wanted:
        title = await title_session(folder, name, write_title)
        when = tidy.format_date(datetime.strptime(name, "%Y-%m-%d-%H%M%S"))
        print(f"{when}: {title or 'no title was written, so it keeps its first words'}", flush=True)
    if not wanted:
        print("No session needs a title.")


def load_env(path: Path) -> None:
    """Set the variables in an env file, such as ANTHROPIC_API_KEY or TRANSCRIBE_LANGUAGE. Ones already set in the terminal are kept.

    Each line is NAME=value. Blank lines and lines starting with # are skipped. The scripts live.py runs see them too.
    """
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        name, equals, value = line.strip().removeprefix("export ").partition("=")
        if equals and name.strip() and not name.startswith("#"):
            os.environ.setdefault(name.strip(), value.strip().strip("\"'"))


def show_in_finder(path: Path) -> None:
    """Open Finder with the file selected."""
    subprocess.run(["open", "-R", str(path)], check=True)


def move_to_trash(paths: list[Path]) -> Path | None:
    """Move files to the Trash in this order. Returns the first that could not be moved, and leaves those after it.

    Raises FileNotFoundError if this Mac has no trash command.
    """
    subprocess.run([TRASH, "-s", *paths], check=False)  # it prints any error in the terminal
    return next((path for path in paths if path.exists()), None)


class Working:
    """Counts the requests that run for each session, until the last word of the reply has been sent."""

    def __init__(self, app: ASGIApp, running: Counter[str]) -> None:
        self.app, self.running = app, running

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        name = Request(scope).query_params.get("name", "")
        self.running[name] += 1
        try:
            await self.app(scope, receive, send)
        finally:
            self.running[name] -= 1


async def unless_gone(request: Request, work: Coroutine[None, None, str]) -> str | None:
    """Wait for some work and return its result. If the page stops listening first, stop the work and return None."""
    task = asyncio.create_task(work)
    try:
        while not task.done():
            await asyncio.wait([task], timeout=0.5)
            if not task.done() and await request.is_disconnected():
                return None
        return task.result()
    finally:
        if not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task


def session_name(request: Request) -> str:
    """Return the session a request is about. Refuses other websites, and names that could leave the folder."""
    # Any website can try to send to this port, so only accept our own page
    if request.headers.get("origin") != ORIGIN:
        raise HTTPException(403)
    name = request.query_params.get("name", "")
    if not re.fullmatch(NAME_PATTERN, name):
        raise HTTPException(400)
    return name


def create_app(
    transcribe: TranscribeAny,
    write: Generate,
    transcribe_file: TranscribeFile,
    folder: Path,
    ask: Ask,
    reference: Path,
    reveal: Callable[[Path], None] = show_in_finder,
    title: WriteTitle = write_title,
) -> Starlette:
    """Build the web app. Transcripts, notes, drafts and audio are saved in the folder.

    Write makes a draft with the connected model. Ask answers the user's own question
    about a session, using any files in the reference folder. Reveal shows a saved file to the user.
    Title writes a title when a session ends.
    """
    tidying = asyncio.Lock()  # one at a time, so a second press cannot start another draft
    uploading = asyncio.Lock()  # each file loads its own copy of the model
    places = itertools.count()
    usage_log = folder / "model-usage.csv"
    written: dict[str, list[tuple[int, str]]] = {}  # the entries added to each model record, with their places
    spent: dict[str, list[Usage]] = {}  # what each session's calls used, since live.py started
    recording: set[str] = set()  # the sessions that have not ended
    running: Counter[str] = Counter()  # how many of Label speakers, Tidy up and answers run for each session
    working = [Middleware(Working, running)]
    titling: dict[str, asyncio.Task[str]] = {}  # the titles that are being written, by session
    deleted: set[str] = set()  # the sessions moved to the Trash since live.py started

    def in_trash(name: str) -> bool:
        """Say whether a session was deleted, so that nothing brings back a file of it. The user can put it back from the Trash."""
        return name in deleted and not (folder / f"{name}.md").exists()

    def spend(name: str, call: str, usage: Usage) -> None:
        """Count a call to the model towards its session's cost, and add it to the usage log."""
        spent.setdefault(name, []).append(usage)
        log_usage(usage_log, name, call, usage)

    def reserve(name: str) -> Callable[[str], None]:
        """Keep the next place in a session's model record. Returns a function that writes an entry there.

        An answer is written when it ends, which can be after a later one has ended.
        """
        path, place = folder / f"{name}-model.md", next(places)

        def write(entry: str) -> None:
            # Read the file each time, so changes the user made to it are kept
            started = datetime.strptime(name, "%Y-%m-%d-%H%M%S")
            text = path.read_text().strip() if path.exists() else f"# Model record, {tidy.format_date(started)}"
            entries = written.setdefault(name, [])
            later = [text.index(other) for at, other in entries if at > place and other in text]
            cut = min(later, default=len(text))
            entries.append((place, entry))
            save(path, f"{text[:cut]}\n\n{entry}\n\n{text[cut:]}".strip().replace("\n\n\n\n", "\n\n") + "\n")

        return write

    async def page(request: Request) -> FileResponse:
        return FileResponse(HERE / "live.html", headers={"Cache-Control": "no-cache"})

    async def icon(request: Request) -> FileResponse:
        """Send the icon Safari uses when the page is added to the Dock."""
        return FileResponse(HERE / "icon.png")

    def apps(request: Request) -> JSONResponse:
        """List the running apps, or null if the helper is not built."""
        helper = setup_check.CALL_AUDIO_APP / "Contents" / "MacOS" / "CallAudio"
        if not helper.exists():
            return JSONResponse(None)
        result = subprocess.run([helper, "--list"], capture_output=True, check=True)
        return JSONResponse(json.loads(result.stdout))

    def speakers(request: Request) -> JSONResponse:
        """Say whether files can have their speakers labelled."""
        return JSONResponse(setup_check.speaker_model_ready())

    def model(request: Request) -> JSONResponse:
        """Send the connected model's name and who the text is sent to, or null. The page turns its controls off until there is one."""
        chosen = tidy.chosen_model()
        return JSONResponse(asdict(chosen) if chosen else None)

    def cost(request: Request) -> JSONResponse:
        """Send the estimated cost of a session's calls so far, or null for a model server, whose prices are not known."""
        name, chosen = session_name(request), tidy.chosen_model()
        return JSONResponse(None if chosen and chosen.script != "claude.py" else format_total(spent.get(name, [])))

    def show(request: Request) -> Response:
        """Show a session's transcript or draft in Finder."""
        name = session_name(request)
        ending = SAVED.get(request.query_params.get("file", ""))
        if ending is None:
            raise HTTPException(400)
        path = folder / f"{name}{ending}.md"
        if not path.exists():
            return PlainTextResponse(f"{folder.name}/{path.name} is missing. Put it back, then try again.", 404)
        reveal(path)
        return Response(status_code=204)

    async def upload(request: Request) -> Response:
        """Save the file in the request, transcribe it, and save its transcript beside it."""
        # Any website can try to send to this port, so only accept our own page
        if request.headers.get("origin") != ORIGIN:
            raise HTTPException(403)
        source = " ".join(Path(request.query_params.get("filename", "")).name.split())
        suffix = Path(source).suffix.lower()
        if suffix not in FILE_TYPES:
            return PlainTextResponse("Choose an M4A, MP3 or WAV file.", 415)
        if uploading.locked():
            return PlainTextResponse("Another file is being transcribed. Wait for it to finish, then try again.", 409)
        async with uploading:
            folder.mkdir(exist_ok=True)
            started = datetime.now()
            name = f"{started:%Y-%m-%d-%H%M%S}"
            path = folder / f"{name}-file{suffix}"
            with path.open("wb") as audio:
                async for chunk in request.stream():
                    audio.write(chunk)
            try:
                speakers, clean = (request.query_params.get(name) == "1" for name in ("speakers", "clean"))
                paragraphs = group_paragraphs(await transcribe_file(path, speakers, clean))
            except FileError as error:
                path.unlink(missing_ok=True)  # the user still has the file they picked
                return PlainTextResponse(str(error), 500)
            transcript = folder / f"{name}.md"
            if paragraphs:
                save(transcript, format_transcript(paragraphs, started, source))
        return JSONResponse(
            {
                "name": name,
                "paragraphs": [asdict(paragraph) for paragraph in paragraphs],
                "saved": f"{folder.name}/{transcript.name}" if paragraphs else None,
            }
        )

    async def label(request: Request) -> Response:
        """Transcribe the app's sound of a session again with its speakers named, and save that in place of the app's text.

        Everything else in the saved transcript is kept as it is. See replace_app_text. The transcript as it was is
        saved beside it the first time, because the old text cannot be made again.
        """
        name = session_name(request)
        transcript, sound = folder / f"{name}.md", folder / f"{name}-them.wav"
        if not transcript.exists():
            return PlainTextResponse(f"{folder.name}/{transcript.name} is missing. Put it back, then try again.", 404)
        if not sound.exists():
            return PlainTextResponse(
                f"{folder.name}/{sound.name} is missing, so its speakers cannot be labelled. "
                "Put it back, then press Label speakers again.",
                404,
            )
        if not setup_check.speaker_model_ready():
            return PlainTextResponse("To label speakers, follow step 2 in SETUP.md, then press Label speakers again.", 409)
        if uploading.locked():
            return PlainTextResponse(
                "Another recording is being transcribed. Wait for it to finish, then press Label speakers again.", 409
            )
        async with uploading:
            text = transcript.read_text()  # before the wait, in case the folder is moved meanwhile
            try:
                said = await transcribe_file(sound, True, request.query_params.get("clean") == "1")
            except FileTooLong:
                return PlainTextResponse(
                    "Labelling took too long, so the transcript is as it was. For a session this long, run this in the "
                    f"terminal: uv run transcribe.py {folder.name}/{sound.name} --speakers --timestamps",
                    500,
                )
            except FileError as error:
                return PlainTextResponse(str(error), 500)
            if not said:
                return PlainTextResponse(
                    "No speech was found in the app's sound, so the transcript is as it was. "
                    "Click a time in the transcript to hear what was recorded.",
                    422,
                )
            body, paragraphs = replace_app_text(text, said, (folder / f"{name}-you.wav").exists())
            before = folder / f"{name}-before-labels.md"
            if not before.exists():  # the first copy is the text as the session left it, so a second press keeps it
                save(before, text)
            # A title can be typed or written during the wait, so keep the ones the file has now
            now = transcript.read_text() if transcript.exists() else text
            for source in (tidy.TITLE_WRITTEN, tidy.TITLE_TYPED):
                body = tidy.set_title(body, source, tidy.read_title(now, source))
            save(transcript, body)
        return JSONResponse(
            {"paragraphs": [asdict(paragraph) for paragraph in paragraphs], "saved": f"{folder.name}/{transcript.name}"}
        )

    def audio(request: Request) -> Response:
        """Send a session's audio, so the page can play it from any time."""
        # The page's own audio player sends no origin, so refuse requests that browsers mark as from elsewhere
        site = request.headers.get("sec-fetch-site", "same-origin")
        if site not in {"same-origin", "none"} or request.headers.get("origin", ORIGIN) != ORIGIN:
            raise HTTPException(403)
        name, track = request.query_params.get("name", ""), request.query_params.get("track", "")
        if not re.fullmatch(NAME_PATTERN, name) or track not in TRACKS:
            raise HTTPException(400)
        path = audio_path(folder, name, track)
        if path is None:
            raise HTTPException(404)
        media_type = FILE_TYPES[path.suffix]
        return FileResponse(path, media_type=media_type, headers={"Cache-Control": "no-cache"})

    def read_file(name: str, ending: str) -> str:
        """Return one of a session's text files, or nothing if there is none."""
        path = folder / f"{name}{ending}.md"
        return path.read_text(errors="replace") if path.exists() else ""

    def sessions(request: Request) -> JSONResponse:
        """List the sessions that have a transcript, newest first, with what the page needs to draw who spoke when.

        One that still records is left out, so another tab cannot use a model on it, or name a speaker in a file that is still written.
        Each turn is its speaker, its start, and one digit for the length of each word. The words themselves stay here.
        """
        if request.headers.get("origin") != ORIGIN:
            raise HTTPException(403)
        found = []
        for path in sorted(folder.glob("*.md"), reverse=True):
            if not re.fullmatch(NAME_PATTERN, path.stem) or path.stem in recording:
                continue
            text = path.read_text(errors="replace")
            turns = [
                [line.speaker, line.start, "".join(str(min(9, len(word))) for word in line.text.split())]
                for line in tidy.read_transcript(text)
            ]
            title = tidy.session_title(text, read_file(path.stem, "-notes"))
            found.append({"name": path.stem, "kind": session_kind(folder, path.stem, text), "title": title, "turns": turns})
        return JSONResponse(found)

    def session(request: Request) -> Response:
        """Send one saved session: its transcript, notes, last draft, and the answers in its model record."""
        name = session_name(request)
        text, rough = read_file(name, ""), read_file(name, "-notes")
        if not text:
            return PlainTextResponse(f"{folder.name}/{name}.md is missing. Put it back, then open the session again.", 404)
        lines = tidy.split_sentences(tidy.read_transcript(text))
        saved = tidy.read_draft(read_file(name, "-tidy"), lines)
        return JSONResponse(
            {
                "kind": session_kind(folder, name, text),
                "title": tidy.session_title(text, rough),
                "audio": any(audio_path(folder, name, track) for track in TRACKS),
                "paragraphs": [asdict(paragraph) for paragraph in saved_paragraphs(text)],
                "notes": rough,
                "draft": saved and describe_draft(name, *saved, lines, text, read_file(name, "-tidy")),
                "answers": read_record(read_file(name, "-model")),
            }
        )

    async def rename(request: Request) -> Response:
        """Give a speaker a name, on every line of the saved transcript."""
        name = session_name(request)
        path = folder / f"{name}.md"
        try:
            sent = await request.json()
            old, new = str(sent["old"]), str(sent["new"])
        except (ValueError, LookupError, TypeError):
            raise HTTPException(400) from None
        if not path.exists():
            return PlainTextResponse(f"{folder.name}/{path.name} is missing. Put it back, then try again.", 404)
        try:
            text = name_speaker(path.read_text(), old, new)
        except NameProblem as problem:
            return PlainTextResponse(str(problem), 409)
        save(path, text)
        return JSONResponse([asdict(paragraph) for paragraph in saved_paragraphs(text)])

    def start_title(name: str) -> None:
        """Start writing a title for a session that has just ended, if it needs one."""
        if needs_title(folder, name):
            titling[name] = asyncio.create_task(title_session(folder, name, title))
            titling[name].add_done_callback(lambda _: titling.pop(name, None))

    async def session_heading(request: Request) -> Response:
        """Send a session's title, once any that is being written is ready. A PUT first saves the title the user typed.

        An empty one takes away the title typed before.
        """
        name = session_name(request)
        path = folder / f"{name}.md"
        if request.method == "PUT":
            typed = tidy.clean_title((await request.body()).decode(errors="replace"))
            if path.exists():
                save(path, tidy.set_title(path.read_text(), tidy.TITLE_TYPED, typed))
        elif name in titling:
            await asyncio.wait([titling[name]])
        text = read_file(name, "")
        if not text:
            return PlainTextResponse(f"{folder.name}/{path.name} is missing. Put it back, then try again.", 404)
        return JSONResponse(tidy.session_title(text, read_file(name, "-notes")))

    def describe_draft(name: str, result: tidy.Draft, writer: str, lines: list[tidy.Line], text: str, markdown: str) -> dict:
        """Return a draft as the page shows it, with the transcript as the model read it."""
        return {
            **asdict(result),
            "title": tidy.format_date(datetime.strptime(name, "%Y-%m-%d-%H%M%S")),
            "writer": writer,
            "paragraphs": [asdict(paragraph) for paragraph in saved_paragraphs(text)],
            "sentences": [{"start": line.start, "paragraph": line.paragraph} for line in lines],
            "markdown": markdown,
            "saved": f"{folder.name}/{name}-tidy.md",
        }

    async def notes(request: Request) -> Response:
        """Save a session's notes next to its transcript. Empty notes leave no file, and nor do late ones for a deleted session."""
        name = session_name(request)
        path = folder / f"{name}-notes.md"
        text = (await request.body()).decode()
        if in_trash(name):
            return PlainTextResponse(
                f"This session is in the Trash, so your notes are not saved. To save them, put its files back in {folder.name}/, "
                "then change the notes.",
                410,
            )
        if text.strip():
            save(path, text)
        else:
            path.unlink(missing_ok=True)
        return Response(status_code=204)

    async def delete(request: Request) -> Response:
        """Move all of a session's files to the Trash, or only its audio. Nothing here deletes a file for good."""
        name, what = session_name(request), request.query_params.get("what")
        if what not in {"session", "audio"}:
            raise HTTPException(400)
        if name in recording:
            return PlainTextResponse("This session is still recording. Wait for it to end, then try again.", 409)
        if running[name]:  # it may save a file when it finishes
            return PlainTextResponse(
                "Label speakers, Tidy up or an answer is still running for this session. Wait for it to finish, then try again.", 409
            )
        files = [path for path in folder.glob(f"{name}*") if path.is_file() and (what == "session" or path.suffix in FILE_TYPES)]
        if not files:
            return PlainTextResponse(
                f"There is nothing to delete, because the files are not in {folder.name}/ any more. Reload the page.", 404
            )
        if what == "session" and name in titling:
            titling[name].cancel()  # or it could save the transcript just as it goes
        # The transcript goes last. If another file cannot be moved, the session is still in the list to try again
        files.sort(key=lambda path: (path.name == f"{name}.md", path.name))
        try:
            stuck = await asyncio.to_thread(move_to_trash, files)
        except FileNotFoundError:
            return PlainTextResponse(
                "Nothing was deleted, because this Mac has no trash command. It comes with macOS 15. "
                f"In Finder, open {folder.name} and delete the {'audio ' if what == 'audio' else ''}files that start with {name}.",
                500,
            )
        if stuck:
            return PlainTextResponse(
                f"Could not move {folder.name}/{stuck.name} to the Trash, so the {what} is not deleted yet. "
                f"{'' if stuck == files[0] else 'Some of its other files are in the Trash already. '}"
                "Check in Finder that the file is not locked, then try again.",
                500,
            )
        if what == "session":
            deleted.add(name)
        return Response(status_code=204)

    async def draft(request: Request) -> Response:
        """Turn the notes in the request and the saved transcript into a draft, and save it."""
        name = session_name(request)
        transcript, path = folder / f"{name}.md", folder / f"{name}-tidy.md"
        rough = (await request.body()).decode()
        if not transcript.exists():
            return PlainTextResponse(f"{folder.name}/{transcript.name} is missing. Put it back, then try again.", 404)
        text = transcript.read_text()
        lines = tidy.split_sentences(tidy.read_transcript(text))
        started = datetime.strptime(name, "%Y-%m-%d-%H%M%S")

        def record(usage: Usage | None) -> None:
            if usage:
                spend(name, "Tidy up", usage)
                reserve(name)(f"## Tidy up, {tidy.format_date(datetime.now())}\n\n{format_usage(usage)}")

        try:
            async with tidying:
                answer, usage = await write(*tidy.build_prompt(lines, rough))
            record(usage)  # before the answer is read, so a draft that cannot be used still shows what it cost
            result = tidy.read_answer(answer, lines)
        except tidy.TidyError as error:
            record(error.usage)
            return PlainTextResponse(str(error), 500)
        writer = usage.model if usage and usage.model else "The model"
        markdown = tidy.format_draft(result, lines, started, writer)
        save(path, markdown)
        return JSONResponse(describe_draft(name, result, writer, lines, text, markdown))

    async def answer(request: Request) -> Response:
        """Answer the user's own question about a session. Streams the answer, and adds it to the session's model record.

        The request holds the question, the transcript, the user's notes, and the name and text of any file chosen on the
        page. That file is sent with the reference folder's files, and is never saved.
        """
        name = session_name(request)
        try:
            sent = await request.json()
            transcript, files = sent["transcript"].strip(), read_chosen(sent)
            question, rough = sent["question"].strip(), sent["notes"].strip()
        except (ValueError, LookupError, TypeError, AttributeError):
            raise HTTPException(400) from None
        if not question:
            raise HTTPException(400)
        if in_trash(name):
            return PlainTextResponse(f"This session is in the Trash. Put its files back in {folder.name}/, then try again.", 410)
        if files and Path(files[0][0]).suffix.lower() not in REFERENCE_TYPES:
            return PlainTextResponse("Choose a .md or .txt file.", 415)
        if not transcript:
            return PlainTextResponse("There are no words in the transcript to ask about. Start a new session.", 400)
        heading = f"Ask, {tidy.format_date(datetime.now())}"
        record = reserve(name)  # now, so the record keeps the order answers were asked for
        usage: Usage | None = None
        first = ""

        async def begin() -> str:
            """Return the first words of the answer, or nothing if it has none."""
            nonlocal usage
            async for part in parts:
                if not isinstance(part, Usage):
                    return part
                usage = part
            return ""

        try:
            files = read_reference(reference) + files
            parts = ask(*build_question_prompt(question, transcript, rough, files))
            # Most failures come before the first words, while the status can still say so
            begun = await unless_gone(request, begin())
            if begun is None:  # a new session has started, or the page has closed
                spend(name, "Ask", usage or UNKNOWN)  # it may still be billed
                return Response(status_code=499)
            first = begun
            problem = "" if first else "The model gave no answer. Press Ask again."
        except AnswerError as error:
            problem = str(error)
        if problem:
            if usage:  # the call is still billed
                spend(name, "Ask", usage)
                record(format_answer(heading, question, problem, [name for name, _ in files], usage))
            return PlainTextResponse(problem, 500, headers=sent_files(files) if usage else None)

        async def body() -> AsyncIterator[str]:
            nonlocal usage
            words = [first]
            try:
                async with contextlib.aclosing(parts):  # stops the model if the page stops listening
                    yield first
                    try:
                        async for part in parts:
                            if isinstance(part, Usage):
                                usage = part
                            else:
                                words.append(part)
                                yield part
                    except AnswerError as error:
                        # The status has gone, so the reason follows the words so far. The mark tells the page it
                        # failed, so the question goes back in the box. The model's words never hold it
                        yield f"{tidy.USAGE_MARK}\n\n{error}"
            finally:
                # Also reached when the page stops listening, so an answer cut short is still recorded
                usage = usage or UNKNOWN
                spend(name, "Ask", usage)
                record(format_answer(heading, question, "".join(words), [name for name, _ in files], usage))

        return StreamingResponse(body(), media_type="text/plain", headers=sent_files(files))

    async def live(ws: WebSocket) -> None:
        # Any website can try to connect to this port, so only accept our own page
        if ws.headers.get("origin") != ORIGIN:
            await ws.close(code=1008)
            return
        mode, app = ws.query_params.get("mode", "me"), ws.query_params.get("app", "")
        if mode not in MODES or (mode != "me" and not app):
            await ws.close(code=1008)
            return
        await ws.accept()
        folder.mkdir(exist_ok=True)
        started, clock = datetime.now(), time.monotonic()
        name = f"{started:%Y-%m-%d-%H%M%S}"
        transcript = folder / f"{name}.md"
        labelled = mode == "call"  # only a call has two sides to tell apart
        clean = ws.query_params.get("clean") == "1"

        def heard(audio: np.ndarray, timestamps: bool) -> tuple[str, list[Word]]:
            """Transcribe a clip of this session, dropping filler words if the page asked."""
            return transcribe(audio, timestamps, clean)

        # Listen never opens the microphone, so it has no -you.wav
        mic = Stream("You" if labelled else "", heard, folder / f"{name}-you.wav") if mode != "listen" else None
        call = Stream("Them" if labelled else "", heard, folder / f"{name}-them.wav") if mode != "me" else None
        streams = [stream for stream in (mic, call) if stream]
        stopping = asyncio.Event()
        connected = True

        async def receive() -> None:
            """Take microphone audio until the page says stop or goes away."""
            while (message := await ws.receive())["type"] == "websocket.receive" and message.get("text") != "stop":
                if mic and message.get("bytes") is not None:
                    mic.feed(np.frombuffer(message["bytes"], dtype=np.float32))
            stopping.set()

        async def send(message: dict) -> None:
            """Send to the page. If it has gone, carry on so the transcript is still saved."""
            nonlocal connected
            if connected:
                try:
                    await ws.send_json(message)
                except (WebSocketDisconnect, RuntimeError):
                    connected = False

        async def publish() -> None:
            """Save committed text and send changes to the page until every track has finished."""
            grouped, shown, saved = None, None, None
            paragraphs: list[Paragraph] = []
            finished = False
            while not finished:
                await asyncio.sleep(0.05)
                finished = all(stream.track.finished for stream in streams)
                if stopping.is_set():
                    for stream in streams:
                        stream.stop()
                else:
                    for stream in streams:
                        stream.fill_gap(time.monotonic() - clock)
                message: dict = {"call": {"level": call.take_level(), "heard": call.heard}} if call else {}
                segments = [stream.track.segments for stream in streams]
                if segments != grouped:  # on a long call, too slow to do 20 times a second for nothing
                    paragraphs = group_paragraphs(segment for track in segments for segment in track)
                    grouped = segments
                if paragraphs != shown:
                    shown = paragraphs
                    message["paragraphs"] = [asdict(paragraph) for paragraph in paragraphs]
                    text = format_transcript(paragraphs, started)
                    if text != saved and any(paragraph.final for paragraph in paragraphs):
                        save(transcript, text)
                        saved = text
                if message:
                    await send(message)
            if saved:
                start_title(name)
            await send({"done": True, "saved": f"{folder.name}/{transcript.name}" if saved else None})

        recording.add(name)
        marker = folder / f"{name}{RECORDING}"  # tells mcp_server.py, which cannot see the set above
        marker.touch()
        await send({"name": name})
        try:
            async with (
                capture_call(app, call) if call else contextlib.nullcontext(),
                asyncio.TaskGroup() as tasks,
            ):
                tasks.create_task(receive())
                tasks.create_task(publish())
                for stream in streams:
                    tasks.create_task(stream.transcribe())
        finally:
            recording.discard(name)
            marker.unlink(missing_ok=True)
            for stream in streams:
                stream.stop()
        if connected:
            with contextlib.suppress(RuntimeError):
                await ws.close()

    return Starlette(
        routes=[
            Route("/", page),
            Route("/apple-touch-icon.png", icon),
            Route("/apps", apps),
            Route("/speakers", speakers),
            Route("/model", model),
            Route("/cost", cost, methods=["POST"]),  # a GET from our own page has no origin to check
            Route("/reveal", show, methods=["POST"]),
            Route("/file", upload, methods=["POST"]),
            Route("/label", label, methods=["POST"], middleware=working),
            Route("/audio", audio),
            Route("/sessions", sessions, methods=["POST"]),  # as for /cost
            Route("/session", session, methods=["POST"]),
            Route("/rename", rename, methods=["POST"]),
            Route("/title", session_heading, methods=["POST", "PUT"]),
            Route("/notes", notes, methods=["PUT"]),
            Route("/delete", delete, methods=["POST"]),
            Route("/tidy", draft, methods=["POST"], middleware=working),
            Route("/answer", answer, methods=["POST"], middleware=working),
            WebSocketRoute("/live", live),
        ],
        middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=["localhost"])],
    )


def main() -> None:
    """Load the model, then serve the page.

    With --check, report on the set-up steps instead. With --titles, write titles for earlier sessions instead.
    """
    load_env(HERE / ".env")
    if sys.argv[1:] == ["--check"]:
        report, ready = setup_check.check_setup()
        print(report)
        sys.exit(0 if ready else 1)
    titles = sys.argv[1:] == ["--titles"]
    try:
        listener = socket.create_server(("127.0.0.1", PORT))
    except OSError:
        if titles:
            sys.exit("live.py is already running. Press Ctrl+C in its terminal, then run this again.")
        raise
    # Only one live.py can hold the port, so nothing records yet and any marker is left from a crash
    for marker in (HERE / "transcripts").glob(f"*{RECORDING}"):
        marker.unlink(missing_ok=True)
    if titles:
        state = setup_check.title_state()
        if state != "done":
            sys.exit(f"No titles were written. Write titles: {state}")
        with contextlib.suppress(KeyboardInterrupt):
            asyncio.run(title_earlier(HERE / "transcripts"))
        sys.exit(0)
    print("Loading the model...", flush=True)
    app = create_app(
        load_transcriber(),
        run_tidy,
        run_transcribe,
        HERE / "transcripts",
        run_answer,
        HERE / "reference",
    )
    print(f"Ready at {ORIGIN} (press Ctrl+C to quit)", flush=True)
    with contextlib.suppress(KeyboardInterrupt):
        uvicorn.Server(uvicorn.Config(app, log_level="warning")).run(sockets=[listener])


if __name__ == "__main__":
    main()
