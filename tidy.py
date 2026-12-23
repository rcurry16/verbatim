"""Build the prompt for a tidy draft, and read what the model wrote back.

It also holds the small checks that live.py shares with the scripts that call a model, because it imports nothing heavy.
"""

import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

# Exit codes from claude.py and model_server.py
MODEL_MISSING, TOO_LONG, NO_KEY, OFFLINE, REFUSED, REJECTED = 3, 4, 5, 6, 7, 8
USAGE_MARK = "\x1e"  # the scripts print this on each side of what the call used, as JSON, to keep it apart from the answer
NUMBERED = re.compile(r"Speaker \d+")
# The names the user gave on the page. Its wording is unlike anything they would type, because the app may rewrite it
SPEAKERS_LINE = re.compile(r"^Speakers named in Verbatim: (.+)$", re.MULTILINE)
# The lines of a saved transcript that hold a title the user typed, and one that Apple's model wrote on this Mac
TITLE_TYPED, TITLE_WRITTEN = "Title typed in Verbatim", "Title written by this Mac"
TITLE_MAX = 80  # characters
CONTEXT = re.compile(r"context\s*:\s*", re.IGNORECASE)  # starts a line of notes that says what the session is
SENTENCE_END = re.compile(r"(?:(?<=[.?!])|(?<=[.?!][\"')”’]))\s+")  # the space after a sentence
LEAD = 1  # seconds. A sentence's time is an estimate, as often late as early, so play from a little before it
CHARS_PER_SECOND = 16  # speech measured at 14 to 19. Used only for the length of the last paragraph

PROMPT = """\
You turn a {kind} transcript into tidy notes. Software made the transcript, so it may contain mistakes.
{lines}

Use exactly this format:
SUMMARY: one or two sentences on what it was about, and anything decided
# Short topic name
- A fact or decision. [12]
{jobs}

Rules:
- End every point with one line number in square brackets, the line that best supports it.
- Write every promised action as a TODO.{who}
- If a decision changed during the {kind}, give only the final decision.
- Leave out rejected options and small talk.
- If a rough note was never discussed, its topic has one point: "- Not discussed."
- Use only what the transcript says. Keep times and amounts in the speaker's own words.
- Use short, plain sentences."""
CALL_PROMPT = PROMPT.format(
    kind="call",
    lines="Each transcript line starts with its number in square brackets, then the speaker. "
    '"You" wrote the rough notes. "Them" is the other person.',
    jobs='- TODO You: something the speaker "You" agreed to do. [15]\n'
    '- TODO Them: something the speaker "Them" agreed to do. [18]',
    who=' Check who said "I will" on that line before choosing You or Them.',
)
# A call whose app voices were labelled after it ended: You, then Speaker 1, Speaker 2 and so on
LABELLED_CALL_PROMPT = PROMPT.format(
    kind="call",
    lines="Each transcript line starts with its number in square brackets, then the speaker. "
    '"You" wrote the rough notes. The other people are numbered, such as "Speaker 1".',
    jobs='- TODO You: something the speaker "You" agreed to do. [15]\n'
    '- TODO Speaker 1: something the speaker "Speaker 1" agreed to do. [18]',
    who=' Check who said "I will" on that line before choosing You or the numbered speaker.',
)
SPEAKERS_PROMPT = PROMPT.format(
    kind="recording",
    lines='Each transcript line starts with its number in square brackets, then the speaker, such as "Speaker 1".',
    jobs="- TODO Speaker 1: something that speaker agreed to do. [15]",
    who=' Check who said "I will" on that line before choosing the speaker.',
)
MICROPHONE_PROMPT = PROMPT.format(
    kind="recording",
    lines="Each transcript line starts with its number in square brackets. It does not say who is speaking.",
    jobs="- TODO: something a speaker agreed to do. [15]",
    who=" Do not say whose it is.",
)


@dataclass(frozen=True)
class Usage:
    """What one call to a model used. Each kind of token has its own price.

    The output is None if the call was cut short. All of it is None if the model had not started to reply.
    A model server may not say what it used. Then only the model is known.
    """

    model: str | None
    input_tokens: int | None
    cache_creation_input_tokens: int | None
    cache_read_input_tokens: int | None
    output_tokens: int | None


class TidyError(Exception):
    """Tidying failed. The message tells the user what to do. The usage is what a failed call used, if known."""

    def __init__(self, message: str, usage: Usage | None = None) -> None:
        super().__init__(message)
        self.usage = usage


@dataclass(frozen=True)
class Line:
    """One paragraph of a saved transcript, or one sentence of a paragraph. The start is in seconds.

    The speaker is You or Them in a call, Speaker 1, 2 and so on in a file or a labelled session, and empty otherwise.
    The paragraph is the index of the paragraph a sentence is in.
    """

    start: float
    speaker: str
    text: str
    paragraph: int = 0


@dataclass(frozen=True)
class Point:
    """One fact or job. The line is the index of the transcript line it came from."""

    text: str
    line: int | None
    job: bool
    who: str
    mark: str  # what to check: "Check who", "No source" or nothing


@dataclass(frozen=True)
class Topic:
    """A heading and its points."""

    title: str
    points: list[Point]


@dataclass(frozen=True)
class Draft:
    """The model's answer, with each point checked against the transcript."""

    summary: str
    topics: list[Topic]


def has_credentials() -> bool:
    """Say whether Claude has a key or a sign-in to use. It does not check that either still works."""
    signed_in = (Path.home() / ".config" / "anthropic").exists()  # from `ant auth login`
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN") or signed_in)


def claude_model() -> str:
    """Return the Claude model in use. live.py passes on what .env sets."""
    return os.environ.get("TRANSCRIBE_CLAUDE_MODEL") or "claude-opus-5-5"


@dataclass(frozen=True)
class Model:
    """The model that tidies up and answers questions, the script that calls it, and who the text is sent to."""

    name: str
    script: str
    place: str


def on_this_mac(address: str) -> bool:
    """Say whether a model server's address is on this Mac."""
    return urlsplit(address).hostname in {"localhost", "127.0.0.1", "::1"}


def chosen_model() -> Model | None:
    """Return the model the user has connected, or None. It does not check that the model answers.

    A model server comes before Claude. If only part of one is set, this returns None and never Claude, so text meant for
    a model on this Mac is not sent to Anthropic.
    """
    address, name = os.environ.get("TRANSCRIBE_MODEL_URL"), os.environ.get("TRANSCRIBE_MODEL")
    if address or name or os.environ.get("TRANSCRIBE_MODEL_KEY"):
        try:
            parts = urlsplit(address or "")
        except ValueError:  # a mistyped address, such as one with half a pair of brackets
            return None
        if not name or parts.scheme not in {"http", "https"} or not parts.hostname:
            return None
        return Model(name, "model_server.py", "a model server on this Mac" if on_this_mac(address or "") else parts.hostname)
    return Model(claude_model(), "claude.py", "Anthropic") if has_credentials() else None


def language_error(language: str, problem: object, fix: str) -> str:
    """Return what to tell someone whose language code the speech model refused.

    The problem is the model's own error. The codes that work are read from it, so the list here cannot go stale.
    The fix says where the setting is.
    """
    listed = str(problem).partition("Supported languages: ")[2].split(", ")
    codes = [code for code in listed if re.fullmatch("[a-z]{2,3}", code)]
    known = f"The codes that work are: {', '.join(codes)}." if codes else f"The model said: {problem}"
    return f'The model does not know the language code "{language}". {known} {fix}'


def format_date(started: datetime) -> str:
    """Return a session's date and time as a heading."""
    return f"{started.day} {started:%B %Y, %H:%M}"


def format_clock(start: float) -> str:
    """Return seconds as [HH:MM:SS]."""
    minutes, seconds = divmod(int(start), 60)
    hours, minutes = divmod(minutes, 60)
    return f"[{hours:02}:{minutes:02}:{seconds:02}]"


def speaker_names(text: str) -> list[str]:
    """Return the names the user gave to speakers, from the line of a saved transcript that lists them."""
    line = SPEAKERS_LINE.search(text)
    return [name.strip() for name in line[1].split(",") if name.strip()] if line else []


def clean_title(text: str) -> str:
    """Return a title as one short line, so it cannot add a line that reads as speech or as a speaker's name."""
    title = " ".join("".join(character if character.isprintable() else " " for character in text).split())
    return title if len(title) <= TITLE_MAX else title[: TITLE_MAX + 1].rpartition(" ")[0] or title[:TITLE_MAX]


def read_title(text: str, source: str) -> str:
    """Return the title on a saved transcript's TITLE_TYPED or TITLE_WRITTEN line, or nothing."""
    line = re.search(rf"^{source}: (.+)$", text, re.MULTILINE)
    return line[1] if line else ""


def set_title(text: str, source: str, title: str) -> str:
    """Return a saved transcript with its TITLE_TYPED or TITLE_WRITTEN line changed, or taken out if the title is empty.

    The two have a line each, so a title the user takes away leaves the one this Mac wrote. The title must be clean.
    """
    text = re.sub(rf"^{source}: .*\n*", "", text, flags=re.MULTILINE)
    if not title:
        return text
    heading, _, rest = text.partition("\n") if text.startswith("# ") else ("", "", text)
    return "\n\n".join(part for part in (heading, f"{source}: {title}", rest.lstrip("\n")) if part)


def given_title(text: str, notes: str) -> str:
    """Return the title a session was given, or nothing.

    It is the one the user typed, or the "Context:" note, or the file it came from, or the one this Mac wrote.
    """
    if typed := read_title(text, TITLE_TYPED):
        return typed
    for note in notes.splitlines():
        if (match := CONTEXT.match(note.strip())) and (said := note.strip()[match.end() :]):
            return said[0].upper() + said[1:]
    if source := re.match(r"# Transcript of (.+), \d+ \w+ \d{4}, \d\d:\d\d$", text, re.MULTILINE):
        return source[1]
    return read_title(text, TITLE_WRITTEN)


def session_title(text: str, notes: str) -> str:
    """Return what to call a session: the title it was given, or its first words."""
    return given_title(text, notes) or " ".join(" ".join(line.text for line in read_transcript(text)[:3]).split()[:9])


def read_transcript(text: str) -> list[Line]:
    """Read the paragraphs of a transcript that live.py saved."""
    speakers = "|".join(["You", "Them", r"Speaker \d+", *map(re.escape, speaker_names(text))])
    found = re.findall(rf"^\[(\d+):(\d\d):(\d\d)\] (?:({speakers}): )?(.*)$", text, re.MULTILINE)
    return [Line(int(h) * 3600 + int(m) * 60 + int(s), speaker, words) for h, m, s, speaker, words in found]


def split_sentences(paragraphs: list[Line]) -> list[Line]:
    """Split paragraphs into sentences, so each point in a draft can link to the sentence it came from.

    The saved transcript times only paragraphs. A sentence is placed by how far into its paragraph's text it
    starts, between the paragraph's start and the next paragraph's, then moved LEAD seconds earlier. Against real
    word times on two recordings, the estimate was usually within a second, and never more than 2.3 s out.
    """
    sentences = []
    for index, paragraph in enumerate(paragraphs):
        parts = [part for part in SENTENCE_END.split(paragraph.text) if part]
        total = sum(len(part) + 1 for part in parts)
        if index + 1 < len(paragraphs):
            length = paragraphs[index + 1].start - paragraph.start
        else:
            length = total / CHARS_PER_SECOND
        before = 0
        for part in parts:
            start = max(paragraph.start, paragraph.start + before / total * length - LEAD)
            sentences.append(Line(start, paragraph.speaker, part, index))
            before += len(part) + 1
    return sentences


def build_prompt(lines: list[Line], notes: str) -> tuple[str, str]:
    """Return the system and user messages. Lines are numbered, because a small model mixes up numbers and times."""
    speakers = {line.speaker for line in lines} - {""}
    written = [note.strip() for note in notes.splitlines() if note.strip()]
    context = [note[match.end() :] for note in written if (match := CONTEXT.match(note)) and note[match.end() :]]
    rough = [note for note in written if not CONTEXT.match(note)]
    parts = ["Transcript:"]
    for number, line in enumerate(lines, 1):
        parts.append(f"[{number}] {line.speaker}: {line.text}" if line.speaker else f"[{number}] {line.text}")
    if context:
        parts += ["", "About this recording, from the person who wrote the rough notes:", *context]
    if rough:
        parts += ["", "Rough notes:", *(f"{number}. {note}" for number, note in enumerate(rough, 1))]
        topics = "1 topic" if len(rough) == 1 else f"{len(rough)} topics"
        request = (
            f"Start with {topics}, one for each rough note, in order. "
            "Then add topics for anything important the rough notes missed."
        )
    else:
        request = "Choose the topics yourself, in the order they came up."
    # Without a reminder this late, a small model (Gemma 4 E4B) wrote no TODOs for an hour-long call
    if "You" in speakers and speakers - {"You", "Them"}:
        system, todo = LABELLED_CALL_PROMPT, '"- TODO You: ..." or "- TODO Speaker 1: ..."'
    elif speakers & {"You", "Them"}:
        system, todo = CALL_PROMPT, '"- TODO You: ..." or "- TODO Them: ..."'
    elif speakers:
        system, todo = SPEAKERS_PROMPT, '"- TODO Speaker 1: ..."'
    else:
        system, todo = MICROPHONE_PROMPT, '"- TODO: ..."'
    named = next((line.speaker for line in lines if line.speaker not in {"", "You", "Them"} and not NUMBERED.fullmatch(line.speaker)), None)
    if named:  # the user has named the speakers, so the prompt must not call them numbers
        system = system.replace("are numbered, such as", "are named, such as").replace("the numbered speaker", "another speaker")
        system, todo = system.replace("Speaker 1", named), todo.replace("Speaker 1", named)
    parts += ["", f"Write the tidy notes. {request}", f"Write every promised action as a TODO, such as {todo}."]
    return system, "\n".join(parts)


def read_point(text: str, lines: list[Line]) -> Point:
    """Read one point. If it names several lines, the first that exists is its source."""
    cited = [int(number) for group in re.findall(r"\[([\d\s,;–-]+)\]", text) for number in re.findall(r"\d+", group)]
    source = next((number - 1 for number in cited if 1 <= number <= len(lines)), None)
    text = re.sub(r"\s*\[[\d\s,;–-]+\]", "", text).strip()
    named = "|".join(re.escape(name) for name in {line.speaker for line in lines} - {""})
    job = re.match(rf"TODO(?:\s+(You|Them|Speaker \d+{'|' + named if named else ''}))?\s*:\s*|TODO\s+", text)
    who = ""
    if job:
        text = text[job.end() :]
        if any(line.speaker for line in lines):
            who = job[1] or ""
    mark = ""
    if source is None:
        mark = "No source"
    elif job and lines[source].speaker != who:
        mark = "Check who"
    return Point(text, source, bool(job), who, mark)


def read_answer(answer: str, lines: list[Line]) -> Draft:
    """Read the model's answer. Raises TidyError if it has no points."""
    summary: list[str] = []
    topics: list[Topic] = []
    for row in answer.replace("**", "").splitlines():
        row = row.strip()
        if row.startswith("#"):
            topics.append(Topic(row.lstrip("# "), []))
        elif topics and re.match(r"(?:[-*]\s+)?SUMMARY:", row):
            summary = summary or [row.partition("SUMMARY:")[2].strip()]  # a small model can write it late, or under each topic
        elif row and topics:
            topics[-1].points.append(read_point(re.sub(r"^[-*]\s+", "", row), lines))
        elif row:
            summary.append(row.removeprefix("SUMMARY:").strip())
    if not any(topic.points for topic in topics):
        raise TidyError("The tidied notes came back empty. Change your own notes, then try again.")
    return Draft(" ".join(summary), topics)


def format_draft(draft: Draft, lines: list[Line], started: datetime, writer: str) -> str:
    """Return the draft as markdown, with jobs as tick boxes. The writer is the name of the model that wrote it."""
    parts = [f"# {format_date(started)}", f"Draft by {writer}. Check it against the transcript.", draft.summary]
    for topic in draft.topics:
        rows = []
        for point in topic.points:
            box = "[ ] " if point.job else ""
            name = f"{point.who}: " if point.who else ""
            time = f" {format_clock(lines[point.line].start)}" if point.line is not None else ""
            mark = f" ({point.mark})" if point.mark else ""
            rows.append(f"- {box}{name}{point.text}{time}{mark}")
        parts += [f"## {topic.title}", "\n".join(rows)]
    return "\n\n".join(part for part in parts if part) + "\n"


def read_draft(markdown: str, lines: list[Line]) -> tuple[Draft, str] | None:
    """Read a saved draft back, with the name of the model that wrote it. Returns None if it has no points.

    It is the reverse of format_draft. A point's time finds its sentence, so the page can play it as it did at first.
    """
    writer = re.search(r"^Draft by (.+)\. Check it against the transcript\.$", markdown, re.MULTILINE)
    named = "|".join(["You", "Them", r"Speaker \d+", *(re.escape(line.speaker) for line in lines if line.speaker)])
    point = re.compile(rf"- (\[[ x]\] )?(?:({named}): )?(.*?)(?: (\[\d+:\d\d:\d\d\]))?(?: \((Check who|No source)\))?")
    times = [format_clock(line.start) for line in lines]
    summary: list[str] = []
    topics: list[Topic] = []
    for row in map(str.strip, markdown[writer.end() if writer else 0 :].splitlines()):
        if row.startswith("## "):
            topics.append(Topic(row[3:], []))
        elif topics and (found := point.fullmatch(row)):
            box, who, text, time, mark = found.groups()
            if who and not box:  # only a job says whose it is, so this name is part of the point
                who, text = "", f"{who}: {text}"
            topics[-1].points.append(Point(text, times.index(time) if time in times else None, bool(box), who or "", mark or ""))
        elif row and not topics and not row.startswith("# "):
            summary.append(row)
    if not any(topic.points for topic in topics):
        return None
    return Draft(" ".join(summary), topics), writer[1] if writer else "A model"
