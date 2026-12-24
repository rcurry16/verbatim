"""Turn a stream of audio into text that is committed as the speaker pauses.

The model only handles whole clips, so a LiveTrack transcribes the current utterance again and
again as it grows. Adapted from https://github.com/simonw/cohere-transcribe-ui (Apache 2.0, see
LICENSE-cohere-transcribe-ui). Changed to track several speakers, keep every word and its capital
letter when a long utterance is split, and group the text into paragraphs.
"""

import collections
import itertools
import re
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np

SAMPLE_RATE = 16000
FRAME = 480  # 30 ms, the slice of audio judged to be speech or silence
PREROLL_FRAMES = 17  # keep about 0.5 s from before speech starts
QUIETEST_SPEECH = 0.006
END_SILENCE = 1.0  # seconds of silence that end an utterance
MIN_SPEECH = 0.25  # utterances with less speech than this are dropped
PARTIAL_EVERY = 0.3  # seconds of new audio between updates
MAX_UTTERANCE = 20.0  # split an utterance when it gets this long
HOLDBACK = 2.0  # when splitting, leave this many seconds uncommitted
PARAGRAPH_GAP = 2.0  # seconds between utterances that start a new paragraph
REPLY_GAP = 0.6  # seconds of quiet from one speaker before their next word counts as a new reply
SENTENCE_WAIT = 1.0  # a sentence that ends this soon after a reply starts is finished before the reply is shown
PARAGRAPH_MAX = 6.0  # a paragraph this long ends at the next utterance, so speech with no pauses still gets times


class Word(NamedTuple):
    """A word and when it was said, in seconds from the start of the clip."""

    text: str
    start: float
    end: float


Transcribe = Callable[[np.ndarray, bool], tuple[str, list[Word]]]
"""Takes audio and whether to time the words. Returns the text and the timed words."""


@dataclass(frozen=True)
class Segment:
    """A stretch of one speaker's text. Times are in seconds from the start of the session."""

    speaker: str
    start: float
    end: float
    text: str
    final: bool
    words: tuple[Word, ...] = ()  # timed from the start of the session, once the text is saved


@dataclass
class Paragraph:
    """Neighbouring segments from one speaker, split into committed and in-progress text."""

    speaker: str
    start: float
    end: float
    final: str
    live: str


def bare(word: str) -> str:
    """Return a word in lower case without punctuation."""
    return re.sub(r"\W", "", word).lower()


def split_after(text: str, words: Iterable[Word]) -> tuple[str, str]:
    """Split text after the last of the words, keeping any words the model could not time."""
    position = 0
    for word in words:
        found = text.find(word.text.strip(), position)
        if found >= 0:
            position = found + len(word.text.strip())
    return text[:position].strip(), text[position:].strip()


def ends_sentence(word: str) -> bool:
    """Say whether a word ends a sentence."""
    return word.rstrip("\"')”’").endswith((".", "?", "!"))


def reply_starts(segments: Iterable[Segment]) -> list[float]:
    """Return when one speaker started to talk, and each time they started again after a pause."""
    starts: list[float] = []
    quiet_since = -REPLY_GAP
    for segment in sorted(segments, key=lambda s: s.start):
        for word in segment.words or [Word(segment.text, segment.start, segment.end)]:
            if word.start - quiet_since >= REPLY_GAP:
                starts.append(word.start)
            quiet_since = word.end
    return starts


def cut_at_replies(segment: Segment, replies: Iterable[float]) -> list[Segment]:
    """Cut a saved segment where someone else starts to talk, or at the end of the sentence if that is close."""
    words = segment.words
    cuts: list[int] = []  # the word each new piece starts with
    for reply in replies:
        if not words or not words[0].start < reply <= words[-1].start or words[-1].end - reply <= SENTENCE_WAIT:
            continue
        cut = next(i for i, word in enumerate(words) if word.start >= reply)
        for i in range(cut, len(words)):
            if words[i - 1].end - reply > SENTENCE_WAIT:
                break
            if ends_sentence(words[i - 1].text):
                cut = i
                break
        if cut not in cuts:
            cuts.append(cut)
    pieces = []
    for first, following in itertools.pairwise([0, *sorted(cuts)]):
        said = words[first:following]
        text, rest = split_after(segment.text, said)
        pieces.append(replace(segment, end=said[-1].end, text=text, words=said))
        segment = replace(segment, start=words[following].start, text=rest, words=words[following:])
    return [*pieces, segment]


def group_paragraphs(segments: Iterable[Segment]) -> list[Paragraph]:
    """Put what was said in time order, starting a paragraph at each change of speaker, long pause or long paragraph.

    A segment can be 20 seconds long, so it is cut where someone else talks over it. The rest of it stays whole.
    """
    segments = list(segments)
    replies = {speaker: reply_starts(s for s in segments if s.speaker != speaker) for speaker in {s.speaker for s in segments}}
    pieces = [(piece, segment) for segment in segments for piece in cut_at_replies(segment, replies[segment.speaker])]
    paragraphs: list[Paragraph] = []
    previous = None
    for segment, whole in sorted(pieces, key=lambda pair: pair[0].start):
        last = paragraphs[-1] if paragraphs else None
        if (
            last is None
            or last.speaker != segment.speaker
            or (
                whole is not previous
                and (segment.start - last.end >= PARAGRAPH_GAP or last.end - last.start >= PARAGRAPH_MAX)
            )
        ):
            last = Paragraph(segment.speaker, segment.start, segment.end, "", "")
            paragraphs.append(last)
        if segment.final:
            last.final = f"{last.final} {segment.text}".strip()
        else:
            last.live = segment.text
        last.end = segment.end
        previous = whole
    return paragraphs


class LiveTrack:
    """One speaker's audio and the text made from it.

    Call feed() as audio arrives and step() repeatedly from one worker thread.
    """

    def __init__(self, speaker: str, transcribe: Transcribe):
        self.speaker = speaker
        self.segments: list[Segment] = []  # replaced whole, so other threads can read it
        self.finished = False
        self._transcribe = transcribe
        self._stopping = False
        self._pending: list[np.ndarray] = []
        self._pending_lock = threading.Lock()
        self._carry = np.zeros(0, dtype=np.float32)
        self._total = 0  # samples processed
        self._preroll: collections.deque[np.ndarray] = collections.deque(maxlen=PREROLL_FRAMES)
        # Assume quiet before the start, so someone already talking is heard from the first word
        self._recent_loudness: collections.deque[float] = collections.deque([0.0] * 100, maxlen=100)
        self._committed: list[Segment] = []
        self._partial: Segment | None = None
        self._utterance: list[np.ndarray] = []
        self._utterance_start = 0  # in samples
        self._silent_frames = 0
        self._speech_frames = 0
        self._last_partial = 0  # utterance length at the last update, in samples
        self._next_word = ""  # the word expected after a split

    def feed(self, samples: np.ndarray) -> None:
        """Add 16 kHz mono audio."""
        with self._pending_lock:
            self._pending.append(samples)

    def stop(self) -> None:
        """Commit what is left on the next step, then finish."""
        self._stopping = True

    def step(self) -> bool:
        """Process the audio received since the last call. Returns whether the text changed."""
        stopping = self._stopping  # read first, so audio fed before stop() is never missed
        with self._pending_lock:
            chunks, self._pending = self._pending, []
        data = np.concatenate([self._carry, *chunks])
        whole = len(data) // FRAME * FRAME
        for start in range(0, whole, FRAME):
            self._add_frame(data[start : start + FRAME])
        self._carry = data[whole:]

        length = len(self._utterance) * FRAME
        if stopping:
            if self._utterance:
                self._end_utterance()
        elif length >= MAX_UTTERANCE * SAMPLE_RATE:
            self._split_utterance()
        elif length - self._last_partial >= PARTIAL_EVERY * SAMPLE_RATE and self._has_speech():
            self._update_partial()

        segments = self._committed + ([self._partial] if self._partial else [])
        changed = segments != self.segments
        self.segments = segments
        self.finished = stopping
        return changed

    def _is_speech(self, frame: np.ndarray) -> bool:
        loudness = float(np.sqrt(np.mean(frame * frame)))
        self._recent_loudness.append(loudness)
        background = float(np.percentile(self._recent_loudness, 10))
        return loudness > max(QUIETEST_SPEECH, background * 3)

    def _has_speech(self) -> bool:
        return self._speech_frames * FRAME >= MIN_SPEECH * SAMPLE_RATE

    def _add_frame(self, frame: np.ndarray) -> None:
        speech = self._is_speech(frame)
        self._total += FRAME
        if not self._utterance:
            self._preroll.append(frame)
            if speech:
                self._utterance = list(self._preroll)
                self._utterance_start = self._total - FRAME * len(self._preroll)
                self._preroll.clear()
                self._speech_frames = 1
            return
        self._utterance.append(frame)
        if speech:
            self._speech_frames += 1
            self._silent_frames = 0
        else:
            self._silent_frames += 1
            if self._silent_frames * FRAME >= END_SILENCE * SAMPLE_RATE:
                self._end_utterance()

    def _segment(self, text: str, end_sample: int, final: bool, words: Iterable[Word] = ()) -> Segment:
        start = self._utterance_start / SAMPLE_RATE
        timed = [Word(word.text.strip(), start + word.start, start + word.end) for word in words]
        if timed:  # the words must match the text, so it can be cut between them
            timed[0] = timed[0]._replace(text=self._restore_case(timed[0].text))
            # Music or noise can start an utterance long before the first word
            start = max(start, timed[0].start - PREROLL_FRAMES * FRAME / SAMPLE_RATE)
        return Segment(self.speaker, start, end_sample / SAMPLE_RATE, self._restore_case(text), final, tuple(timed))

    def _restore_case(self, text: str) -> str:
        """Give the first word after a split the capital or small letter it had in the full sentence."""
        if text and self._next_word and bare(text.split()[0]) == bare(self._next_word):
            return self._next_word[0] + text[1:]
        return text

    def _update_partial(self) -> None:
        text, _ = self._transcribe(np.concatenate(self._utterance), False)
        self._last_partial = len(self._utterance) * FRAME
        self._partial = self._segment(text.strip(), self._total, False) if text.strip() else None

    def _end_utterance(self) -> None:
        if self._has_speech():
            # Trailing silence is kept, because quiet words can be mistaken for it
            text, words = self._transcribe(np.concatenate(self._utterance), True)
            if text.strip():
                speech_end = self._total - self._silent_frames * FRAME
                self._committed.append(self._segment(text.strip(), speech_end, True, words))
        self._partial = None
        self._utterance = []
        self._speech_frames = self._silent_frames = self._last_partial = 0
        self._next_word = ""

    def _split_utterance(self) -> None:
        """Commit a long utterance up to a word about HOLDBACK seconds from its end."""
        audio = np.concatenate(self._utterance)
        text, words = self._transcribe(audio, True)
        cutoff = len(audio) / SAMPLE_RATE - HOLDBACK
        keep = [word for word in words if word.end <= cutoff]
        if keep:
            cut = int(keep[-1].end * SAMPLE_RATE)
            committed, rest = split_after(text, keep)
            self._committed.append(self._segment(committed, self._utterance_start + cut, True, keep))
            self._next_word = rest.split()[0] if rest else ""
        else:
            cut = int(cutoff * SAMPLE_RATE)
            rest = ""
        self._utterance_start += cut
        remaining = audio[cut:]
        self._utterance = [remaining[i : i + FRAME] for i in range(0, len(remaining), FRAME)]
        self._partial = self._segment(rest, self._total, False) if rest else None
        self._last_partial = 0
