"""Tests for live.py and live_session.py, using fake models."""

import asyncio
import contextlib
import http.server
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import wave
import webbrowser
from dataclasses import asdict, replace
from datetime import datetime

import httpx2
import numpy as np
import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import live
import models
import sessions
import setup_check
import tidy
from live_session import FRAME, SAMPLE_RATE, LiveTrack, Segment, Word, group_paragraphs, split_after
from tidy import MODEL_MISSING, NO_KEY, OFFLINE, REFUSED, REJECTED, TOO_LONG, TidyError

WORD = 8000  # samples from the start of one word to the next
LIVE = f"ws://localhost:{live.PORT}/live"
NAMES = {3: "Margaret", 37: "London"}


def speech(first, count):
    """Return audio of numbered words. Each word's loudness encodes its number."""
    audio = np.zeros(count * WORD, dtype=np.float32)
    for i in range(count):
        audio[i * WORD : i * WORD + 6400] = 0.1 + (first + i) / 1000
    return audio


def silence(seconds):
    return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)


def fake_transcribe(audio, timestamps, clean=False):
    """Read the numbered words back, with a capital on names and on the clip's first word."""
    loud = np.concatenate([[False], audio > 0.05, [False]])
    edges = np.flatnonzero(np.diff(loud.astype(int)))
    words = []
    for start, end in zip(edges[::2], edges[1::2], strict=True):
        number = round((float(audio[start]) - 0.1) * 1000)
        text = NAMES.get(number, f"word{number}")
        words.append(Word(text if words else text.capitalize(), start / SAMPLE_RATE, end / SAMPLE_RATE))
    return " ".join(word.text for word in words), words if timestamps else []


USAGE = models.Usage("claude-opus-5-5", 1204, 20, 5300, 164)
TOKENS = (
    "Model: claude-opus-5-5\nTokens: 1204 input, 20 cache write, 5300 cache read, 164 output\nEstimated cost: $0.009256"
)
STARTED = replace(USAGE, output_tokens=None)  # what is known of a call that is cut short
STARTED_TOKENS = (
    "Model: claude-opus-5-5\nTokens: 1204 input, 20 cache write, 5300 cache read, output unknown\n"
    "Estimated cost: at least $0.005976"
)
UNKNOWN_TOKENS = "Tokens: usage unknown\nEstimated cost: unknown"


async def fake_write(system, user):
    """Write a draft with the rough notes it was sent, and say what it used. Fail if the notes say to."""
    if "fail" in user:
        raise TidyError("The model is not ready.")
    if "refuse" in user:
        raise TidyError("Claude would not tidy this transcript.", USAGE)
    notes = user.partition("Rough notes:\n1. ")[2].partition("\n")[0]
    return f"SUMMARY: Fine.\n# Room\n- TODO You: {notes} [2]", USAGE


async def fake_answer(system, user):
    """Answer in two parts with the messages it was sent, or fail the way the transcript says to."""
    if "no key" in user:
        raise models.AnswerError("Claude needs a sign-in.")
    if "silent" in user:
        return
    yield f"{system}|"
    if "cut off" in user:
        raise models.AnswerError("Claude stopped early.")
    yield user
    yield USAGE


async def fake_transcribe_file(path, speakers, clean=False):
    """Read the file's text back as one sentence per line, as "start end text". Speakers are named after the line."""
    found = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        start, end, text = line.split(" ", 2)
        found.append(Segment(f"Speaker {number % 2 + 1}" if speakers else "", float(start), float(end), text, True))
    if not found:
        raise live.FileError("The file is empty.")
    return found


def expected(first, count):
    return " ".join(NAMES.get(i, f"word{i}") for i in range(first, first + count))


def play(track, audio):
    """Feed audio in browser-sized chunks, returning each different view of the text."""
    views = []
    for i in range(0, len(audio), 683):
        track.feed(audio[i : i + 683])
        if track.step():
            views.append(track.segments)
    return views


def finish(track):
    track.stop()
    track.step()
    assert track.finished


def test_text_is_committed_after_one_second_of_silence():
    track = LiveTrack("You", fake_transcribe)
    play(track, np.concatenate([silence(1), speech(0, 4), silence(0.8)]))
    assert [(s.text, s.final) for s in track.segments] == [("Word0 word1 word2 Margaret", False)]
    play(track, silence(0.2))
    [segment] = track.segments
    assert (segment.text, segment.final) == ("Word0 word1 word2 Margaret", True)
    assert segment.start == pytest.approx(0.5, abs=FRAME / SAMPLE_RATE)
    assert segment.end == pytest.approx(2.9, abs=FRAME / SAMPLE_RATE)


def test_text_grows_while_the_speaker_is_talking():
    track = LiveTrack("You", fake_transcribe)
    texts = [view[-1].text for view in play(track, speech(0, 3))]
    assert list(dict.fromkeys(texts)) == ["Word0", "Word0 word1", "Word0 word1 word2"]


def test_a_short_noise_is_dropped():
    track = LiveTrack("You", fake_transcribe)
    click = np.full(int(0.2 * SAMPLE_RATE), 0.1, dtype=np.float32)
    assert play(track, np.concatenate([silence(1), click, silence(2)])) == []
    finish(track)
    assert track.segments == []


def test_a_long_utterance_is_split_without_losing_words():
    track = LiveTrack("You", fake_transcribe)
    play(track, speech(0, 90))
    finish(track)
    assert len(track.segments) == 3
    assert all(segment.final for segment in track.segments)
    assert " ".join(s.text for s in track.segments).lower() == expected(0, 90).lower()


def test_a_split_leaves_the_last_two_seconds_open():
    track = LiveTrack("You", fake_transcribe)
    view = next(view for view in play(track, speech(0, 45)) if view[0].final)
    assert view[0].text.split()[-1] == "word35"
    assert view[0].end == pytest.approx(35 * 0.5 + 0.4)
    assert not view[1].final
    assert view[1].text.split()[:2] == ["word36", "London"]


@pytest.mark.parametrize(("first", "next_word"), [(0, "word36"), (1, "London")])
def test_the_word_after_a_split_keeps_its_own_capital(first, next_word):
    track = LiveTrack("You", fake_transcribe)
    play(track, speech(first, 45))
    finish(track)
    assert track.segments[1].text.split()[0] == next_word


def test_audio_fed_just_before_stop_is_kept():
    track = LiveTrack("You", fake_transcribe)
    track.feed(speech(0, 4))
    finish(track)
    assert [(s.text, s.final) for s in track.segments] == [("Word0 word1 word2 Margaret", True)]


def test_split_after_keeps_words_the_model_could_not_time():
    words = [Word("We", 0, 1), Word("in", 2, 3)]
    assert split_after("We paid £20 in London.", words) == ("We paid £20 in", "London.")


def test_paragraphs_follow_speakers_and_long_pauses():
    paragraphs = group_paragraphs(
        [
            Segment("You", 0, 4, "Hello.", True),
            Segment("You", 5, 6, "How are you?", True),
            Segment("You", 9, 12, "Still there?", True),
            Segment("You", 12, 13, "I can", False),
            Segment("Them", 6.5, 8, "Fine.", True),
            Segment("You", 15.5, 16, "Bye.", True),
        ]
    )
    assert [(p.speaker, p.start, p.final, p.live) for p in paragraphs] == [
        ("You", 0, "Hello. How are you?", ""),
        ("Them", 6.5, "Fine.", ""),
        ("You", 9, "Still there?", "I can"),
        ("You", 15.5, "Bye.", ""),
    ]


def test_speech_with_no_pauses_still_starts_a_new_paragraph_every_few_sentences():
    # Ends of segments as live.py split 75 s of a video with no pauses (2026-12-09-094948-them.wav)
    times = [(1.6, 19.3), (19.3, 37.0), (37.0, 54.9), (54.9, 74.6)]
    paragraphs = group_paragraphs(Segment("", start, end, f"Part {start}.", True) for start, end in times)
    assert [(p.start, p.final) for p in paragraphs] == [(start, f"Part {start}.") for start, _ in times]


def test_short_utterances_with_short_pauses_share_a_paragraph_up_to_its_limit():
    paragraphs = group_paragraphs(Segment("", start, start + 4, f"At {start}.", True) for start in (0, 5, 10, 15, 20))
    assert [(p.start, p.final) for p in paragraphs] == [(0, "At 0. At 5."), (10, "At 10. At 15."), (20, "At 20.")]


def talk(speaker, *words):
    """Return a saved segment of (text, start) words. Each word lasts 0.5 s."""
    timed = tuple(Word(text, start, start + 0.5) for text, start in words)
    return Segment(speaker, timed[0].start - 0.5, timed[-1].end, " ".join(word.text for word in timed), True, timed)


def spoken(segments):
    return [(p.speaker, p.start, p.final) for p in group_paragraphs(segments)]


LONG = talk("Them", ("We", 1), ("moved", 2), ("it", 3), ("to", 4), ("May", 5), ("because", 6), ("of", 7), ("rain.", 8))


def test_a_reply_lands_where_it_was_said_in_a_long_block():
    assert spoken([LONG, talk("You", ("Yeah.", 4.25))]) == [
        ("Them", 0.5, "We moved it to"),
        ("You", 3.75, "Yeah."),
        ("Them", 5, "May because of rain."),
    ]


def test_each_reply_to_a_long_block_gets_its_own_place():
    # Both replies are one saved segment, because the pause between them is under a second
    assert spoken([LONG, talk("You", ("Yeah.", 2.1), ("Right.", 3.4))])[0::2] == [
        ("Them", 0.5, "We moved"),
        ("Them", 3, "it to May because of rain."),
    ]
    assert spoken([LONG, talk("You", ("Yeah.", 2.1)), talk("You", ("Right.", 5.1))]) == [
        ("Them", 0.5, "We moved"),
        ("You", 1.6, "Yeah."),
        ("Them", 3, "it to May"),
        ("You", 4.6, "Right."),
        ("Them", 6, "because of rain."),
    ]


def test_a_reply_near_the_end_of_a_sentence_goes_after_it():
    block = talk("Them", ("Is", 1), ("it", 1.5), ("May?", 2), ("I", 2.5), ("think", 3), ("so.", 3.5))
    assert spoken([block, talk("You", ("Yes.", 1.6))]) == [
        ("Them", 0.5, "Is it May?"),
        ("You", 1.1, "Yes."),
        ("Them", 2.5, "I think so."),
    ]
    assert spoken([block, talk("You", ("Yes.", 3.1))]) == [("Them", 0.5, "Is it May? I think so."), ("You", 2.6, "Yes.")]


def test_a_reply_still_being_said_is_placed_too():
    paragraphs = group_paragraphs([LONG, Segment("You", 4.1, 9, "Yeah but", False)])
    assert [(p.speaker, p.final, p.live) for p in paragraphs] == [
        ("Them", "We moved it to", ""),
        ("You", "", "Yeah but"),
        ("Them", "May because of rain.", ""),
    ]


def test_a_block_nobody_talks_over_stays_whole():
    # You start before it and carry on after a split, which is not a new reply
    before = talk("You", ("So", 0.2), ("then", 0.6), ("we", 1.0), ("went", 1.4))
    after = Segment("You", 1.9, 9, "home and", False)
    assert spoken([before, LONG, after]) == [
        ("You", -0.3, "So then we went"),
        ("Them", 0.5, LONG.text),
        ("You", 1.9, ""),
    ]
    assert spoken([LONG]) == [("Them", 0.5, LONG.text)]


def test_a_reply_during_a_long_last_word_goes_after_it():
    block = replace(LONG, end=12, words=(*LONG.words[:-1], Word("rain.", 8, 12)))
    assert [text for _, _, text in spoken([block, talk("You", ("Yeah.", 9))])] == [LONG.text, "Yeah."]


def test_cutting_a_block_keeps_words_the_model_could_not_time():
    block = replace(LONG, text="We moved it to 5 May because of rain.")
    assert [text for _, _, text in spoken([block, talk("You", ("Yeah.", 4.1))])] == [
        "We moved it to",
        "Yeah.",
        "5 May because of rain.",
    ]


def test_saved_words_have_their_times_in_the_session():
    track = LiveTrack("You", fake_transcribe)
    play(track, np.concatenate([silence(1), speech(0, 4), silence(1)]))
    [segment] = track.segments
    assert [word.text for word in segment.words] == ["Word0", "word1", "word2", "Margaret"]
    assert [word.start for word in segment.words] == pytest.approx([1, 1.5, 2, 2.5], abs=FRAME / SAMPLE_RATE)


def test_a_block_that_opens_with_music_is_timed_from_its_first_word():
    def transcribe(audio, timestamps):
        _, words = fake_transcribe(audio, True)
        words = [word for word in words if not word.text.lower().startswith("word5")]  # words 50 to 59 are the music
        return " ".join(word.text for word in words), words if timestamps else []

    them, you = LiveTrack("Them", transcribe), LiveTrack("You", fake_transcribe)
    play(them, np.concatenate([silence(1), speech(50, 10), speech(0, 4)]))
    finish(them)
    play(you, np.concatenate([silence(3), speech(90, 1)]))
    finish(you)
    [block] = them.segments
    assert block.text == "word0 word1 word2 Margaret"
    assert block.start == pytest.approx(5.5, abs=FRAME / SAMPLE_RATE)  # word 0 is at 6 s
    assert [p.speaker for p in group_paragraphs(them.segments + you.segments)] == ["You", "Them"]


def test_a_reply_after_a_split_lands_between_the_right_words():
    them, you = LiveTrack("Them", fake_transcribe), LiveTrack("You", fake_transcribe)
    play(them, speech(0, 60))
    finish(them)
    # Word 40 starts at 20 s, in the second block, whose first word has its capital taken away
    play(you, np.concatenate([silence(20.1), speech(90, 1)]))
    finish(you)
    paragraphs = group_paragraphs(them.segments + you.segments)
    assert [p.speaker for p in paragraphs] == ["Them", "Them", "You", "Them"]
    assert [p.final for p in paragraphs[1:]] == [expected(36, 5), "Word90", expected(41, 19)]


def test_transcript_has_times_and_names_but_no_unfinished_text():
    paragraphs = group_paragraphs([Segment("You", 3725.9, 3730, "Hello.", True), Segment("Them", 3731, 3732, "Hi", False)])
    text = live.format_transcript(paragraphs, datetime(2026, 12, 7, 9, 5))
    assert text == "# Transcript, 7 December 2026, 09:05\n\n[01:02:05] You: Hello.\n"


def read_wav(path):
    with wave.open(str(path)) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (SAMPLE_RATE, 1, 2)
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")


def test_a_stream_that_falls_behind_is_filled_with_silence(tmp_path):
    stream = live.Stream("Them", fake_transcribe, tmp_path / "them.wav")
    stream.fill_gap(0.4)
    stream.fill_gap(3.0)
    stream.feed(np.full(1600, 0.5, dtype=np.float32))
    # Read before stop(), as if live.py had crashed
    audio = read_wav(tmp_path / "them.wav")
    assert len(audio) == 3 * SAMPLE_RATE + 1600
    assert not audio[: 3 * SAMPLE_RATE].any()
    assert (audio[3 * SAMPLE_RATE :] == 16383).all()
    stream.stop()


def test_level_is_the_loudest_sound_since_it_was_last_read(tmp_path):
    stream = live.Stream("Them", fake_transcribe, tmp_path / "them.wav")
    stream.feed(np.array([0.1, -0.5], dtype=np.float32))
    stream.feed(np.array([0.25], dtype=np.float32))
    assert stream.take_level() == 0.5
    assert stream.take_level() == 0
    stream.stop()


@pytest.fixture(autouse=True)
def claude_connected(monkeypatch):
    """Connect Claude with a made-up key, whatever is set on the Mac that runs the tests."""
    for name in ("TRANSCRIBE_MODEL_URL", "TRANSCRIBE_MODEL", "TRANSCRIBE_MODEL_KEY", "TRANSCRIBE_CLAUDE_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")


@pytest.fixture
def local_model(monkeypatch):
    """Connect a model server on this Mac."""
    monkeypatch.setenv("TRANSCRIBE_MODEL_URL", "http://localhost:9/v1")
    monkeypatch.setenv("TRANSCRIBE_MODEL", "small-model")


def install_fake_trash(place, monkeypatch):
    """Stand in for /usr/bin/trash, so the tests put nothing in the user's Trash. Returns the folder it moves files to.

    Like the real one with -s, it moves the files in order and stops at the first it cannot move. Here that is one that is read-only.
    """
    moved, script = place / "Trash", place / "fake-trash.sh"
    moved.mkdir()
    script.write_text(
        '#!/bin/sh\n[ "$1" = -s ] || exit 64\nshift\n'
        f'for file in "$@"; do [ -w "$file" ] || exit 5; mv "$file" "{moved}/" || exit 5; done\n'
    )
    script.chmod(0o755)
    monkeypatch.setattr(live, "TRASH", script)
    return moved


@pytest.fixture(autouse=True)
def trash(tmp_path_factory, monkeypatch):
    return install_fake_trash(tmp_path_factory.mktemp("trash"), monkeypatch)


@pytest.fixture(autouse=True)
def title_writer(tmp_path_factory, monkeypatch):
    """Return a function that stands in for the title helper with a shell script. Until a test calls it, none is built."""
    path = tmp_path_factory.mktemp("title_writer") / "TitleWriter"
    monkeypatch.setattr(setup_check, "TITLE_WRITER", path)
    monkeypatch.setattr(setup_check, "macos_version", lambda: 26)

    def build(script):
        path.write_text(f"#!/bin/sh\n{script}\n")
        path.chmod(0o755)

    return build


@pytest.fixture
def shown():
    """Return the files the app was asked to show in Finder. The tests never open Finder."""
    return []


@pytest.fixture
def client(tmp_path, shown):
    app = live.create_app(
        fake_transcribe, fake_write, fake_transcribe_file, tmp_path / "transcripts", fake_answer, tmp_path / "reference", shown.append
    )
    with TestClient(app, base_url=live.ORIGIN) as client:
        yield client


def test_the_dock_icon_is_served_where_safari_looks_for_it(client):
    response = client.get("/apple-touch-icon.png")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.content == (live.HERE / "icon.png").read_bytes()


def test_a_session_is_shown_and_saved(client, tmp_path):
    messages = []
    with client.websocket_connect(LIVE, headers={"origin": live.ORIGIN}) as ws:
        ws.send_bytes(speech(0, 4).tobytes())
        ws.send_text("stop")
        while not messages or "done" not in messages[-1]:
            messages.append(json.loads(ws.receive_text()))
    [transcript] = (tmp_path / "transcripts").glob("*.md")
    assert messages[-1] == {"done": True, "saved": f"transcripts/{transcript.name}"}
    [paragraph] = messages[-2]["paragraphs"]
    assert (paragraph["speaker"], paragraph["final"], paragraph["live"]) == ("", "Word0 word1 word2 Margaret", "")
    assert transcript.read_text().endswith("\n\n[00:00:00] Word0 word1 word2 Margaret\n")
    assert len(read_wav(transcript.with_name(f"{transcript.stem}-you.wav"))) >= 4 * WORD


def test_closing_the_page_still_saves_the_text(client, tmp_path):
    with client.websocket_connect(LIVE, headers={"origin": live.ORIGIN}) as ws:
        ws.send_bytes(speech(0, 4).tobytes())
        ws.close()
        deadline = time.monotonic() + 5
        while not (found := list((tmp_path / "transcripts").glob("*.md"))) and time.monotonic() < deadline:
            time.sleep(0.02)
    assert [path.read_text().splitlines()[-1] for path in found] == ["[00:00:00] Word0 word1 word2 Margaret"]


def test_every_running_app_is_listed(client, tmp_path, monkeypatch):
    helper = tmp_path / "CallAudio.app" / "Contents" / "MacOS" / "CallAudio"
    helper.parent.mkdir(parents=True)
    running = [
        {"id": "com.apple.clock", "name": "Clock"},
        {"id": "com.apple.FaceTime", "name": "FaceTime"},
        {"id": "com.spotify.client", "name": "Spotify"},
    ]
    helper.write_text(f"#!/bin/sh\necho '{json.dumps(running)}'\n")
    helper.chmod(0o755)
    monkeypatch.setattr(setup_check, "CALL_AUDIO_APP", tmp_path / "CallAudio.app")
    assert client.get("/apps").json() == running


def test_no_apps_are_listed_until_the_helper_is_built(client, tmp_path, monkeypatch):
    monkeypatch.setattr(setup_check, "CALL_AUDIO_APP", tmp_path / "CallAudio.app")
    assert client.get("/apps").json() is None


@pytest.fixture
def fake_app(monkeypatch):
    """Replace the CallAudio helper with one that plays four words from the app. Returns the apps it was asked for."""
    asked = []

    @contextlib.asynccontextmanager
    async def capture_call(bundle_id, stream):
        asked.append(bundle_id)
        stream.feed(speech(100, 4))
        yield

    monkeypatch.setattr(live, "capture_call", capture_call)
    return asked


def run_session(client, query, mic=None):
    """Run a session to the end, sending any microphone audio. Returns the messages and the last (speaker, text) pairs."""
    messages = []
    with client.websocket_connect(f"{LIVE}?{query}", headers={"origin": live.ORIGIN}) as ws:
        if mic is not None:
            ws.send_bytes(mic.tobytes())
        ws.send_text("stop")
        while not messages or "done" not in messages[-1]:
            messages.append(json.loads(ws.receive_text()))
    paragraphs = next(m["paragraphs"] for m in reversed(messages) if "paragraphs" in m)
    return messages, [(p["speaker"], p["final"]) for p in paragraphs]


def test_listen_saves_only_the_app_with_no_speaker_label(client, tmp_path, fake_app):
    messages, paragraphs = run_session(client, "mode=listen&app=com.apple.Safari", mic=speech(0, 4))
    name = messages[0]["name"]
    assert fake_app == ["com.apple.Safari"]
    assert paragraphs == [("", "Word100 word101 word102 word103")]
    assert any("call" in message for message in messages)
    folder = tmp_path / "transcripts"
    assert sorted(path.name for path in folder.iterdir()) == [f"{name}-them.wav", f"{name}.md"]
    assert (folder / f"{name}.md").read_text().endswith("\n\n[00:00:00] Word100 word101 word102 word103\n")


def test_call_labels_you_and_them_and_saves_both(client, tmp_path, fake_app):
    messages, paragraphs = run_session(client, "mode=call&app=com.apple.Safari", mic=speech(0, 4))
    name = messages[0]["name"]
    assert fake_app == ["com.apple.Safari"]
    assert sorted(paragraphs) == [("Them", "Word100 word101 word102 word103"), ("You", "Word0 word1 word2 Margaret")]
    folder = tmp_path / "transcripts"
    assert sorted(path.name for path in folder.iterdir()) == [f"{name}-them.wav", f"{name}-you.wav", f"{name}.md"]


@pytest.mark.parametrize(("query", "clean"), [("", False), ("clean=0", False), ("clean=1", True), ("mode=call&app=a&clean=1", True)])
def test_a_session_drops_filler_words_only_if_asked(tmp_path, fake_app, query, clean):
    asked = set()

    def transcribe(audio, timestamps, clean):
        asked.add(clean)
        return fake_transcribe(audio, timestamps)

    app = live.create_app(transcribe, fake_write, fake_transcribe_file, tmp_path / "transcripts", fake_answer, tmp_path / "reference")
    with TestClient(app, base_url=live.ORIGIN) as client:
        run_session(client, query, mic=speech(0, 4))
    assert asked == {clean}


@pytest.mark.parametrize("query", ["", "mode=me", "mode=me&app=com.apple.Safari"])
def test_me_records_only_the_microphone(client, tmp_path, fake_app, query):
    messages, paragraphs = run_session(client, query, mic=speech(0, 4))
    name = messages[0]["name"]
    assert fake_app == []
    assert paragraphs == [("", "Word0 word1 word2 Margaret")]
    assert not any("call" in message for message in messages)
    assert sorted(path.name for path in (tmp_path / "transcripts").iterdir()) == [f"{name}-you.wav", f"{name}.md"]


@pytest.mark.parametrize("query", ["mode=listen", "mode=call", "mode=call&app=", "mode=both&app=com.apple.Safari"])
def test_a_session_with_an_unknown_mode_or_no_app_is_refused(client, tmp_path, fake_app, query):
    with pytest.raises(WebSocketDisconnect) as error:
        run_session(client, query)
    assert error.value.code == 1008
    assert fake_app == []
    assert not (tmp_path / "transcripts").exists()


NAME = "2026-12-07-205316"


def put_notes(client, text, name=NAME, headers=None):
    """Save notes as the page does, and return the status code."""
    headers = {"origin": live.ORIGIN} if headers is None else headers
    return client.put("/notes", params={"name": name}, content=text.encode(), headers=headers).status_code


@pytest.fixture
def transcripts(tmp_path):
    """Return the folder as an earlier session leaves it."""
    folder = tmp_path / "transcripts"
    folder.mkdir()
    (folder / f"{NAME}.md").write_text("The transcript")
    return folder


def test_notes_are_saved_under_the_name_the_page_is_given(client, tmp_path):
    with client.websocket_connect(LIVE, headers={"origin": live.ORIGIN}) as ws:
        name = json.loads(ws.receive_text())["name"]
        assert put_notes(client, "projector", name) == 204
        [notes] = (tmp_path / "transcripts").glob("*.md")
        assert notes.read_text() == "projector"
        ws.send_text("stop")
        while "done" not in json.loads(ws.receive_text()):
            pass
    assert put_notes(client, "projector\ncafé, £20", name) == 204
    assert notes.read_text() == "projector\ncafé, £20"
    assert sorted(path.name for path in notes.parent.iterdir()) == [f"{name}-notes.md", f"{name}-you.wav"]


def test_notes_are_saved_if_the_folder_has_been_moved(client, tmp_path):
    assert put_notes(client, "projector") == 204
    assert (tmp_path / "transcripts" / f"{NAME}-notes.md").read_text() == "projector"


def test_the_transcript_is_saved_if_the_folder_is_moved_during_a_session(client, tmp_path):
    with client.websocket_connect(LIVE, headers={"origin": live.ORIGIN}) as ws:
        name = json.loads(ws.receive_text())["name"]
        (tmp_path / "transcripts").rename(tmp_path / "moved")
        ws.send_bytes(speech(0, 4).tobytes())
        ws.send_text("stop")
        while "done" not in (message := json.loads(ws.receive_text())):
            pass
    assert message["saved"] == f"transcripts/{name}.md"
    assert (tmp_path / "transcripts" / f"{name}.md").read_text().endswith("] Word0 word1 word2 Margaret\n")


@pytest.mark.parametrize("empty", ["", " \n"])
def test_empty_notes_leave_no_file(client, transcripts, empty):
    assert put_notes(client, empty) == 204
    assert [path.name for path in transcripts.iterdir()] == [f"{NAME}.md"]
    put_notes(client, "a")
    assert (transcripts / f"{NAME}-notes.md").exists()
    assert put_notes(client, empty) == 204
    assert [path.name for path in transcripts.iterdir()] == [f"{NAME}.md"]


@pytest.mark.parametrize("headers", [{}, {"origin": "https://example.com"}, {"origin": "null"}])
def test_other_websites_cannot_save_notes(client, transcripts, headers):
    put_notes(client, "mine")
    assert put_notes(client, "theirs", headers=headers) == 403
    assert put_notes(client, "", headers=headers) == 403
    assert (transcripts / f"{NAME}-notes.md").read_text() == "mine"


@pytest.mark.parametrize(
    "name", ["", "evil", "../evil", f"../{NAME}", f"{NAME}/../../evil", f"{NAME}\n", f"{NAME}\0", "{tmp_path}/evil"]
)
def test_notes_cannot_be_written_outside_the_folder(client, transcripts, tmp_path, name):
    (transcripts / NAME).mkdir()  # so that NAME/../../evil would resolve
    before = sorted(tmp_path.rglob("*"))
    assert put_notes(client, "evil", name.format(tmp_path=tmp_path)) == 400
    assert sorted(tmp_path.rglob("*")) == before


TRANSCRIPT = "# Transcript, 7 December 2026, 20:53\n\n[00:00:01] Them: The library is free.\n\n[00:00:09] Them: I'll ring.\n"


def post_tidy(client, notes, name=NAME, headers=None):
    """Ask for a draft as the page does."""
    headers = {"origin": live.ORIGIN} if headers is None else headers
    return client.post("/tidy", params={"name": name}, content=notes.encode(), headers=headers)


def test_a_draft_is_returned_and_saved_beside_the_notes_and_transcript(client, transcripts, clock):
    (transcripts / f"{NAME}.md").write_text(TRANSCRIPT)
    put_notes(client, "Ring the café")
    response = post_tidy(client, "Ring the café")
    text = (
        "# 7 December 2026, 20:53\n\nDraft by claude-opus-5-5. Check it against the transcript.\n\nFine.\n\n"
        "## Room\n\n- [ ] You: Ring the café [00:00:09] (Check who)\n"
    )
    point = {"text": "Ring the café", "line": 1, "job": True, "who": "You", "mark": "Check who"}
    assert response.json() == {
        "title": "7 December 2026, 20:53",
        "writer": "claude-opus-5-5",
        "summary": "Fine.",
        "topics": [{"title": "Room", "points": [point]}],
        "paragraphs": [
            {"speaker": "Them", "start": 1, "end": 1, "final": "The library is free.", "live": ""},
            {"speaker": "Them", "start": 9, "end": 9, "final": "I'll ring.", "live": ""},
        ],
        "sentences": [{"start": 1, "paragraph": 0}, {"start": 9, "paragraph": 1}],
        "markdown": text,
        "saved": f"transcripts/{NAME}-tidy.md",
    }
    assert {path.name: path.read_text() for path in transcripts.iterdir()} == {
        f"{NAME}.md": TRANSCRIPT,
        f"{NAME}-notes.md": "Ring the café",
        f"{NAME}-tidy.md": text,
        f"{NAME}-model.md": f"{RECORD_HEAD}## Tidy up, 7 December 2026, 21:05\n\n{TOKENS}\n",
        "model-usage.csv": LOG_HEAD + log_row("Tidy up"),
    }


def test_a_point_links_to_its_sentence_inside_a_paragraph(client, transcripts):
    paragraphs = "[00:00:01] Them: The library is free. I'll ring.\n\n[00:00:11] Them: Bye.\n"
    (transcripts / f"{NAME}.md").write_text(f"# Transcript, 7 December 2026, 20:53\n\n{paragraphs}")
    draft = post_tidy(client, "Ring").json()
    second = 1 + 21 / 32 * 10 - 1  # "I'll ring." starts 21 of the paragraph's 32 characters in, less a second
    assert draft["sentences"] == [
        {"start": 1, "paragraph": 0},
        {"start": second, "paragraph": 0},
        {"start": 11, "paragraph": 1},
    ]
    assert [p["final"] for p in draft["paragraphs"]] == ["The library is free. I'll ring.", "Bye."]
    assert draft["topics"][0]["points"][0]["line"] == 1
    assert "- [ ] You: Ring [00:00:06] (Check who)\n" in draft["markdown"]


def test_a_failed_draft_says_what_to_do_and_keeps_the_last_one(client, transcripts):
    (transcripts / f"{NAME}.md").write_text(TRANSCRIPT)
    post_tidy(client, "first")
    saved = (transcripts / f"{NAME}-tidy.md").read_text()
    response = post_tidy(client, "fail")
    assert (response.status_code, response.text) == (500, "The model is not ready.")
    assert (transcripts / f"{NAME}-tidy.md").read_text() == saved


def test_a_session_with_no_transcript_cannot_be_tidied(client, tmp_path):
    response = post_tidy(client, "notes")
    assert (response.status_code, response.text) == (404, f"transcripts/{NAME}.md is missing. Put it back, then try again.")
    assert not (tmp_path / "transcripts").exists()


@pytest.mark.parametrize(
    ("name", "headers", "status"),
    [
        (NAME, {}, 403),
        (NAME, {"origin": "https://example.com"}, 403),
        (f"../{NAME}", None, 400),
        (f"{NAME}/../{NAME}", None, 400),
    ],
)
def test_only_our_page_can_tidy_and_only_in_the_folder(client, transcripts, tmp_path, name, headers, status):
    for folder in (transcripts, tmp_path):
        (folder / f"{NAME}.md").write_text(TRANSCRIPT)
    (transcripts / NAME).mkdir()
    before = sorted(tmp_path.rglob("*"))
    assert post_tidy(client, "notes", name, headers).status_code == status
    assert sorted(tmp_path.rglob("*")) == before


@pytest.fixture
def fake_uv(tmp_path, monkeypatch):
    """Return a function that replaces uv, and so the model, with a shell script."""

    def install(script):
        path = tmp_path / "bin" / "uv"
        path.parent.mkdir()
        path.write_text(f"#!/bin/sh\n{script}\n")
        path.chmod(0o755)
        monkeypatch.setenv("PATH", f"{path.parent}:{os.environ['PATH']}")

    return install


@pytest.mark.parametrize("run", ["tidy", "answer"])
def test_the_model_is_stopped_if_it_takes_too_long(fake_uv, tmp_path, monkeypatch, run):
    fake_uv(f"trap 'echo stopped > {tmp_path}/log; exit' TERM; while :; do sleep 0.05; done")
    monkeypatch.setattr(models, "MODEL_TIMEOUT", 1)
    with pytest.raises((TidyError, models.AnswerError), match="claude-opus-5-5 took too long. Try again."):
        asyncio.run(models.run_tidy("system", "user")) if run == "tidy" else read_answer()
    assert (tmp_path / "log").read_text() == "stopped\n"


def test_the_env_file_is_read_and_passed_to_claude_py(fake_uv, tmp_path, monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "QUOTED", "SPACED", "KEPT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("KEPT", "from the terminal")
    env = tmp_path / ".env"
    env.write_text(
        "# Claude\nANTHROPIC_API_KEY=sk-ant-test=1\n\nexport QUOTED=\"a b\"\n SPACED = c \nKEPT=from the file\nno equals\n"
    )
    live.load_env(env)
    assert [os.environ[name] for name in ("ANTHROPIC_API_KEY", "QUOTED", "SPACED", "KEPT")] == [
        "sk-ant-test=1",
        "a b",
        "c",
        "from the terminal",
    ]
    fake_uv('echo "$ANTHROPIC_API_KEY"')
    assert asyncio.run(models.run_tidy("system", "user")) == ("sk-ant-test=1\n", None)


def test_a_missing_env_file_changes_nothing(tmp_path):
    before = dict(os.environ)
    live.load_env(tmp_path / ".env")
    assert dict(os.environ) == before


@pytest.mark.parametrize("local", [False, True])
def test_the_connected_model_is_sent_the_messages_and_its_answer_is_returned(fake_uv, tmp_path, request, local):
    if local:
        request.getfixturevalue("local_model")
    fake_uv(f'echo "$@" > {tmp_path}/args; cat')
    script = str(live.HERE / ("model_server.py" if local else "claude.py"))
    answer, usage = asyncio.run(models.run_tidy("system", "café"))
    assert (json.loads(answer), usage) == (["system", "café"], None)
    assert (tmp_path / "args").read_text().split() == ["run", "--offline", "--quiet", "--script", script]
    assert json.loads("".join(read_answer())) == ["system", "café"]
    assert (tmp_path / "args").read_text().split() == ["run", "--offline", "--quiet", "--script", script, "--answer"]


def test_nothing_is_run_when_no_model_is_connected(fake_uv, tmp_path, monkeypatch):
    monkeypatch.setattr(tidy, "has_credentials", lambda: False)
    fake_uv(f"touch {tmp_path}/ran")
    message = "No model is connected. Follow step 4 in SETUP.md, then start live.py again."
    with pytest.raises(TidyError) as tidying:
        asyncio.run(models.run_tidy("system", "user"))
    with pytest.raises(models.AnswerError) as asking:
        read_answer()
    assert (str(tidying.value), str(asking.value)) == (message, message)
    assert not (tmp_path / "ran").exists()


STOPPED = "stopped early. Check step 4 in SETUP.md, then try again. The terminal running live.py shows the error."


@pytest.mark.parametrize(
    ("code", "message"),
    [
        (NO_KEY, "Claude needs a sign-in or an API key. Follow step 4 in SETUP.md, then start live.py again."),
        (OFFLINE, "Could not reach Claude. Check your internet connection, then try again."),
        (REFUSED, "claude-opus-5-5 would not tidy this transcript. Look in the transcript instead."),
        (TOO_LONG, "claude-opus-5-5 wrote too much and was stopped. Change your notes, then try again."),
        (1, f"claude-opus-5-5 {STOPPED}"),
    ],
)
def test_a_draft_claude_cannot_write_is_explained(fake_uv, code, message):
    fake_uv(f"echo '# Half an answer'; exit {code}")
    with pytest.raises(TidyError) as error:
        asyncio.run(models.run_tidy("system", "user"))
    assert str(error.value) == message


@pytest.mark.parametrize(
    ("code", "message"),
    [
        (NO_KEY, "The model server did not accept the key. Check TRANSCRIBE_MODEL_KEY in .env, then start live.py again."),
        (OFFLINE, "Could not reach the model server. Check that it is running, and that TRANSCRIBE_MODEL_URL in .env is right."),
        (
            MODEL_MISSING,
            (
                'The model server has no model called "small-model", or its address is wrong. Check TRANSCRIBE_MODEL and '
                "TRANSCRIBE_MODEL_URL in .env, then start live.py again. The address usually ends in /v1."
            ),
        ),
        (
            REJECTED,
            (
                "The model server could not do this. It may be busy or short of memory, or the text may be too long for the model. "
                "The terminal running live.py shows what it said."
            ),
        ),
        (REFUSED, "small-model would not answer this one. Look in the transcript instead."),
        (TOO_LONG, "The answer was cut short. Try again."),
        (1, f"small-model {STOPPED}"),
    ],
)
def test_a_question_a_model_server_cannot_answer_is_explained(fake_uv, local_model, code, message):
    fake_uv(f"exit {code}")
    with pytest.raises(models.AnswerError) as error:
        read_answer()
    assert str(error.value) == message


QUESTION = "What did they say about the rate?"


def post_question(client, question=QUESTION, transcript="Them: The rate is 900.", headers=None, name=NAME, **sent):
    """Ask a question as the page does. Anything else named is added to what is sent."""
    headers = {"origin": live.ORIGIN} if headers is None else headers
    body = {"transcript": transcript, "file": None, "question": question, "notes": "", **sent}
    return client.post("/answer", params={"name": name}, json=body, headers=headers)


def test_an_answer_uses_the_text_files_in_the_reference_folder(client, tmp_path):
    folder = tmp_path / "reference"
    folder.mkdir()
    (folder / "rates.md").write_text("The day rate is 900.\n")
    (folder / "about.TXT").write_text("Founded in 2019.")
    (folder / "slides.pdf").write_bytes(b"\xff\xfe")
    (folder / "notes.md.bak").write_text("Old rate.")
    system = post_question(client).text.partition("|")[0]
    assert system == (
        f"{models.QUESTION_PROMPT}\n\nReference material:\n\n## about.TXT\n\nFounded in 2019.\n\n"
        "## rates.md\n\nThe day rate is 900."
    )


@pytest.mark.parametrize(
    ("question", "message"),
    [("no key", "Claude needs a sign-in."), ("silent", "The model gave no answer. Press Ask again.")],
)
def test_an_answer_that_fails_before_it_starts_says_what_to_do(client, question, message):
    response = post_question(client, question)
    assert (response.status_code, response.text) == (500, message)


class Clock(datetime):
    @classmethod
    def now(cls, tz=None):
        return cls(2026, 12, 7, 21, 5, 47)


@pytest.fixture
def clock(monkeypatch):
    """Stop the clock 12 minutes and 31 seconds into the session called NAME."""
    monkeypatch.setattr(live, "datetime", Clock)


RECORD_HEAD = "# Model record, 7 December 2026, 20:53\n\n"
ASKED = "Ask, 7 December 2026, 21:05"
LOG_HEAD = (
    "Time,Session,Call,Model,Input tokens,Cache write tokens,Cache read tokens,Output tokens,Estimated cost (USD)\n"
)


def log_row(call, used="claude-opus-5-5,1204,20,5300,164,0.009256"):
    """Return the row of the usage log for a call that ended when the clock stopped."""
    return f"2026-12-07 21:05:47,{NAME},{call},{used}\n"


def answer_app(tmp_path, answer):
    return live.create_app(fake_transcribe, fake_write, fake_transcribe_file, tmp_path / "transcripts", answer, tmp_path / "reference")


def answer_client(tmp_path, *parts):
    """Return a client whose Claude answers with these parts. A part that is an error is raised."""

    async def answer(system, user):
        for part in parts:
            if isinstance(part, Exception):
                raise part
            yield part

    return TestClient(answer_app(tmp_path, answer), base_url=live.ORIGIN)


@pytest.mark.parametrize(("usage", "tokens"), [((), UNKNOWN_TOKENS), ((STARTED,), STARTED_TOKENS), ((USAGE,), TOKENS)])
def test_an_answer_that_fails_part_way_is_recorded_with_its_words_so_far(tmp_path, clock, usage, tokens):
    client = answer_client(tmp_path, "It is", *usage, models.AnswerError("Claude stopped early."))
    assert post_question(client).text == f"It is{tidy.USAGE_MARK}\n\nClaude stopped early."
    assert (tmp_path / "transcripts" / f"{NAME}-model.md").read_text() == (
        f"{RECORD_HEAD}## {ASKED}\n\nQuestion: {QUESTION}\n\nIt is\n\nReference: none\n{tokens}\n"
    )


@pytest.mark.parametrize("parts", [(models.AnswerError("Claude needs a sign-in."),), ()])
def test_an_answer_that_never_starts_is_not_recorded(tmp_path, parts):
    assert post_question(answer_client(tmp_path, *parts)).status_code == 500
    assert not list(tmp_path.rglob("*-model.md"))


@pytest.mark.parametrize(
    ("error", "message"),
    [
        ((), "The model gave no answer. Press Ask again."),
        ((models.AnswerError("Claude would not answer this one."),), "Claude would not answer this one."),
    ],
)
def test_an_answer_with_no_words_says_why_and_is_recorded_if_it_was_billed(tmp_path, clock, error, message):
    response = post_question(answer_client(tmp_path, USAGE, *error))
    assert (response.status_code, response.text) == (500, message)
    assert (tmp_path / "transcripts" / f"{NAME}-model.md").read_text() == (
        f"{RECORD_HEAD}## {ASKED}\n\nQuestion: {QUESTION}\n\n{message}\n\nReference: none\n{TOKENS}\n"
    )


def test_changes_made_to_a_record_are_kept(tmp_path, clock):
    client = answer_client(tmp_path, "Yes.", USAGE)
    record = tmp_path / "transcripts" / f"{NAME}-model.md"
    post_question(client)
    record.write_text("# My own notes\n")
    post_question(client)
    assert record.read_text() == (
        f"# My own notes\n\n## {ASKED}\n\nQuestion: {QUESTION}\n\nYes.\n\nReference: none\n{TOKENS}\n"
    )


async def press(app, question, sent, stop=None):
    """Ask a question without a test client, which cannot hold an answer part way.

    What the page is sent is added to the list. The page stops listening when the stop event is set.
    """
    body = {"question": question, "transcript": "Them: Hello.", "notes": "", "file": None}
    messages = [{"type": "http.request", "body": json.dumps(body).encode()}]

    async def receive():
        if messages:
            return messages.pop()
        await (stop or asyncio.Event()).wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message.get("body"):
            sent.append(message["body"].decode())

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/answer",
        "raw_path": b"/answer",
        "root_path": "",
        "query_string": f"name={NAME}".encode(),
        "headers": [(b"host", b"localhost"), (b"origin", live.ORIGIN.encode())],
        "client": ("127.0.0.1", 1),
        "server": ("localhost", live.PORT),
    }
    await app(scope, receive, send)


def held_app(tmp_path, gates, asked, slow=False):
    """Return an app whose Claude waits for the gate named in the question before it answers.

    It adds the name to the list when it is asked. Unless it is slow, it writes the name before it waits.
    """

    async def answer(system, user):
        key = next(key for key in gates if key in user)
        asked.append(key)
        if slow:
            await gates[key].wait()
        yield f"{key}? "
        await gates[key].wait()
        yield "Yes."
        yield USAGE

    return answer_app(tmp_path, answer)


def test_answers_are_recorded_in_the_order_they_were_asked_for(tmp_path, clock):
    record = tmp_path / "transcripts" / f"{NAME}-model.md"
    second = f"## {ASKED}\n\nQuestion: second\n\nsecond? Yes.\n\nReference: none\n{TOKENS}\n"

    async def run():
        gates = {"first": asyncio.Event(), "second": asyncio.Event()}
        asked = []
        app = held_app(tmp_path, gates, asked, slow=True)
        async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
            tasks.create_task(press(app, "first", []))
            while not asked:
                await asyncio.sleep(0.01)
            gates["second"].set()
            await press(app, "second", [])
            assert record.read_text() == f"{RECORD_HEAD}{second}"
            gates["first"].set()

    asyncio.run(run())
    first = f"## {ASKED}\n\nQuestion: first\n\nfirst? Yes.\n\nReference: none\n{TOKENS}\n"
    assert record.read_text() == f"{RECORD_HEAD}{first}\n{second}"


def test_an_answer_the_page_stops_reading_is_recorded_with_its_words_so_far(tmp_path, clock):
    async def run():
        app, sent, stop = held_app(tmp_path, {"first": asyncio.Event()}, []), [], asyncio.Event()
        async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
            tasks.create_task(press(app, "first", sent, stop))
            while not sent:
                await asyncio.sleep(0.01)
            stop.set()

    asyncio.run(run())
    assert (tmp_path / "transcripts" / f"{NAME}-model.md").read_text() == (
        f"{RECORD_HEAD}## {ASKED}\n\nQuestion: first\n\nfirst?\n\nReference: none\n{UNKNOWN_TOKENS}\n"
    )


def test_a_claude_tidy_that_fails_is_recorded_if_it_was_billed(client, transcripts, clock):
    (transcripts / f"{NAME}.md").write_text(TRANSCRIPT)
    response = post_tidy(client, "refuse")
    assert (response.status_code, response.text) == (500, "Claude would not tidy this transcript.")
    assert (transcripts / f"{NAME}-model.md").read_text() == (
        f"{RECORD_HEAD}## Tidy up, 7 December 2026, 21:05\n\n{TOKENS}\n"
    )


def test_a_record_from_before_live_py_was_started_again_is_kept(client, transcripts, clock):
    (transcripts / f"{NAME}.md").write_text(TRANSCRIPT)
    earlier = f"{RECORD_HEAD}## Ask, 7 December 2026, 21:00\n\nQuestion: {QUESTION}\n\nYes.\n\nReference: none\n{TOKENS}\n"
    (transcripts / f"{NAME}-model.md").write_text(earlier)
    post_tidy(client, "Ring")
    assert (transcripts / f"{NAME}-model.md").read_text() == (
        f"{earlier}\n## Tidy up, 7 December 2026, 21:05\n\n{TOKENS}\n"
    )


@pytest.mark.parametrize(
    ("model", "cost"), [("claude-opus-5-5", "29.200000"), ("claude-sonnet-5-5", "14.600000"), ("claude-test", "unknown")]
)
def test_the_cost_of_a_call_comes_from_the_price_of_each_kind_of_token(model, cost):
    # A million of each kind, so the cost is the sum of the model's four prices
    assert models.format_cost(models.Usage(model, 1_000_000, 1_000_000, 1_000_000, 1_000_000)) == cost


@pytest.mark.parametrize(
    ("usage", "used"),
    [
        (USAGE, "claude-opus-5-5,1204,20,5300,164,0.009256"),
        (replace(USAGE, model="claude-sonnet-5-5"), "claude-sonnet-5-5,1204,20,5300,164,0.004628"),
        (replace(USAGE, model="claude-test"), "claude-test,1204,20,5300,164,unknown"),
        (STARTED, "claude-opus-5-5,1204,20,5300,unknown,at least 0.005976"),
        (replace(STARTED, model="claude-test"), "claude-test,1204,20,5300,unknown,unknown"),
        (models.UNKNOWN, "unknown,unknown,unknown,unknown,unknown,unknown"),
    ],
)
def test_a_call_is_logged_with_its_tokens_and_its_cost(tmp_path, clock, usage, used):
    post_question(answer_client(tmp_path, "Yes.", usage))
    assert (tmp_path / "transcripts" / "model-usage.csv").read_text() == LOG_HEAD + log_row("Ask", used)


def test_a_record_shows_an_unknown_cost_for_a_model_with_no_price(tmp_path, clock):
    post_question(answer_client(tmp_path, "Yes.", replace(USAGE, model="claude-test")))
    assert (tmp_path / "transcripts" / f"{NAME}-model.md").read_text().endswith(
        "Model: claude-test\nTokens: 1204 input, 20 cache write, 5300 cache read, 164 output\nEstimated cost: unknown\n"
    )


def test_each_call_adds_one_row(client, transcripts, clock):
    (transcripts / f"{NAME}.md").write_text(TRANSCRIPT)
    log = transcripts / "model-usage.csv"
    post_tidy(client, "Ring")
    post_tidy(client, "refuse")
    post_question(client)
    assert log.read_text() == LOG_HEAD + "".join(log_row(call) for call in ("Tidy up", "Tidy up", "Ask"))


def test_a_claude_draft_that_cannot_be_used_is_logged_once(tmp_path, transcripts, clock):
    (transcripts / f"{NAME}.md").write_text(TRANSCRIPT)

    async def write_nothing(system, user):
        return "", USAGE

    app = live.create_app(fake_transcribe, write_nothing, fake_transcribe_file, transcripts, fake_answer, tmp_path / "reference")
    assert post_tidy(TestClient(app, base_url=live.ORIGIN), "Ring").status_code == 500
    assert (transcripts / "model-usage.csv").read_text() == LOG_HEAD + log_row("Tidy up")


@pytest.mark.parametrize(
    ("known", "used"),
    [
        (STARTED, "claude-opus-5-5,1204,20,5300,unknown,at least 0.005976"),
        (models.UNKNOWN, "unknown,unknown,unknown,unknown,unknown,unknown"),
    ],
)
def test_an_answer_that_times_out_before_its_first_word_is_logged(tmp_path, clock, known, used):
    client = answer_client(tmp_path, known, models.AnswerError("Claude took too long. Try again."))
    response = post_question(client)
    assert (response.status_code, response.text) == (500, "Claude took too long. Try again.")
    assert (tmp_path / "transcripts" / "model-usage.csv").read_text() == LOG_HEAD + log_row("Ask", used)


def test_an_answer_closed_before_its_first_word_is_logged(tmp_path, clock):
    async def run():
        closed = asyncio.Event()

        async def answer(system, user):
            yield STARTED
            closed.set()  # the page has gone before Claude writes a word
            await asyncio.sleep(0.05)
            yield "Yes."
            await asyncio.Event().wait()

        async with asyncio.timeout(5):
            await press(answer_app(tmp_path, answer), "first", [], closed)

    asyncio.run(run())
    assert (tmp_path / "transcripts" / "model-usage.csv").read_text() == LOG_HEAD + log_row(
        "Ask", "claude-opus-5-5,1204,20,5300,unknown,at least 0.005976"
    )


def test_the_model_is_stopped_if_the_page_goes_before_its_first_word(tmp_path, clock):
    stopped = []

    async def run():
        asked, gone = asyncio.Event(), asyncio.Event()

        async def answer(system, user):
            asked.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.append(user)
            yield "Yes."

        async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
            tasks.create_task(press(answer_app(tmp_path, answer), "first", [], gone))
            await asked.wait()
            gone.set()  # as when a new session starts

    asyncio.run(run())
    assert len(stopped) == 1
    assert (tmp_path / "transcripts" / "model-usage.csv").read_text() == LOG_HEAD + log_row("Ask", "unknown," * 5 + "unknown")


def test_rows_already_in_the_log_are_kept(tmp_path, clock):
    log = tmp_path / "transcripts" / "model-usage.csv"
    log.parent.mkdir()
    log.write_text(f"{LOG_HEAD}An earlier row, with no line end")
    post_question(answer_client(tmp_path, "Yes.", USAGE))
    assert log.read_text() == f"{LOG_HEAD}An earlier row, with no line end\n{log_row('Ask')}"


@pytest.mark.parametrize("remove", [lambda folder: folder.rename(folder.with_name("moved")), shutil.rmtree])
def test_the_log_is_started_again_if_the_folder_has_been_moved_or_deleted(tmp_path, clock, remove):
    client = answer_client(tmp_path, "Yes.", USAGE)
    post_question(client)
    remove(tmp_path / "transcripts")
    post_question(client)
    assert (tmp_path / "transcripts" / "model-usage.csv").read_text() == LOG_HEAD + log_row("Ask")


def test_two_answers_that_end_together_are_both_logged(tmp_path, clock):
    async def run():
        gate, asked = asyncio.Event(), []
        app = held_app(tmp_path, {"first": gate, "second": gate}, asked)
        async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
            tasks.create_task(press(app, "first", []))
            tasks.create_task(press(app, "second", []))
            while len(asked) < 2:
                await asyncio.sleep(0.01)
            gate.set()

    asyncio.run(run())
    assert (tmp_path / "transcripts" / "model-usage.csv").read_text() == LOG_HEAD + log_row("Ask") * 2


def test_an_answer_and_a_draft_still_arrive_if_the_log_cannot_be_written(client, transcripts, clock, capsys):
    (transcripts / f"{NAME}.md").write_text(TRANSCRIPT)
    (transcripts / "model-usage.csv").mkdir()
    assert post_question(client).text.endswith(QUESTION)
    assert post_tidy(client, "Ring").status_code == 200
    errors = capsys.readouterr().err.splitlines()
    assert len(errors) == 2
    assert all(error.startswith("Could not add a row to model-usage.csv: ") and "Is a directory" in error for error in errors)
    assert (transcripts / f"{NAME}-model.md").read_text().count(TOKENS) == 2


def test_an_answer_uses_the_file_chosen_on_the_page_after_the_folder(client, tmp_path):
    (tmp_path / "reference").mkdir()
    (tmp_path / "reference" / "rates.md").write_text("The day rate is 900.\n")
    response = post_question(client, file={"name": "../My  cv\n.TXT", "text": " Ten years of plumbing.\n"})
    assert response.text.partition("|")[0] == (
        f"{models.QUESTION_PROMPT}\n\nReference material:\n\n## rates.md\n\nThe day rate is 900.\n\n"
        "## My cv .TXT\n\nTen years of plumbing."
    )
    assert "\nReference: rates.md, My cv .TXT\n" in (tmp_path / "transcripts" / f"{NAME}-model.md").read_text()
    assert not list(tmp_path.rglob("*cv*"))


def test_the_folder_and_the_chosen_file_share_one_limit(client, tmp_path):
    (tmp_path / "reference").mkdir()
    (tmp_path / "reference" / "rates.md").write_text("a" * (models.REFERENCE_MAX - 50))
    assert post_question(client, file={"name": "cv.txt", "text": "b" * 10}).status_code == 200
    response = post_question(client, file={"name": "cv.txt", "text": "b" * 50})
    assert response.status_code == 500
    assert response.text == (
        "The reference files hold too much text for a quick answer. Keep them under about 60,000 words in total, "
        "then press Ask again."
    )


def test_a_model_server_that_does_not_say_what_it_used_is_recorded(tmp_path, clock):
    post_question(answer_client(tmp_path, models.Usage("small-model", None, None, None, None), "Yes."))
    assert (tmp_path / "transcripts" / f"{NAME}-model.md").read_text() == (
        f"{RECORD_HEAD}## {ASKED}\n\nQuestion: {QUESTION}\n\nYes.\n\nReference: none\n"
        "Model: small-model\nTokens: usage unknown\nEstimated cost: unknown\n"
    )
    assert (tmp_path / "transcripts" / "model-usage.csv").read_text() == LOG_HEAD + log_row(
        "Ask", "small-model,unknown,unknown,unknown,unknown,unknown"
    )


def read_cost(client, name=NAME, headers=None):
    return client.post("/cost", params={"name": name}, headers={"origin": live.ORIGIN} if headers is None else headers)


@pytest.mark.parametrize(
    ("usages", "total"),
    [
        ((), "$0.000"),
        ((USAGE,), "$0.009"),
        ((USAGE, replace(USAGE, model="claude-sonnet-5-5")), "$0.014"),
        ((USAGE, STARTED), "at least $0.015"),
        ((USAGE, replace(USAGE, model="claude-test")), "at least $0.009"),
        ((models.UNKNOWN, replace(USAGE, model="claude-test")), "unknown"),
    ],
)
def test_the_cost_of_a_session_says_at_least_if_any_call_is_not_fully_known(usages, total):
    assert models.format_total(usages) == total


def test_the_cost_of_a_session_counts_every_kind_of_call_and_no_other_session(tmp_path):
    client = answer_client(tmp_path, "Yes.", USAGE)
    (tmp_path / "transcripts").mkdir()
    (tmp_path / "transcripts" / f"{NAME}.md").write_text("# Transcript\n\n[00:00:01] Them: Hello.\n")
    assert read_cost(client).json() == "$0.000"
    post_question(client)
    post_question(client)
    for notes in ("ladder", "refuse"):
        client.post("/tidy", params={"name": NAME}, content=notes, headers={"origin": live.ORIGIN})
    assert read_cost(client).json() == "$0.037"
    assert read_cost(client, "2026-12-08-090000").json() == "$0.000"


@pytest.mark.parametrize(
    ("parts", "total"),
    [
        (("Yes.", STARTED, models.AnswerError("Claude stopped early.")), "at least $0.006"),
        (("Yes.", models.AnswerError("Claude stopped early.")), "unknown"),
        ((USAGE,), "$0.009"),
    ],
)
def test_the_cost_counts_a_failed_call_as_soon_as_its_reply_ends(tmp_path, parts, total):
    client = answer_client(tmp_path, *parts)
    post_question(client)
    assert read_cost(client).json() == total


def test_the_cost_is_counted_if_the_log_cannot_be_written(tmp_path):
    (tmp_path / "transcripts" / "model-usage.csv").mkdir(parents=True)
    client = answer_client(tmp_path, "Yes.", USAGE)
    post_question(client)
    assert read_cost(client).json() == "$0.009"


@pytest.mark.parametrize("headers", [{}, {"origin": "https://example.com"}, {"origin": "null"}])
def test_other_websites_cannot_read_the_cost(client, headers):
    assert read_cost(client, headers=headers).status_code == 403


def test_no_cost_is_sent_for_a_model_server(client, local_model):
    post_question(client)
    assert read_cost(client).json() is None


def test_the_cost_needs_the_name_of_a_session(client):
    assert read_cost(client, f"../{NAME}").status_code == 400


@pytest.mark.parametrize(
    ("parts", "status"), [(("Yes.", USAGE), 200), ((USAGE,), 500), (("Yes.", models.AnswerError("Claude stopped early.")), 200)]
)
def test_an_answer_names_the_files_that_were_sent(tmp_path, parts, status):
    (tmp_path / "reference").mkdir()
    (tmp_path / "reference" / "料金.md").write_text("The day rate is 900.")
    response = post_question(answer_client(tmp_path, *parts), file={"name": "cv.txt", "text": "Plumber."})
    assert (response.status_code, json.loads(response.headers["x-files"])) == (status, ["料金.md", "cv.txt"])


def test_an_answer_that_sent_nothing_names_no_files(tmp_path):
    client = answer_client(tmp_path, models.AnswerError("Claude needs a sign-in."))
    response = post_question(client, file={"name": "cv.txt", "text": "Plumber."})
    assert (response.status_code, "x-files" in response.headers) == (500, False)


@pytest.mark.parametrize("name", ["", f"../{NAME}", f"{NAME}x"])
def test_an_answer_needs_the_name_of_a_session(client, tmp_path, name):
    assert post_question(client, name=name).status_code == 400
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        b"\xff",
        b"[]",
        b"{}",
        b'{"transcript": "a", "notes": "", "file": null}',
        b'{"question": "a", "notes": "", "file": null}',
        b'{"question": "a", "notes": "", "transcript": 5}',
        b'{"question": "a", "notes": "", "transcript": "a", "file": "cv.txt"}',
        b'{"question": "a", "notes": "", "transcript": "a", "file": {"name": "cv.txt"}}',
        b'{"question": "a", "notes": "", "transcript": "a", "file": {"name": 5, "text": "a"}}',
        b'{"question": "a", "notes": "", "transcript": "a", "file": {"name": "cv.txt", "text": 5}}',
    ],
)
def test_an_answer_request_that_is_malformed_is_refused(client, tmp_path, body):
    response = client.post("/answer", params={"name": NAME}, content=body, headers={"origin": live.ORIGIN})
    assert response.status_code == 400
    assert not list(tmp_path.iterdir())


def test_a_question_is_sent_with_the_transcript_the_notes_and_every_file(client, tmp_path):
    (tmp_path / "reference").mkdir()
    (tmp_path / "reference" / "rates.md").write_text("The day rate is 900.\n")
    cv = {"name": "cv.txt", "text": "Ten years of plumbing.\n"}
    response = post_question(client, " What rate?\nAnd when? ", "Them: The rate is\n", notes="Ask about VAT\n", file=cv)
    assert response.status_code == 200
    assert response.text == (
        f"{models.QUESTION_PROMPT}\n\nReference material:\n\n## rates.md\n\nThe day rate is 900.\n\n"
        "## cv.txt\n\nTen years of plumbing.|"
        "Transcript:\nThem: The rate is\n\nMy notes:\nAsk about VAT\n\nMy question:\nWhat rate?\nAnd when?"
    )


def test_a_question_with_no_notes_or_files_says_there_are_no_notes(client):
    assert post_question(client).text == (
        f"{models.QUESTION_PROMPT}|Transcript:\nThem: The rate is 900.\n\nMy notes:\nNone\n\nMy question:\n{QUESTION}"
    )


@pytest.mark.parametrize(
    "rule",
    [
        "- Answer the person who asked. Do not write words for them to say aloud, unless they ask for that.\n",
        (
            'A transcript line may start with the speaker. "You" is the person who asks the question. "Them" is the other '
            'person. Other voices are numbered, such as "Speaker 1". If no line says "You", the transcript does not say which '
            "voice is the person who asks, or whether they spoke at all. Do not guess. Tell them if the answer depends on it.\n"
        ),
        (
            "- Keep the answer under about 400 words, because a longer one is cut off. If that leaves something out, say what, "
            "so they can ask about it next.\n"
        ),
        (
            "- You may use general knowledge. Say so whenever an answer, or part of one, does not come from the transcript, "
            "the notes or the reference material.\n"
        ),
        (
            "- Never invent facts about the conversation, such as what was said, who said it or what was agreed. If the "
            "transcript does not say, tell them that.\n"
        ),
    ],
)
def test_claude_is_given_the_rules_for_a_question(rule):
    assert f"\n{rule}" in models.QUESTION_PROMPT


def test_a_question_is_recorded_with_its_answer_its_files_and_its_tokens(tmp_path, clock):
    (tmp_path / "reference").mkdir()
    (tmp_path / "reference" / "rates.md").write_text("The day rate is 900.")
    client = answer_client(tmp_path, "Question: is how they began.\n", "The rate is 900.", USAGE)
    response = post_question(client, "What rate?\nAnd when?", file={"name": "cv.txt", "text": "Plumber."})
    assert response.text == "Question: is how they began.\nThe rate is 900."
    assert {path.name: path.read_text() for path in (tmp_path / "transcripts").iterdir()} == {
        f"{NAME}-model.md": (
            f"{RECORD_HEAD}## {ASKED}\n\nQuestion: What rate?\nAnd when?\n\n"
            f"Question: is how they began.\nThe rate is 900.\n\nReference: rates.md, cv.txt\n{TOKENS}\n"
        ),
        "model-usage.csv": LOG_HEAD + log_row("Ask"),
    }


def test_a_question_with_no_model_connected_says_what_to_do(tmp_path, monkeypatch):
    monkeypatch.setattr(tidy, "has_credentials", lambda: False)
    response = post_question(TestClient(answer_app(tmp_path, models.run_answer), base_url=live.ORIGIN))
    assert (response.status_code, response.text) == (
        500,
        "No model is connected. Follow step 4 in SETUP.md, then start live.py again.",
    )
    assert not list(tmp_path.iterdir())


def test_a_question_needs_a_transcript(client, tmp_path):
    response = post_question(client, transcript=" \n")
    assert (response.status_code, response.text) == (
        400,
        "There are no words in the transcript to ask about. Start a new session.",
    )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"\xff\xfe", "reference/rates.md is not plain text. Save it as plain text or remove it, then press Ask again."),
        (
            b"a" * (models.REFERENCE_MAX + 1),
            (
                "The reference files hold too much text for a quick answer. Keep them under about 60,000 words in total, "
                "then press Ask again."
            ),
        ),
    ],
)
def test_a_question_explains_reference_files_that_cannot_be_used(client, tmp_path, content, message):
    (tmp_path / "reference").mkdir()
    (tmp_path / "reference" / "rates.md").write_bytes(content)
    response = post_question(client)
    assert (response.status_code, response.text) == (500, message)


def test_a_question_with_a_chosen_file_that_is_not_text_is_refused(client, tmp_path):
    response = post_question(client, file={"name": "cv.pdf", "text": "%PDF"})
    assert (response.status_code, response.text) == (415, "Choose a .md or .txt file.")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("headers", [{}, {"origin": "https://example.com"}, {"origin": "null"}])
def test_other_websites_cannot_ask_a_question(client, tmp_path, headers):
    assert post_question(client, headers=headers).status_code == 403
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "wrong", [{"question": ""}, {"question": " \n"}, {"question": None}, {"question": 5}, {"notes": None}, {"notes": ["a"]}]
)
def test_a_malformed_question_is_refused(client, tmp_path, wrong):
    assert post_question(client, **wrong).status_code == 400
    assert not list(tmp_path.iterdir())


def read_answer():
    async def read():
        return [part async for part in models.run_answer("system", "café")]

    return asyncio.run(read())


def test_an_answer_is_passed_on_as_it_is_written(fake_uv):
    fake_uv("cat > /dev/null; echo One.; sleep 0.5; echo Two.")
    assert read_answer() == ["One.\n", "Two.\n"]


def test_claude_is_stopped_if_the_page_stops_listening(fake_uv, tmp_path):
    fake_uv(f"trap 'echo stopped > {tmp_path}/log; exit' TERM; echo One.; while :; do sleep 0.05; done")

    async def read_one():
        async with contextlib.aclosing(models.run_answer("system", "user")) as parts:
            return await anext(parts)

    assert asyncio.run(read_one()) == "One.\n"
    assert (tmp_path / "log").read_text() == "stopped\n"


@pytest.fixture
def used(tmp_path):
    """Return a shell command that prints an answer and what it used, as claude.py does, split so each chunk is partial."""
    text = f"Two.{tidy.USAGE_MARK}{json.dumps(asdict(USAGE))}{tidy.USAGE_MARK}"
    (tmp_path / "start").write_text(text[:20])
    (tmp_path / "end").write_text(text[20:])
    return f"cat {tmp_path}/start; sleep 0.5; cat {tmp_path}/end"


@pytest.fixture
def started(tmp_path):
    """Return a shell command that prints what is known when Claude starts to reply, as claude.py does."""
    (tmp_path / "started").write_text(f"{tidy.USAGE_MARK}{json.dumps(asdict(STARTED))}{tidy.USAGE_MARK}")
    return f"cat {tmp_path}/started"


def test_what_an_answer_used_so_far_comes_before_its_words(fake_uv, started, used):
    fake_uv(f"cat > /dev/null; {started}; echo One.; sleep 0.5; {used}")
    assert read_answer() == [STARTED, "One.\n", "Two.", USAGE]


@pytest.mark.parametrize("has_started", [True, False])
def test_an_answer_that_takes_too_long_says_what_is_known_of_its_use(fake_uv, started, monkeypatch, has_started):
    fake_uv(f"cat > /dev/null; {started if has_started else ':'}; while :; do sleep 0.05; done")
    monkeypatch.setattr(models, "MODEL_TIMEOUT", 1)

    async def read():
        parts = []
        with pytest.raises(models.AnswerError, match="claude-opus-5-5 took too long"):
            async for part in models.run_answer("system", "user"):
                parts.append(part)
        return parts

    assert asyncio.run(read()) == [STARTED if has_started else models.UNKNOWN]


@pytest.mark.parametrize("has_started", [True, False])
def test_a_claude_tidy_that_takes_too_long_says_what_is_known_of_its_use(fake_uv, started, monkeypatch, has_started):
    fake_uv(f"cat > /dev/null; {started if has_started else ':'}; while :; do sleep 0.05; done")
    monkeypatch.setattr(models, "MODEL_TIMEOUT", 1)
    with pytest.raises(TidyError, match="claude-opus-5-5 took too long") as error:
        asyncio.run(models.run_tidy("system", "user"))
    assert error.value.usage == (STARTED if has_started else models.UNKNOWN)


def test_a_claude_tidy_that_stops_early_says_what_it_used_so_far(fake_uv, started):
    fake_uv(f"cat > /dev/null; {started}; exit 1")
    with pytest.raises(TidyError, match="claude-opus-5-5 stopped early") as error:
        asyncio.run(models.run_tidy("system", "user"))
    assert error.value.usage == STARTED


def test_what_an_answer_used_is_read_and_kept_out_of_its_words(fake_uv, used):
    fake_uv(f"cat > /dev/null; echo One.; sleep 0.5; {used}")
    assert read_answer() == ["One.\n", "Two.", USAGE]


def test_an_answer_that_is_cut_short_still_says_what_it_used(fake_uv, used):
    fake_uv(f"cat > /dev/null; {used}; exit {TOO_LONG}")

    async def read():
        parts = []
        with pytest.raises(models.AnswerError, match="The answer was cut short"):
            async for part in models.run_answer("system", "user"):
                parts.append(part)
        return parts

    assert asyncio.run(read()) == ["Two.", USAGE]


@pytest.mark.parametrize("code", [REFUSED, TOO_LONG])
def test_a_claude_tidy_that_is_refused_or_cut_short_still_says_what_it_used(fake_uv, used, code):
    fake_uv(f"cat > /dev/null; {used}; exit {code}")
    with pytest.raises(TidyError) as error:
        asyncio.run(models.run_tidy("system", "user"))
    assert error.value.usage == USAGE


def test_what_claude_tidy_used_is_returned_with_its_answer(fake_uv, started, used):
    fake_uv(f"cat > /dev/null; {started}; {used}")
    assert asyncio.run(models.run_tidy("system", "user")) == ("Two.", USAGE)


MESSAGE_START = {
    "type": "message_start",
    "message": {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "content": [],
        "model": "claude-opus-5-5",
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {
            "input_tokens": 1204,
            "cache_creation_input_tokens": 20,
            "cache_read_input_tokens": 5300,
            "output_tokens": 1,
        },
    },
}
REPLY = [
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Two"}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": " words."}},
    {"type": "content_block_stop", "index": 0},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 164}},
    {"type": "message_stop"},
]


@pytest.fixture
def run_claude_py(monkeypatch):
    """Return a function that runs the real claude.py against a stand-in for Anthropic's API, and returns what it printed.

    The stand-in streams the events it is given, then ends the reply.
    """
    servers = []

    def run(events, *options):
        class Api(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                run.requests.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                for event in events:
                    self.wfile.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode())

            def log_message(self, *args):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Api)
        servers.append(server)
        threading.Thread(target=server.serve_forever).start()
        monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{server.server_port}")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
        monkeypatch.setenv("TRANSCRIBE_CLAUDE_MODEL", "claude-asked-for")  # the reply names another, as after a fallback
        command = [sys.executable, str(live.HERE / "claude.py"), *options]
        process = subprocess.run(
            command, input=json.dumps(["system", "user"]), stdout=subprocess.PIPE, text=True, timeout=30, check=False
        )
        return process.stdout

    run.requests = []  # what the stand-in was sent
    yield run
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("options", [(), ("--answer",)])
def test_claude_py_prints_what_is_known_before_the_words_and_the_total_after_them(run_claude_py, options):
    before, after = (f"{tidy.USAGE_MARK}{json.dumps(asdict(usage))}{tidy.USAGE_MARK}" for usage in (STARTED, USAGE))
    assert run_claude_py([MESSAGE_START, *REPLY], *options) == f"{before}Two words.{after}"


@pytest.mark.parametrize("options", [(), ("--answer",)])
def test_claude_py_says_what_is_known_if_the_reply_breaks_off(run_claude_py, options):
    failed = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    assert run_claude_py([MESSAGE_START, failed], *options) == (
        f"{tidy.USAGE_MARK}{json.dumps(asdict(STARTED))}{tidy.USAGE_MARK}"
    )


def test_claude_py_caches_the_system_message_of_a_question(run_claude_py):
    run_claude_py([MESSAGE_START, *REPLY], "--answer")
    [request] = run_claude_py.requests
    assert request["system"] == [{"type": "text", "text": "system", "cache_control": {"type": "ephemeral"}}]
    assert request["messages"] == [{"role": "user", "content": "user"}]
    assert request["output_config"] == {"effort": "low"}


@pytest.fixture
def run_model_server_py(monkeypatch):
    """Return a function that runs the real model_server.py against a stand-in for a model server.

    Each reply is a status and a body. A body that is a list is streamed, one chunk to an item.
    """
    servers = []

    def run(*replies, key="", options=("--answer",)):
        replies = iter(replies)

        class Api(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                sent = json.loads(self.rfile.read(int(self.headers["content-length"])))
                run.requests.append((self.path, self.headers["authorization"], sent))
                status, body = next(replies)
                self.send_response(status)
                if status == 302:
                    self.send_header("location", "/elsewhere")
                self.end_headers()
                chunks = [body] if isinstance(body, str) else [f"data: {json.dumps(chunk)}\n\n" for chunk in body] + ["data: [DONE]\n\n"]
                self.wfile.write("".join(chunks).encode())

            def do_GET(self):  # what a redirect would turn the request into
                run.requests.append((self.path, self.headers["authorization"], None))
                self.send_response(200)
                self.end_headers()

            def log_message(self, *args):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Api)
        servers.append(server)
        threading.Thread(target=server.serve_forever).start()
        monkeypatch.setenv("TRANSCRIBE_MODEL_URL", f"http://127.0.0.1:{server.server_port}/v1/")
        monkeypatch.setenv("TRANSCRIBE_MODEL", "small-model")
        monkeypatch.setenv("TRANSCRIBE_MODEL_KEY", key)
        return ask_model_server_py(*options)

    run.requests = []  # the path, the key and the body of each request
    yield run
    for server in servers:
        server.shutdown()
        server.server_close()


def ask_model_server_py(*options):
    command = [sys.executable, str(live.HERE / "model_server.py"), *options]
    return subprocess.run(command, input=json.dumps(["system", "café"]), capture_output=True, text=True, timeout=30, check=False)


def says(*texts, finish="stop", usage=True):
    """Return the chunks of a reply, as servers with an OpenAI-style API send them."""
    chunks = [{"choices": [{"delta": {"content": text}, "finish_reason": None}]} for text in texts]
    chunks.append({"choices": [{"delta": {}, "finish_reason": finish}]})
    return [*chunks, {"choices": [], "usage": {"prompt_tokens": 1204, "completion_tokens": 164}}] if usage else chunks


def marked(*counts):
    return f"{tidy.USAGE_MARK}{json.dumps(asdict(models.Usage('small-model', *counts)))}{tidy.USAGE_MARK}"


NOT_KNOWN, KNOWN = marked(None, None, None, None), marked(1204, 0, 0, 164)


def test_model_server_py_asks_the_model_named_and_prints_its_words_and_what_it_used(run_model_server_py):
    done = run_model_server_py((200, says("Two", f" wo{tidy.USAGE_MARK}rds.")), key="secret")
    assert (done.returncode, done.stdout, done.stderr) == (0, f"{NOT_KNOWN}Two words.{KNOWN}", "")
    [(path, key, sent)] = run_model_server_py.requests
    assert (path, key) == ("/v1/chat/completions", "Bearer secret")
    assert sent == {
        "model": "small-model",
        "messages": [{"role": "system", "content": "system"}, {"role": "user", "content": "café"}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": 8000,
    }


def test_model_server_py_needs_no_key_and_no_report_of_what_was_used(run_model_server_py):
    done = run_model_server_py((200, says("Yes.", usage=False)))
    assert (done.returncode, done.stdout) == (0, f"{NOT_KNOWN}Yes.")
    assert run_model_server_py.requests[0][1] is None


@pytest.mark.parametrize(
    ("texts", "shown"),
    [
        (("<th", "ink>\nLet me", " see.</thi", "nk>\n\n", "Two."), "Two."),
        (("<think></think>Two.",), "Two."),
        (("<think>Never ends",), ""),
        (("<", "b> is a tag."), "<b> is a tag."),
        (("<",), "<"),
        (("Use <think> tags", "</think>."), "Use <think> tags</think>."),
    ],
)
def test_model_server_py_leaves_out_a_models_thinking(run_model_server_py, texts, shown):
    assert run_model_server_py((200, says(*texts))).stdout == f"{NOT_KNOWN}{shown}{KNOWN}"


@pytest.mark.parametrize(
    ("status", "code"), [(401, NO_KEY), (403, NO_KEY), (404, MODEL_MISSING), (400, REJECTED), (413, REJECTED), (500, REJECTED)]
)
def test_model_server_py_says_why_a_server_refused(run_model_server_py, status, code):
    done = run_model_server_py((status, "the server's own words"))
    assert (done.returncode, done.stdout) == (code, "")
    assert done.stderr == f"The model server said {status}: the server's own words\n"


def test_model_server_py_uses_the_other_name_for_the_limit_if_the_server_asks_for_it(run_model_server_py):
    done = run_model_server_py((400, "Use 'max_completion_tokens' instead."), (200, says("Yes.")))
    assert (done.returncode, done.stdout) == (0, f"{NOT_KNOWN}Yes.{KNOWN}")
    first, second = (sent for _, _, sent in run_model_server_py.requests)
    assert second == {**{name: value for name, value in first.items() if name != "max_tokens"}, "max_completion_tokens": 8000}


@pytest.mark.parametrize(("finish", "code"), [("length", TOO_LONG), ("content_filter", REFUSED)])
def test_model_server_py_says_when_an_answer_was_cut_short_or_refused(run_model_server_py, finish, code):
    done = run_model_server_py((200, says("Two", finish=finish)))
    assert (done.returncode, done.stdout) == (code, f"{NOT_KNOWN}Two{KNOWN}")


def test_model_server_py_stops_at_an_error_part_way(run_model_server_py):
    done = run_model_server_py((200, [*says("Two")[:1], {"error": {"message": "out of memory"}}]))
    assert (done.returncode, done.stdout) == (REJECTED, f"{NOT_KNOWN}Two")
    assert "out of memory" in done.stderr


def test_model_server_py_leaves_thinking_with_no_start_out_of_a_draft(run_model_server_py):
    done = run_model_server_py((200, says("# A plan\nLet me see.</think>\n\n", "SUMMARY: Fine.")), options=())
    assert (done.returncode, done.stdout) == (0, f"{NOT_KNOWN}SUMMARY: Fine.{KNOWN}")


@pytest.mark.parametrize(
    ("body", "code", "said"),
    [
        ("".join(f"data: {json.dumps(chunk)}\n\n" for chunk in says("It is fr")[:1]), REJECTED, "stopped part way"),
        ("".join(f"data: {json.dumps(chunk)}\n\n" for chunk in says("It", finish="error")), REJECTED, "stopped part way"),
        ('{"error": "Unexpected endpoint"}', MODEL_MISSING, "Unexpected endpoint"),
        ("", MODEL_MISSING, "did not send a reply"),
    ],
)
def test_model_server_py_says_when_a_reply_is_not_whole(run_model_server_py, body, code, said):
    done = run_model_server_py((200, body))
    assert done.returncode == code
    assert said in done.stderr


def test_model_server_py_never_follows_a_redirect(run_model_server_py):
    done = run_model_server_py((302, ""), key="secret")
    assert (done.returncode, done.stdout) == (MODEL_MISSING, "")
    assert [path for path, _, _ in run_model_server_py.requests] == ["/v1/chat/completions"]


def test_model_server_py_uses_no_proxy_for_a_server_on_this_mac(run_model_server_py, monkeypatch):
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")  # nothing answers there
    done = run_model_server_py((200, says("Yes.")))
    assert (done.returncode, done.stdout) == (0, f"{NOT_KNOWN}Yes.{KNOWN}")


def test_model_server_py_says_when_the_server_is_not_running(local_model):
    done = ask_model_server_py()
    assert (done.returncode, done.stdout) == (OFFLINE, "")


@pytest.mark.parametrize("text", ["", "yes", "{}", '{"help": true, "file": null}'])
def test_a_text_message_other_than_stop_asks_claude_nothing_and_keeps_the_session(tmp_path, text):
    asked = []

    async def answer(system, user):
        asked.append(user)
        yield "Yes."

    client = TestClient(answer_app(tmp_path, answer), base_url=live.ORIGIN)
    with client, client.websocket_connect(LIVE, headers={"origin": live.ORIGIN}) as ws:
        ws.send_text(text)
        ws.send_bytes(speech(0, 4).tobytes())
        ws.send_text("stop")
        while "done" not in (message := json.loads(ws.receive_text())):
            pass
    assert (tmp_path / message["saved"]).read_text().endswith("] Word0 word1 word2 Margaret\n")
    assert asked == []


def upload(client, content, filename="standup.m4a", speakers=False, headers=None):
    """Send a file as the page does."""
    headers = {"origin": live.ORIGIN} if headers is None else headers
    params = {"filename": filename, "speakers": "1" if speakers else "0"}
    return client.post("/file", params=params, content=content.encode(), headers=headers)


FILE = "0 1.5 Thanks for coming.\n1.6 3 Is the room booked?\n9 10 Yes, until five.\n"


def test_a_file_is_saved_and_its_sentences_are_grouped_into_paragraphs(client, tmp_path):
    response = upload(client, FILE)
    assert response.status_code == 200
    name = response.json()["name"]
    assert response.json()["saved"] == f"transcripts/{name}.md"
    assert [(p["speaker"], p["start"], p["end"], p["final"]) for p in response.json()["paragraphs"]] == [
        ("", 0, 3, "Thanks for coming. Is the room booked?"),
        ("", 9, 10, "Yes, until five."),
    ]
    folder = tmp_path / "transcripts"
    assert sorted(path.name for path in folder.iterdir()) == [f"{name}-file.m4a", f"{name}.md"]
    assert (folder / f"{name}-file.m4a").read_text() == FILE
    text = (folder / f"{name}.md").read_text()
    assert text.startswith("# Transcript of standup.m4a, ")
    assert text.endswith("\n\n[00:00:00] Thanks for coming. Is the room booked?\n\n[00:00:09] Yes, until five.\n")


def test_a_file_can_have_its_speakers_labelled_and_tidied(client, tmp_path):
    name = upload(client, FILE, speakers=True).json()["name"]
    lines = tidy.read_transcript((tmp_path / "transcripts" / f"{name}.md").read_text())
    assert [(line.start, line.speaker) for line in lines] == [(0, "Speaker 2"), (1, "Speaker 1"), (9, "Speaker 2")]
    response = client.post("/tidy", params={"name": name}, content=b"room", headers={"origin": live.ORIGIN})
    assert response.status_code == 200
    assert [(p["speaker"], p["final"]) for p in response.json()["paragraphs"]] == [
        ("Speaker 2", "Thanks for coming."),
        ("Speaker 1", "Is the room booked?"),
        ("Speaker 2", "Yes, until five."),
    ]
    assert (tmp_path / "transcripts" / f"{name}-tidy.md").exists()


@pytest.mark.parametrize(
    ("params", "options"), [({}, (False, False)), ({"clean": "1"}, (False, True)), ({"speakers": "1", "clean": "1"}, (True, True))]
)
def test_a_file_is_transcribed_with_the_boxes_that_were_ticked(tmp_path, params, options):
    asked = []

    async def transcribe_file(path, speakers, clean):
        asked.append((speakers, clean))
        return await fake_transcribe_file(path, speakers)

    app = live.create_app(fake_transcribe, fake_write, transcribe_file, tmp_path / "transcripts", fake_answer, tmp_path / "reference")
    with TestClient(app, base_url=live.ORIGIN) as client:
        response = client.post(
            "/file", params={"filename": "a.m4a", **params}, content=FILE.encode(), headers={"origin": live.ORIGIN}
        )
    assert response.status_code == 200
    assert asked == [options]


def test_a_file_that_cannot_be_transcribed_says_why(client, tmp_path):
    response = upload(client, "")
    assert (response.status_code, response.text) == (500, "The file is empty.")
    assert list((tmp_path / "transcripts").iterdir()) == []


@pytest.mark.parametrize("filename", ["notes.txt", "standup", "../standup.m4a.exe", ""])
def test_only_sound_files_are_accepted(client, tmp_path, filename):
    response = upload(client, FILE, filename=filename)
    assert (response.status_code, response.text) == (415, "Choose an M4A, MP3 or WAV file.")
    assert not (tmp_path / "transcripts").exists()


def test_a_file_name_cannot_leave_the_folder(client, tmp_path):
    name = upload(client, FILE, filename="../../Standup.WAV").json()["name"]
    assert sorted(path.name for path in (tmp_path / "transcripts").iterdir()) == [f"{name}-file.wav", f"{name}.md"]
    assert (tmp_path / "transcripts" / f"{name}.md").read_text().startswith("# Transcript of Standup.WAV, ")


@pytest.mark.parametrize("headers", [{}, {"origin": "https://example.com"}])
def test_other_websites_cannot_send_files(client, tmp_path, headers):
    assert upload(client, FILE, headers=headers).status_code == 403
    assert not (tmp_path / "transcripts").exists()


def test_only_one_file_is_transcribed_at_a_time(tmp_path):
    started, release = asyncio.Event(), asyncio.Event()

    async def slow(path, speakers, clean):
        started.set()
        await release.wait()
        return await fake_transcribe_file(path, speakers, clean)

    async def run():
        app = live.create_app(fake_transcribe, fake_write, slow, tmp_path / "transcripts", fake_answer, tmp_path / "reference")
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(transport=transport, base_url=live.ORIGIN) as client:
            params, headers = {"filename": "a.m4a"}, {"origin": live.ORIGIN}
            first = asyncio.create_task(client.post("/file", params=params, content=FILE, headers=headers))
            await started.wait()
            second = await client.post("/file", params=params, content=FILE, headers=headers)
            release.set()
            return (await first).status_code, second.status_code, second.text

    assert asyncio.run(run()) == (200, 409, "Another file is being transcribed. Wait for it to finish, then try again.")


def test_the_speaker_check_is_passed_to_the_page(client, monkeypatch):
    monkeypatch.setattr(setup_check, "speaker_model_ready", lambda: False)
    assert client.get("/speakers").json() is False
    monkeypatch.setattr(setup_check, "speaker_model_ready", lambda: True)
    assert client.get("/speakers").json() is True


def test_the_page_is_told_which_model_is_connected_and_where_text_goes(client, monkeypatch):
    claude = {"name": "claude-opus-5-5", "script": "claude.py", "place": "Anthropic"}
    assert client.get("/model").json() == claude
    monkeypatch.setattr(tidy, "has_credentials", lambda: False)
    assert client.get("/model").json() is None


def reveal(client, name=NAME, file="transcript", headers=None):
    """Ask to see a saved file in Finder, as the page does."""
    headers = {"origin": live.ORIGIN} if headers is None else headers
    return client.post("/reveal", params={"name": name, "file": file}, headers=headers)


@pytest.mark.parametrize(("file", "saved"), [("transcript", f"{NAME}.md"), ("tidy", f"{NAME}-tidy.md")])
def test_a_saved_file_is_shown_in_finder(client, transcripts, shown, file, saved):
    for each in (f"{NAME}.md", f"{NAME}-tidy.md", f"{NAME}-notes.md"):
        (transcripts / each).write_text("saved")
    assert reveal(client, file=file).status_code == 204
    assert shown == [transcripts / saved]


def test_a_file_that_has_gone_is_not_shown_and_the_page_is_told_what_to_do(client, transcripts, shown):
    response = reveal(client, file="tidy")
    assert (response.status_code, response.text) == (404, f"transcripts/{NAME}-tidy.md is missing. Put it back, then try again.")
    assert shown == []


def test_a_folder_that_has_gone_is_not_shown_or_made_again(client, tmp_path, shown):
    response = reveal(client)
    assert (response.status_code, response.text) == (404, f"transcripts/{NAME}.md is missing. Put it back, then try again.")
    assert shown == []
    assert not (tmp_path / "transcripts").exists()


@pytest.mark.parametrize("headers", [{}, {"origin": "https://example.com"}, {"origin": "null"}])
def test_other_websites_cannot_open_finder(client, transcripts, shown, headers):
    assert reveal(client, headers=headers).status_code == 403
    assert shown == []


@pytest.mark.parametrize(
    ("name", "file"),
    [("", "transcript"), (f"../{NAME}", "transcript"), (f"{NAME}x", "transcript"), (NAME, ""), (NAME, "notes"), (NAME, "../tidy")],
)
def test_finder_is_shown_only_the_files_of_a_session(client, transcripts, tmp_path, shown, name, file):
    (tmp_path / f"{NAME}.md").write_text("outside the folder")
    assert reveal(client, name, file).status_code == 400
    assert shown == []


def test_finder_is_opened_with_the_file_selected(tmp_path, fake_uv):
    fake_uv("true")  # only so that the folder of fake commands exists
    (tmp_path / "bin" / "open").write_text(f'#!/bin/sh\necho "$@" > {tmp_path}/args\n')
    (tmp_path / "bin" / "open").chmod(0o755)
    live.show_in_finder(tmp_path / "a b.md")
    assert (tmp_path / "args").read_text() == f"-R {tmp_path}/a b.md\n"


def fake_setup(monkeypatch, tmp_path, packages, models, helper, credentials):
    """Stand in for this Mac: the scripts whose packages are installed, the models downloaded, and the rest."""
    monkeypatch.setattr(setup_check, "packages_ready", lambda script: script in packages)
    monkeypatch.setattr(setup_check, "model_ready", lambda model, file: model in models)
    monkeypatch.setattr(setup_check, "CALL_AUDIO_APP", tmp_path / "CallAudio.app")
    if helper:
        setup_check.TITLE_WRITER.write_text("#!/bin/sh\necho ready\n")
        setup_check.TITLE_WRITER.chmod(0o755)
        (tmp_path / "CallAudio.app" / "Contents" / "MacOS").mkdir(parents=True)
        (tmp_path / "CallAudio.app" / "Contents" / "MacOS" / "CallAudio").write_text("")
    monkeypatch.setattr(tidy, "has_credentials", lambda: credentials)
    monkeypatch.delenv("TRANSCRIBE_LANGUAGE", raising=False)


def test_the_set_up_check_lists_every_step_as_done_on_a_mac_with_everything(monkeypatch, tmp_path):
    models = {setup_check.MODEL_ID, setup_check.SPEAKER_MODEL_ID}
    fake_setup(monkeypatch, tmp_path, {"transcribe.py", "claude.py", "mcp_server.py"}, models, True, True)
    monkeypatch.setenv("TRANSCRIBE_LANGUAGE", "fr")
    monkeypatch.setenv("TRANSCRIBE_CLAUDE_MODEL", "claude-test")
    report, ready = setup_check.check_setup()
    assert report == (
        "1. Transcribe: done\n"
        "2. Label speakers: done\n"
        "3. Record an app: done\n"
        "4. Connect a model: done\n"
        "5. Search from Claude: done\n"
        "6. Write titles: done\n"
        "Language: fr\n"
        "Model: claude-test, through Anthropic"
    )
    assert ready is True


def test_the_set_up_check_says_how_to_finish_each_step_on_a_mac_with_only_step_1(monkeypatch, tmp_path):
    fake_setup(monkeypatch, tmp_path, {"transcribe.py"}, {setup_check.MODEL_ID}, False, False)
    report, ready = setup_check.check_setup()
    assert report == (
        "1. Transcribe: done\n"
        "2. Label speakers: not done. Still to do: follow step 2 in SETUP.md.\n"
        "3. Record an app: not done. Still to do: run `./call_audio/build.sh`.\n"
        "4. Connect a model: not done. Still to do: add a key, or the address and name of a model, as step 4 in SETUP.md says.\n"
        "5. Search from Claude: not done. Still to do: follow step 5 in SETUP.md.\n"
        "6. Write titles: not done. Still to do: run `./title_writer/build.sh`.\n"
        "Language: en\n"
        "Model: none"
    )
    assert ready is True


@pytest.mark.parametrize(
    ("packages", "models", "todo"),
    [
        (set(), {setup_check.MODEL_ID}, "run `uv sync --script transcribe.py`"),
        ({"transcribe.py"}, set(), "run `uvx --from huggingface_hub hf download CohereLabs/cohere-transcribe-2.0-nano`"),
    ],
)
def test_the_set_up_check_fails_until_step_1_is_done(monkeypatch, tmp_path, packages, models, todo):
    fake_setup(monkeypatch, tmp_path, packages, models, True, True)
    report, ready = setup_check.check_setup()
    assert report.splitlines()[0] == f"1. Transcribe: not done. Still to do: {todo}."
    assert ready is False


def test_the_set_up_check_asks_for_claudes_package_only_if_claude_is_used(monkeypatch, tmp_path, request):
    fake_setup(monkeypatch, tmp_path, {"transcribe.py"}, {setup_check.MODEL_ID}, False, True)
    assert setup_check.check_setup()[0].splitlines()[3] == "4. Connect a model: not done. Still to do: run `uv sync --script claude.py`."
    request.getfixturevalue("local_model")
    report = setup_check.check_setup()[0].splitlines()
    assert (report[3], report[-1]) == ("4. Connect a model: done", "Model: small-model, through a model server on this Mac")


@pytest.mark.parametrize(("ready", "code"), [(True, 0), (False, 1)])
def test_the_set_up_check_prints_its_report_and_never_opens_the_port(monkeypatch, capsys, ready, code):
    def refuse(*args, **kwargs):
        raise AssertionError("the check must not open the port, the model or the browser")

    monkeypatch.setattr(sys, "argv", ["live.py", "--check"])
    monkeypatch.setattr(live, "load_env", lambda path: None)
    monkeypatch.setattr(setup_check, "check_setup", lambda: ("The report", ready))
    for name in ("load_transcriber", "create_app"):
        monkeypatch.setattr(live, name, refuse)
    monkeypatch.setattr(live.socket, "create_server", refuse)
    monkeypatch.setattr(webbrowser, "open", refuse)
    with pytest.raises(SystemExit) as stopped:
        live.main()
    assert stopped.value.code == code
    assert capsys.readouterr().out == "The report\n"


def test_starting_says_where_the_page_is_and_opens_no_browser_tab(monkeypatch, capsys, tmp_path):
    (tmp_path / "transcripts").mkdir()
    marker = tmp_path / "transcripts" / f"{NAME}{live.RECORDING}"
    marker.touch()  # left by a crash
    monkeypatch.setattr(live, "HERE", tmp_path)
    ran = []

    class Server:
        def __init__(self, config):
            self.app = config.app

        def run(self, sockets):
            ran.append((self.app, sockets))

    opened = []
    app, listener = live.Starlette(), object()
    monkeypatch.setattr(sys, "argv", ["live.py"])
    monkeypatch.setattr(live, "load_env", lambda path: None)
    monkeypatch.setattr(live, "load_transcriber", lambda: fake_transcribe)
    monkeypatch.setattr(live, "create_app", lambda *args: app)
    monkeypatch.setattr(live.socket, "create_server", lambda address: listener)
    monkeypatch.setattr(live.uvicorn, "Server", Server)
    monkeypatch.setattr(webbrowser, "open", opened.append)
    monkeypatch.setattr(live.subprocess, "run", lambda command, **options: opened.append(command))
    live.main()
    assert opened == []
    assert ran == [(app, [listener])]
    assert not marker.exists()
    assert capsys.readouterr().out == "Loading the model...\nReady at http://localhost:8778 (press Ctrl+C to quit)\n"


def test_packages_are_checked_with_uv_without_the_network_or_a_change(fake_uv, tmp_path):
    fake_uv(f'echo "$@" > {tmp_path}/args; [ "$5" = "{live.HERE}/claude.py" ]')
    assert setup_check.packages_ready("claude.py") is True
    assert (tmp_path / "args").read_text().split() == ["sync", "--offline", "--check", "--script", str(live.HERE / "claude.py")]
    assert setup_check.packages_ready("tidy.py") is False


def test_timed_words_become_sentences_split_at_each_change_of_speaker():
    words = [
        {"text": "Hi.", "start": 0.0, "end": 0.5, "speaker": "Speaker 1"},
        {"text": "Is", "start": 0.6, "end": 0.8, "speaker": "Speaker 1"},
        {"text": "it", "start": 0.8, "end": 1.0, "speaker": "Speaker 1"},
        {"text": "booked?”", "start": 1.0, "end": 1.4, "speaker": "Speaker 1"},
        {"text": "Yes", "start": 2.0, "end": 2.3, "speaker": "Speaker 2"},
        {"text": "it", "start": 2.3, "end": 2.4, "speaker": "Speaker 1"},
        {"text": "is", "start": 2.4, "end": 2.6, "speaker": "Speaker 1"},
    ]
    assert live.sentences(words) == [
        Segment("Speaker 1", 0.0, 0.5, "Hi.", True, (Word("Hi.", 0.0, 0.5),)),
        Segment(
            *("Speaker 1", 0.6, 1.4, "Is it booked?”", True),
            (Word("Is", 0.6, 0.8), Word("it", 0.8, 1.0), Word("booked?”", 1.0, 1.4)),
        ),
        Segment("Speaker 2", 2.0, 2.3, "Yes", True, (Word("Yes", 2.0, 2.3),)),
        Segment("Speaker 1", 2.3, 2.6, "it is", True, (Word("it", 2.3, 2.4), Word("is", 2.4, 2.6))),
    ]


def test_transcribe_py_is_run_offline_and_its_last_line_is_read(fake_uv, tmp_path):
    words = [{"text": "Hi.", "start": 0.0, "end": 0.5, "speaker": "Speaker 1"}]
    log = tmp_path / "args"
    fake_uv(f"echo \"$@\" > {log}; echo \"$HF_HUB_OFFLINE\" >> {log}; echo noise; echo '{json.dumps(words)}'")
    assert asyncio.run(live.run_transcribe(tmp_path / "a.m4a", True, True)) == [
        Segment("Speaker 1", 0.0, 0.5, "Hi.", True, (Word("Hi.", 0.0, 0.5),))
    ]
    args, offline = log.read_text().splitlines()
    assert args.split()[:4] == ["run", "--offline", "--quiet", "--script"]
    assert args.split()[-4:] == [str(tmp_path / "a.m4a"), "--json", "--speakers", "--clean"]
    assert offline == "1"


@pytest.mark.parametrize("script", ["exit 1", "echo '[]'; exit 2", "true", "echo 'Loaded.'", "echo '[{\"text\": \"Hi.\"}]'"])
def test_a_failed_transcribe_py_is_explained(fake_uv, tmp_path, script):
    fake_uv(script)
    with pytest.raises(live.FileError, match="Check that it plays"):
        asyncio.run(live.run_transcribe(tmp_path / "a.m4a", False, False))


def test_transcribe_py_is_stopped_if_it_takes_too_long(fake_uv, tmp_path, monkeypatch):
    fake_uv(f"trap 'echo stopped > {tmp_path}/log; exit' TERM; while :; do sleep 0.05; done")
    monkeypatch.setattr(live, "FILE_TIMEOUT", 1)
    with pytest.raises(live.FileError, match="took too long"):
        asyncio.run(live.run_transcribe(tmp_path / "a.m4a", False, False))
    assert (tmp_path / "log").read_text() == "stopped\n"


def play_audio(client, name, track, headers=None):
    """Ask for a session's audio as the page's player does."""
    headers = {"sec-fetch-site": "same-origin", "range": "bytes=2-5"} if headers is None else headers
    return client.get("/audio", params={"name": name, "track": track}, headers=headers)


@pytest.mark.parametrize("track", ["you", "them", "file"])
def test_each_track_of_a_session_can_be_played_from_any_point(client, transcripts, track):
    files = {"you": f"{NAME}-you.wav", "them": f"{NAME}-them.wav", "file": f"{NAME}-file.mp3", "": f"{NAME}-notes.md"}
    for each in files.values():
        (transcripts / each).write_text(f"0123456789 {each}")
    response = play_audio(client, NAME, track)
    assert (response.status_code, response.text) == (206, "2345")
    assert response.headers["content-range"] == f"bytes 2-5/{len(f'0123456789 {files[track]}')}"
    assert response.headers["content-type"] == {"you": "audio/wav", "them": "audio/wav", "file": "audio/mpeg"}[track]


@pytest.mark.parametrize("headers", [{}, {"sec-fetch-site": "none"}, {"origin": live.ORIGIN}])
def test_audio_can_be_opened_directly_or_by_our_page(client, transcripts, headers):
    (transcripts / f"{NAME}-file.m4a").write_text("sound")
    response = play_audio(client, NAME, "file", headers=headers)
    assert (response.status_code, response.text, response.headers["content-type"]) == (200, "sound", "audio/mp4")


def test_missing_audio_is_not_found(client, transcripts):
    (transcripts / f"{NAME}-file.txt").write_text("not sound")
    assert play_audio(client, NAME, "you").status_code == 404
    assert play_audio(client, NAME, "file").status_code == 404


@pytest.mark.parametrize(("name", "track"), [("../secret", "you"), (NAME, "notes"), (NAME, "../you"), ("", "you")])
def test_audio_cannot_be_read_outside_the_folder(client, transcripts, name, track):
    assert play_audio(client, name, track).status_code == 400


@pytest.mark.parametrize(
    "headers",
    [{"sec-fetch-site": "cross-site"}, {"sec-fetch-site": "same-site"}, {"origin": "https://example.com"}],
)
def test_other_websites_cannot_play_audio(client, transcripts, headers):
    (transcripts / f"{NAME}-you.wav").write_text("sound")
    assert play_audio(client, NAME, "you", headers=headers).status_code == 403


@pytest.mark.parametrize("headers", [{}, {"origin": "https://example.com"}])
def test_other_websites_cannot_connect(client, tmp_path, headers):
    with pytest.raises(WebSocketDisconnect) as error, client.websocket_connect(LIVE, headers=headers):
        pass
    assert error.value.code == 1008
    assert not (tmp_path / "transcripts").exists()


def test_other_host_names_are_refused(client):
    assert client.get("/", headers={"host": "example.com"}).status_code == 400


CALL_SESSION = (
    "# Call with Dana, 7 December 2026\n\n[00:00:00] You: Hello, my edit.\n\n[00:00:01] Them: thanks for coming is the room\n\n"
    "[00:00:04] You: I think so.\n\n[00:00:05] You: Let me check.\n\n[00:00:09] Them: yes until five\n"
)
LABELLED_CALL = (
    "# Call with Dana, 7 December 2026\n\n[00:00:00] You: Hello, my edit.\n\n[00:00:00] Speaker 2: Thanks for coming.\n\n"
    "[00:00:01] Speaker 1: Is the room booked?\n\n[00:00:04] You: I think so.\n\n[00:00:05] You: Let me check.\n\n"
    "[00:00:09] Speaker 2: Yes, until five.\n"
)


@pytest.fixture
def call(transcripts, monkeypatch):
    """Return the folder as a Call leaves it. The app's sound holds the lines fake_transcribe_file reads."""
    monkeypatch.setattr(setup_check, "speaker_model_ready", lambda: True)
    (transcripts / f"{NAME}.md").write_text(CALL_SESSION)
    (transcripts / f"{NAME}-them.wav").write_text(FILE)
    return transcripts


def label(client, name=NAME, headers=None, **params):
    """Ask for a session's speakers to be labelled, as the page does."""
    headers = {"origin": live.ORIGIN} if headers is None else headers
    return client.post("/label", params={"name": name, **params}, headers=headers)


def label_with(tmp_path, transcribe_file, **params):
    """Label the session with this stand-in for transcribe.py."""
    app = live.create_app(fake_transcribe, fake_write, transcribe_file, tmp_path / "transcripts", fake_answer, tmp_path / "reference")
    with TestClient(app, base_url=live.ORIGIN) as client:
        return label(client, **params)


def test_a_call_has_its_speakers_labelled_and_keeps_what_you_said(client, call):
    response = label(client)
    assert response.status_code == 200
    assert response.json()["saved"] == f"transcripts/{NAME}.md"
    assert [(p["speaker"], p["start"], p["final"]) for p in response.json()["paragraphs"]] == [
        ("You", 0, "Hello, my edit."),
        ("Speaker 2", 0, "Thanks for coming."),
        ("Speaker 1", 1.6, "Is the room booked?"),
        ("You", 4, "I think so."),
        ("You", 5, "Let me check."),
        ("Speaker 2", 9, "Yes, until five."),
    ]
    assert (call / f"{NAME}.md").read_text() == LABELLED_CALL
    assert sorted(path.name for path in call.iterdir()) == [f"{NAME}-before-labels.md", f"{NAME}-them.wav", f"{NAME}.md"]
    assert (call / f"{NAME}-before-labels.md").read_text() == CALL_SESSION


def label_talk(call, tmp_path, saved, *segments):
    """Label a call saved with these lines, whose app's sound holds these segments. Returns the lines it has now."""

    async def transcribe_file(path, speakers, clean):
        return list(segments)

    (call / f"{NAME}.md").write_text("# Transcript\n\n" + "\n\n".join(saved) + "\n")
    assert label_with(tmp_path, transcribe_file).status_code == 200
    return (call / f"{NAME}.md").read_text().removeprefix("# Transcript\n\n").rstrip("\n").split("\n\n")


def test_labelling_keeps_a_reply_between_the_sentences_it_was_said_between(call, tmp_path):
    saved = ["[00:00:10] Them: we moved it to may because", "[00:00:12] You: Yeah.", "[00:00:13] Them: of rain"]
    sentences = [
        Segment("Speaker 1", 10.2, 11.5, "We moved it.", True),
        Segment("Speaker 1", 11.7, 12.9, "It is in May.", True),
        Segment("Speaker 1", 13.2, 15.0, "That is because of rain.", True),
    ]
    assert label_talk(call, tmp_path, saved, *sentences) == [
        "[00:00:10] Speaker 1: We moved it. It is in May.",
        "[00:00:12] You: Yeah.",
        "[00:00:13] Speaker 1: That is because of rain.",
    ]


def test_labelling_keeps_a_reply_in_the_middle_of_a_long_sentence(call, tmp_path):
    saved = ["[00:00:00] Them: we moved it to", "[00:00:03] You: Yeah.", "[00:00:05] Them: may because of rain"]
    assert label_talk(call, tmp_path, saved, replace(LONG, speaker="Speaker 1", start=1)) == [
        "[00:00:01] Speaker 1: We moved it",
        "[00:00:03] You: Yeah.",
        "[00:00:04] Speaker 1: to May because of rain.",
    ]


def test_a_note_typed_in_a_call_does_not_cut_what_was_said(call, tmp_path):
    saved = ["[00:00:00] Them: we moved it to may because of rain", "A note I typed in."]
    assert label_talk(call, tmp_path, saved, replace(LONG, speaker="Speaker 1", start=1))[-1] == f"[00:00:01] Speaker 1: {LONG.text}"


def test_labelling_a_session_twice_changes_nothing_more(client, call):
    assert label(client).status_code == 200
    assert label(client).status_code == 200
    assert (call / f"{NAME}.md").read_text() == LABELLED_CALL
    assert (call / f"{NAME}-before-labels.md").read_text() == CALL_SESSION  # the copy is of the text as the session left it


def test_a_listen_session_has_every_paragraph_replaced(client, call):
    heading = "# Transcript, 7 December 2026, 20:53"
    (call / f"{NAME}.md").write_text(f"{heading}\n\n[00:00:00] thanks for coming is the room\n\n[00:00:09] yes until five\n")
    assert label(client).status_code == 200
    assert (call / f"{NAME}.md").read_text() == (
        f"{heading}\n\n[00:00:00] Speaker 2: Thanks for coming.\n\n[00:00:01] Speaker 1: Is the room booked?\n\n"
        "[00:00:09] Speaker 2: Yes, until five.\n"
    )


def test_labelling_keeps_what_the_user_added_or_renamed_in_a_call(client, call):
    (call / f"{NAME}-you.wav").write_text("")
    edited = (
        "[00:00:00] Priya: Hello, I renamed myself.\n\n[00:00:01] Them: thanks for coming\nMy note under it.\n\nA note I typed in.\n\n"
        "[00:00:04] You: I think so.\nA second line I added.\n\n[00:00:09] Them: yes until five\n"
    )
    (call / f"{NAME}.md").write_text(edited)
    assert label(client).status_code == 200
    assert (call / f"{NAME}.md").read_text() == (
        "[00:00:00] Priya: Hello, I renamed myself.\n\n[00:00:00] Speaker 2: Thanks for coming.\n\n[00:00:01] Speaker 1: Is the room booked?\n\n"
        "My note under it.\n\nA note I typed in.\n\n[00:00:04] You: I think so.\nA second line I added.\n\n[00:00:09] Speaker 2: Yes, until five.\n"
    )


def test_a_reply_in_the_same_second_stays_after_the_question(client, call):
    (call / f"{NAME}.md").write_text("# Transcript\n\n[00:00:00] Them: thanks for coming\n\n[00:00:00] You: Hello.\n\n[00:00:09] You: Good.\n")
    assert label(client).status_code == 200
    assert (call / f"{NAME}.md").read_text() == (
        "# Transcript\n\n[00:00:00] Speaker 2: Thanks for coming.\n\n[00:00:00] You: Hello.\n\n[00:00:01] Speaker 1: Is the room booked?\n\n"
        "[00:00:09] You: Good.\n\n[00:00:09] Speaker 2: Yes, until five.\n"
    )


def test_a_labelled_call_can_be_tidied(client, call):
    assert label(client).status_code == 200
    response = client.post("/tidy", params={"name": NAME}, content=b"room", headers={"origin": live.ORIGIN})
    assert response.status_code == 200
    assert [p["speaker"] for p in response.json()["paragraphs"]] == ["You", "Speaker 2", "Speaker 1", "You", "You", "Speaker 2"]


@pytest.mark.parametrize(("params", "clean"), [({}, False), ({"clean": "1"}, True)])
def test_speakers_are_labelled_with_the_filler_words_box_as_it_is_set(call, tmp_path, params, clean):
    asked = []

    async def transcribe_file(path, speakers, clean):
        asked.append((path.name, speakers, clean))
        return await fake_transcribe_file(path, speakers)

    assert label_with(tmp_path, transcribe_file, **params).status_code == 200
    assert asked == [(f"{NAME}-them.wav", True, clean)]


def test_a_transcript_is_left_alone_when_the_apps_sound_has_no_speech(call, tmp_path):
    async def transcribe_file(path, speakers, clean):
        return []

    response = label_with(tmp_path, transcribe_file)
    assert (response.status_code, response.text) == (
        422,
        "No speech was found in the app's sound, so the transcript is as it was. Click a time in the transcript to hear what was recorded.",
    )
    assert (call / f"{NAME}.md").read_text() == CALL_SESSION


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (live.FileError("Could not transcribe the file. Check that it plays, then try again."), "Could not transcribe the file. Check that it plays, then try again."),
        (
            live.FileTooLong("Transcribing took too long. Try a shorter file."),
            (
                "Labelling took too long, so the transcript is as it was. For a session this long, run this in the terminal: "
                f"uv run transcribe.py transcripts/{NAME}-them.wav --speakers --timestamps"
            ),
        ),
    ],
)
def test_labelling_that_fails_says_what_to_do_and_leaves_the_transcript(call, tmp_path, error, message):
    async def transcribe_file(path, speakers, clean):
        raise error

    response = label_with(tmp_path, transcribe_file)
    assert (response.status_code, response.text) == (500, message)
    assert (call / f"{NAME}.md").read_text() == CALL_SESSION


def test_a_labelled_transcript_is_saved_if_the_folder_is_moved_meanwhile(call, tmp_path):
    async def transcribe_file(path, speakers, clean):
        found = await fake_transcribe_file(path, speakers)
        call.rename(tmp_path / "moved")
        return found

    assert label_with(tmp_path, transcribe_file).status_code == 200
    assert (tmp_path / "transcripts" / f"{NAME}.md").read_text() == LABELLED_CALL


def test_a_session_with_no_app_sound_cannot_be_labelled(client, call):
    (call / f"{NAME}-them.wav").unlink()
    response = label(client)
    assert (response.status_code, response.text) == (
        404,
        f"transcripts/{NAME}-them.wav is missing, so its speakers cannot be labelled. Put it back, then press Label speakers again.",
    )
    assert (call / f"{NAME}.md").read_text() == CALL_SESSION


def test_a_session_with_no_transcript_cannot_be_labelled(client, call):
    (call / f"{NAME}.md").unlink()
    response = label(client)
    assert (response.status_code, response.text) == (404, f"transcripts/{NAME}.md is missing. Put it back, then try again.")


def test_labelling_names_the_set_up_step_when_the_speaker_model_is_missing(client, call, monkeypatch):
    monkeypatch.setattr(setup_check, "speaker_model_ready", lambda: False)
    response = label(client)
    assert (response.status_code, response.text) == (
        409,
        "To label speakers, follow step 2 in SETUP.md, then press Label speakers again.",
    )
    assert (call / f"{NAME}.md").read_text() == CALL_SESSION


@pytest.mark.parametrize("headers", [{"origin": "https://example.com"}, {}])
def test_other_websites_cannot_label_speakers(client, call, headers):
    assert label(client, headers=headers).status_code == 403
    assert (call / f"{NAME}.md").read_text() == CALL_SESSION


@pytest.mark.parametrize("name", ["../2026-12-07-205316", "2026-12-07", ""])
def test_speakers_are_labelled_only_in_the_folder(client, call, name):
    assert label(client, name=name).status_code == 400


def test_speakers_are_not_labelled_while_a_file_is_transcribed(call, tmp_path):
    started, release = asyncio.Event(), asyncio.Event()

    async def slow(path, speakers, clean):
        started.set()
        await release.wait()
        return await fake_transcribe_file(path, speakers, clean)

    async def run():
        app = live.create_app(fake_transcribe, fake_write, slow, tmp_path / "transcripts", fake_answer, tmp_path / "reference")
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(transport=transport, base_url=live.ORIGIN) as client:
            headers = {"origin": live.ORIGIN}
            first = asyncio.create_task(client.post("/label", params={"name": NAME}, headers=headers))
            await started.wait()
            second = await client.post("/label", params={"name": NAME}, headers=headers)
            file = await client.post("/file", params={"filename": "a.m4a"}, content=FILE, headers=headers)
            release.set()
            assert (await first).status_code == 200
            started.clear()
            release.clear()
            upload = asyncio.create_task(client.post("/file", params={"filename": "a.m4a"}, content=FILE, headers=headers))
            await started.wait()
            third = await client.post("/label", params={"name": NAME}, headers=headers)
            release.set()
            assert (await upload).status_code == 200
            return (second.status_code, second.text), (file.status_code, file.text), (third.status_code, third.text)

    wait = "Another recording is being transcribed. Wait for it to finish, then press Label speakers again."
    assert asyncio.run(run()) == (
        (409, wait),
        (409, "Another file is being transcribed. Wait for it to finish, then try again."),
        (409, wait),
    )


HEADERS = {"origin": live.ORIGIN}


def save_sessions(folder):
    """Save one session of each kind, and files that are not sessions."""
    (folder / f"{NAME}.md").write_text(CALL_SESSION)
    for name, audio, text in (
        ("2026-12-08-090000", "-you.wav", "# Transcript, 8 December 2026, 09:00\n\n[00:00:02] A thought about beds, seeds and what to do with the old shed.\n"),
        ("2026-12-09-090000", "-them.wav", "# Transcript, 9 December 2026, 09:00\n\n[00:00:00] Note: hello.\n"),
        ("2026-12-10-090000", "-file.m4a", "# Transcript of a talk, part 2.m4a, 10 December 2026, 09:00\n\n[00:00:00] Speaker 1: Hello.\n"),
    ):
        (folder / f"{name}.md").write_text(text)
        (folder / f"{name}{audio}").write_text("")
    (folder / "2026-12-09-090000-notes.md").write_text("Loud\ncontext:  radio show \n")
    (folder / "2026-12-11-090000-you.wav").write_text("")  # no speech was heard, so it has no transcript
    (folder / "reading list.md").write_text("Not a session")


def test_the_sessions_are_listed_newest_first(client, transcripts):
    save_sessions(transcripts)
    assert client.post("/sessions", headers=HEADERS).json() == [
        {"name": "2026-12-10-090000", "kind": "file", "title": "a talk, part 2.m4a", "turns": [["Speaker 1", 0, "6"]]},
        {"name": "2026-12-09-090000", "kind": "listen", "title": "Radio show", "turns": [["", 0, "56"]]},
        {
            "name": "2026-12-08-090000",
            "kind": "me",
            "title": "A thought about beds, seeds and what to do",
            "turns": [["", 2, "1755534224335"]],
        },
        {
            "name": NAME,
            "kind": "call",  # its audio has gone, but it has You and Them
            "title": "Hello, my edit. thanks for coming is the room",
            "turns": [["You", 0, "625"], ["Them", 1, "636234"], ["You", 4, "153"], ["You", 5, "326"], ["Them", 9, "354"]],
        },
    ]


def test_a_session_is_marked_while_it_records_so_the_search_server_leaves_it_out(client, tmp_path):
    with client.websocket_connect(LIVE, headers={"origin": live.ORIGIN}) as ws:
        marker = tmp_path / "transcripts" / f"{json.loads(ws.receive_text())['name']}{live.RECORDING}"
        assert marker.exists()
        ws.close()
        deadline = time.monotonic() + 5
        while marker.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
    assert not marker.exists()


def test_no_folder_gives_an_empty_list(client):
    assert client.post("/sessions", headers=HEADERS).json() == []


def test_a_saved_session_is_sent_with_its_notes_draft_and_answers(client, transcripts, clock):
    (transcripts / f"{NAME}.md").write_text(TRANSCRIPT)
    put_notes(client, "Ring the café")
    draft = post_tidy(client, "Ring the café").json()
    post_question(client)
    saved = client.post("/session", params={"name": NAME}, headers=HEADERS).json()
    assert (saved["kind"], saved["title"], saved["notes"]) == ("call", "The library is free. I'll ring.", "Ring the café")
    assert saved["paragraphs"] == [
        {"speaker": "Them", "start": 1, "end": 1, "final": "The library is free.", "live": ""},
        {"speaker": "Them", "start": 9, "end": 9, "final": "I'll ring.", "live": ""},
    ]
    assert saved["draft"] == draft
    [item] = saved["answers"]
    assert (item["when"], item["asked"], item["files"]) == ("7 December 2026, 21:05", QUESTION, "Files sent: none")


def test_a_session_with_no_draft_or_answers_says_so(client, transcripts):
    (transcripts / f"{NAME}.md").write_text(TRANSCRIPT)
    (transcripts / f"{NAME}-tidy.md").write_text("I rewrote this myself.")
    saved = client.post("/session", params={"name": NAME}, headers=HEADERS).json()
    assert (saved["draft"], saved["answers"]) == (None, [])


def test_what_tidy_up_used_is_not_an_answer(clock):
    first = models.format_answer("Ask, 7 December 2026, 21:05", "Who books the room?", "Dana.", ["plan.md"], USAGE)
    last = models.format_answer("Ask, 7 December 2026, 21:09", "And when?", "Friday.", [], models.UNKNOWN)
    record = "\n\n".join(["# Model record", first, f"## Tidy up, 7 December 2026, 21:07\n\n{TOKENS}", last])
    assert models.read_record(record) == [
        {"when": "7 December 2026, 21:09", "asked": "And when?", "said": "Friday.", "files": "Files sent: none"},
        {"when": "7 December 2026, 21:05", "asked": "Who books the room?", "said": "Dana.", "files": "Files sent: plan.md"},
    ]


@pytest.mark.parametrize("path", ["/sessions", "/session", "/rename"])
def test_other_websites_cannot_read_or_rename_a_session(client, transcripts, path):
    (transcripts / f"{NAME}.md").write_text(CALL_SESSION)
    sent = json.dumps({"old": "Them", "new": "Dana"})
    assert client.post(path, params={"name": NAME}, content=sent, headers={"origin": "https://example.com"}).status_code == 403
    assert (transcripts / f"{NAME}.md").read_text() == CALL_SESSION


@pytest.mark.parametrize("path", ["/session", "/rename"])
def test_a_session_that_is_not_there_is_explained_and_a_bad_name_is_refused(client, path):
    sent = json.dumps({"old": "Them", "new": "Dana"})
    missing = client.post(path, params={"name": NAME}, content=sent, headers=HEADERS)
    assert missing.status_code == 404
    assert missing.text.startswith(f"transcripts/{NAME}.md is missing. Put it back, then ")
    assert client.post(path, params={"name": "../secrets"}, content=sent, headers=HEADERS).status_code == 400


def rename(client, old, new):
    return client.post("/rename", params={"name": NAME}, json={"old": old, "new": new}, headers=HEADERS)


def test_a_speaker_is_renamed_on_every_line_and_can_be_renamed_again(client, transcripts):
    path = transcripts / f"{NAME}.md"
    path.write_text(LABELLED_CALL)
    response = rename(client, "Speaker 2", "  Dana  (work) ")
    assert [p["speaker"] for p in response.json()] == ["You", "Dana (work)", "Speaker 1", "You", "You", "Dana (work)"]
    heading = "# Call with Dana, 7 December 2026\n\n"
    named = LABELLED_CALL.replace(heading, f"{heading}Speakers named in Verbatim: Dana (work)\n\n").replace("Speaker 2:", "Dana (work):")
    assert path.read_text() == named
    assert rename(client, "Speaker 1", "Sam").status_code == 200
    assert rename(client, "Dana (work)", "Dana").status_code == 200
    assert path.read_text() == (
        LABELLED_CALL.replace(heading, f"{heading}Speakers named in Verbatim: Sam, Dana\n\n").replace("Speaker 2:", "Dana:").replace("Speaker 1:", "Sam:")
    )
    assert client.post("/sessions", headers=HEADERS).json()[0]["turns"][1][0] == "Dana"


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("Speaker 1", " ", "Use a name of 1 to 40 characters, with no colon or comma."),
        ("Speaker 1", "a" * 41, "Use a name of 1 to 40 characters, with no colon or comma."),
        ("Speaker 1", "Sam: the boss", "Use a name of 1 to 40 characters, with no colon or comma."),
        ("Speaker 1", "Speaker 9", '"Speaker 9" is a label Verbatim uses. Choose another name.'),
        ("Speaker 1", "You", '"You" is a label Verbatim uses. Choose another name.'),
        ("Speaker 3", "Sam", "Speaker 3 is not in the saved transcript any more. Open the session again."),
        ("You", "Margaret", "You is not in the saved transcript any more. Open the session again."),
    ],
)
def test_a_name_that_cannot_be_used_is_explained(client, transcripts, old, new, message):
    (transcripts / f"{NAME}.md").write_text(LABELLED_CALL)
    response = rename(client, old, new)
    assert (response.status_code, response.text) == (409, message)
    assert (transcripts / f"{NAME}.md").read_text() == LABELLED_CALL


def test_two_speakers_cannot_share_a_name(client, transcripts):
    (transcripts / f"{NAME}.md").write_text(LABELLED_CALL)
    assert rename(client, "Speaker 1", "Sam").status_code == 200
    assert rename(client, "Speaker 2", "Sam").text == "Someone else in this session is called Sam. Choose another name."


def test_labelling_a_call_again_replaces_the_named_speakers(client, call):
    assert label(client).status_code == 200
    assert rename(client, "Speaker 2", "Dana").status_code == 200
    assert label(client).status_code == 200
    assert (call / f"{NAME}.md").read_text() == LABELLED_CALL


def test_a_line_about_speakers_that_the_user_typed_is_left_alone(client, call):
    typed = CALL_SESSION.replace("2026\n\n", "2026\n\nSpeakers: You, Ana and Bob from the bank\n\n", 1)
    (call / f"{NAME}.md").write_text(typed)
    assert label(client).status_code == 200
    assert (call / f"{NAME}.md").read_text() == LABELLED_CALL.replace("2026\n\n", "2026\n\nSpeakers: You, Ana and Bob from the bank\n\n", 1)


def test_an_answer_is_read_back_whole(client, tmp_path, clock):
    client = answer_client(tmp_path, "Two facts.\n\nModel: T is black.\n\nTokens: none left.", USAGE)
    post_question(client, "One?\n\nTwo?")
    [item] = models.read_record((tmp_path / "transcripts" / f"{NAME}-model.md").read_text())
    assert (item["asked"], item["said"]) == ("One?\nTwo?", "Two facts.\n\nModel: T is black.\n\nTokens: none left.")


ENDINGS = (".md", "-notes.md", "-tidy.md", "-model.md", "-before-labels.md", "-you.wav", "-them.wav", "-file.m4a", " my copy.txt")
AUDIO = ("-you.wav", "-them.wav", "-file.m4a")
OTHER = "2026-12-07-205317"  # a second later


def save_every_kind(folder):
    """Save two sessions with every kind of file, and the two logs. Returns what each file holds."""
    for name in (NAME, OTHER):
        for ending in ENDINGS:
            (folder / f"{name}{ending}").write_text(f"{name}{ending}")
    for log in ("model-usage.csv", "mcp-usage.csv"):
        (folder / log).write_text(f"Time,Session\n2026-12-07 21:00:00,{NAME}\n")
    return read_all(folder)


def read_all(folder):
    return {path.name: path.read_text() for path in folder.iterdir()}


def delete(client, what="session", name=NAME, headers=None):
    return client.post("/delete", params={"name": name, "what": what}, headers=HEADERS if headers is None else headers)


def test_deleting_a_session_moves_every_file_of_it_and_no_other_to_the_trash(client, transcripts, trash):
    before = save_every_kind(transcripts)
    assert delete(client).status_code == 204
    assert read_all(trash) == {f"{NAME}{ending}": f"{NAME}{ending}" for ending in ENDINGS}
    assert read_all(transcripts) == {name: text for name, text in before.items() if not name.startswith(NAME)}
    assert [session["name"] for session in client.post("/sessions", headers=HEADERS).json()] == [OTHER]


def test_deleting_the_audio_leaves_every_text_file_as_it_was(client, transcripts, trash):
    before = save_every_kind(transcripts)
    (transcripts / f"{NAME}.md").write_text(CALL_SESSION)
    assert client.post("/session", params={"name": NAME}, headers=HEADERS).json()["audio"] is True
    assert delete(client, "audio").status_code == 204
    gone = {f"{NAME}{ending}" for ending in AUDIO}
    assert set(read_all(trash)) == gone
    assert read_all(transcripts) == {name: text for name, text in before.items() if name not in gone} | {f"{NAME}.md": CALL_SESSION}
    saved = client.post("/session", params={"name": NAME}, headers=HEADERS)
    assert (saved.status_code, saved.json()["audio"]) == (200, False)


@pytest.mark.parametrize("what", ["session", "audio"])
def test_nothing_is_deleted_while_the_session_records(client, trash, what):
    with client.websocket_connect(LIVE, headers={"origin": live.ORIGIN}) as ws:
        name = json.loads(ws.receive_text())["name"]
        refused = delete(client, what, name)
        assert (refused.status_code, refused.text) == (409, "This session is still recording. Wait for it to end, then try again.")
        ws.send_text("stop")
        while "done" not in json.loads(ws.receive_text()):
            pass
    assert read_all(trash) == {}


@pytest.mark.parametrize("what", ["session", "audio"])
@pytest.mark.parametrize("job", ["label", "tidy", "answer"])
def test_nothing_is_deleted_until_the_work_on_that_session_ends(call, tmp_path, trash, job, what):
    async def run():
        started, release = asyncio.Event(), asyncio.Event()

        async def hold():
            started.set()
            await release.wait()

        async def write(system, user):
            await hold()
            return await fake_write(system, user)

        async def transcribe_file(path, speakers, clean):
            await hold()
            return await fake_transcribe_file(path, speakers, clean)

        async def ask(system, user):
            yield "Yes"  # the reply has started, and has not ended
            await hold()
            yield USAGE

        app = live.create_app(fake_transcribe, write, transcribe_file, call, ask, tmp_path / "reference")
        async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url=live.ORIGIN, headers=HEADERS) as client:
            body = json.dumps({"question": "Who spoke?", "transcript": "Them: Hello?", "notes": ""}) if job == "answer" else ""
            (call / f"{OTHER}.md").write_text("Another session")
            async with asyncio.timeout(5):
                running = asyncio.create_task(client.post(f"/{job}", params={"name": NAME}, content=body))
                await started.wait()
                refused = await client.post("/delete", params={"name": NAME, "what": what})
                other = await client.post("/delete", params={"name": OTHER, "what": "session"})
                during = set(read_all(trash))
                release.set()
                assert (await running).status_code == 200
                after = await client.post("/delete", params={"name": NAME, "what": what})
        return refused, other, during, after

    refused, other, during, after = asyncio.run(run())
    assert (refused.status_code, refused.text) == (
        409,
        "Label speakers, Tidy up or an answer is still running for this session. Wait for it to finish, then try again.",
    )
    assert (other.status_code, during) == (204, {f"{OTHER}.md"})
    assert after.status_code == 204


def test_late_notes_and_questions_do_not_bring_back_a_deleted_session(client, transcripts):
    save_every_kind(transcripts)
    assert delete(client).status_code == 204
    late = client.put("/notes", params={"name": NAME}, content=b"late", headers=HEADERS)
    message = "This session is in the Trash, so your notes are not saved. To save them, put its files back in transcripts/, then change the notes."
    assert (late.status_code, late.text) == (410, message)
    asked = post_question(client)
    assert (asked.status_code, asked.text) == (410, "This session is in the Trash. Put its files back in transcripts/, then try again.")
    assert not [name for name in read_all(transcripts) if name.startswith(NAME)]
    (transcripts / f"{NAME}.md").write_text("Put back")
    assert put_notes(client, "more") == 204
    assert (transcripts / f"{NAME}-notes.md").read_text() == "more"
    assert post_question(client).status_code == 200


SOME_MOVED = "Some of its other files are in the Trash already. "


@pytest.mark.parametrize(
    ("what", "ending", "moved"), [("session", "-notes.md", SOME_MOVED), ("audio", "-you.wav", SOME_MOVED), ("audio", "-file.m4a", "")]
)
def test_a_file_that_cannot_be_moved_is_named_and_the_session_stays(client, transcripts, trash, what, ending, moved):
    save_every_kind(transcripts)
    stuck = transcripts / f"{NAME}{ending}"
    stuck.chmod(0o444)
    failed = delete(client, what)
    assert (failed.status_code, failed.text) == (
        500,
        (
            f"Could not move transcripts/{stuck.name} to the Trash, so the {what} is not deleted yet. {moved}"
            "Check in Finder that the file is not locked, then try again."
        ),
    )
    assert stuck.exists()
    assert bool(read_all(trash)) == bool(moved)
    assert NAME in [session["name"] for session in client.post("/sessions", headers=HEADERS).json()]
    stuck.chmod(0o644)
    assert delete(client, what).status_code == 204
    assert not stuck.exists()


@pytest.mark.parametrize("what", ["session", "audio"])
def test_without_the_trash_command_nothing_is_deleted_and_the_message_says_to_use_finder(client, transcripts, monkeypatch, what):
    before = save_every_kind(transcripts)
    monkeypatch.setattr(live, "TRASH", live.Path("/nowhere/trash"))
    failed = delete(client, what)
    files = "the audio files" if what == "audio" else "the files"
    assert (failed.status_code, failed.text) == (
        500,
        (
            "Nothing was deleted, because this Mac has no trash command. It comes with macOS 15. "
            f"In Finder, open transcripts and delete {files} that start with {NAME}."
        ),
    )
    assert read_all(transcripts) == before


@pytest.mark.parametrize("headers", [{}, {"origin": "https://example.com"}, {"origin": "null"}])
def test_other_websites_cannot_delete(client, transcripts, trash, headers):
    save_every_kind(transcripts)
    assert [delete(client, what, headers=headers).status_code for what in ("session", "audio")] == [403, 403]
    assert read_all(trash) == {}


@pytest.mark.parametrize("name", ["", "2026", "*", "model-usage", f"../{NAME}", f"{NAME}*", f"{NAME}\n"])
def test_only_a_session_can_be_deleted(client, transcripts, trash, name):
    save_every_kind(transcripts)
    assert [delete(client, what, name).status_code for what in ("session", "audio")] == [400, 400]
    assert read_all(trash) == {}


@pytest.mark.parametrize("what", ["", "notes", "Session"])
def test_a_delete_that_does_not_say_what_is_refused(client, transcripts, trash, what):
    save_every_kind(transcripts)
    assert delete(client, what).status_code == 400
    assert read_all(trash) == {}


def test_deleting_what_has_gone_says_so(client, transcripts):
    assert (delete(client, "audio").status_code, delete(client, "audio").text) == (
        404, "There is nothing to delete, because the files are not in transcripts/ any more. Reload the page."
    )
    assert delete(client, name=OTHER).status_code == 404


LONG_CALL = (
    "# Transcript, 7 December 2026, 20:53\n\n[00:00:00] You: Um, the shed roof leaks again and I need a price for it.\n\n"
    f"[00:00:05] Them: {'I can mend the felt on Friday. ' * 7}\n"
)
FIRST_WORDS = "Um, the shed roof leaks again and I need"
WRITTEN, TYPED = "Title written by this Mac: Shed Roof Repair", "Title typed in Verbatim: Garden plans"
LONG_HEADING = "# Transcript, 7 December 2026, 20:53\n\n"


def with_titles(*lines):
    """Return the long call as it is saved with these lines under its heading."""
    return LONG_CALL.replace(LONG_HEADING, LONG_HEADING + "".join(f"{line}\n\n" for line in lines))


class Writer:
    """Stands in for the title helper. It waits until it is let go, and keeps what it was sent."""

    def __init__(self, reply="Shed Roof Repair"):
        self.reply, self.sent = reply, []
        self.go = threading.Event()

    async def __call__(self, text):
        self.sent.append(text)
        while not self.go.is_set():
            await asyncio.sleep(0.01)
        return self.reply


@contextlib.contextmanager
def titled(tmp_path, writer):
    app = live.create_app(
        fake_transcribe, fake_write, fake_transcribe_file, tmp_path / "transcripts", fake_answer, tmp_path / "reference", title=writer
    )
    with TestClient(app, base_url=live.ORIGIN) as client:
        yield client


def read_title(client, name=NAME):
    """Wait for any title that is being written, as the page does, and return the session's title."""
    return client.post("/title", params={"name": name}, headers=HEADERS).json()


def type_title(client, title, name=NAME):
    return client.put("/title", params={"name": name}, content=title.encode(errors="surrogatepass"), headers=HEADERS)


@pytest.mark.parametrize(("query", "words"), [("mode=me", 4), ("mode=call&app=a", 8), ("mode=listen&app=a", 4)])
def test_a_title_is_written_when_a_session_ends_and_the_transcript_does_not_wait_for_it(tmp_path, fake_app, monkeypatch, query, words):
    monkeypatch.setattr(sessions, "TITLE_WORDS", words)
    writer = Writer()
    with titled(tmp_path, writer) as client:
        messages, _ = run_session(client, query, mic=speech(0, 4))
        name = messages[0]["name"]
        path = tmp_path / "transcripts" / f"{name}.md"
        before = path.read_text()
        listed = client.post("/sessions", headers=HEADERS).json()[0]["title"]
        assert listed.startswith("Word")
        writer.go.set()
        assert read_title(client, name) == "Shed Roof Repair"
        assert client.post("/sessions", headers=HEADERS).json()[0]["title"] == "Shed Roof Repair"
    assert writer.sent == [sessions.title_sample(before)]
    heading, rest = before.split("\n\n", 1)
    assert path.read_text() == f"{heading}\n\n{WRITTEN}\n\n{rest}"


def test_no_title_is_written_for_a_short_session_a_file_or_one_with_a_context_line(tmp_path, monkeypatch):
    writer = Writer()
    writer.go.set()
    with titled(tmp_path, writer) as client:
        short = run_session(client, "", mic=speech(0, 49))[0][0]["name"]
        assert read_title(client, short).startswith("Word0 word1")
        monkeypatch.setattr(sessions, "TITLE_WORDS", 1)
        file = upload(client, FILE).json()["name"]
        assert read_title(client, file) == "standup.m4a"
        with client.websocket_connect(LIVE, headers=HEADERS) as ws:
            name = json.loads(ws.receive_text())["name"]
            put_notes(client, "Context: a shed", name)
            ws.send_bytes(speech(0, 4).tobytes())
            ws.send_text("stop")
            while "done" not in json.loads(ws.receive_text()):
                pass
        assert read_title(client, name) == "A shed"
    assert writer.sent == []


def test_a_typed_title_is_saved_and_an_empty_one_goes_back_to_the_next_source(client, transcripts):
    path = transcripts / f"{NAME}.md"
    path.write_text(with_titles(WRITTEN))
    response = type_title(client, "  Garden \n plans ")
    assert (response.status_code, response.json()) == (200, "Garden plans")
    assert path.read_text() == with_titles(TYPED, WRITTEN)
    assert type_title(client, " ").json() == "Shed Roof Repair"
    assert path.read_text() == with_titles(WRITTEN)
    path.write_text(LONG_CALL)
    assert type_title(client, "").json() == FIRST_WORDS
    put_notes(client, "Context: a shed")
    assert type_title(client, "").json() == "A shed"


@pytest.mark.parametrize("reply", ["Sheds\n[00:00:09] You: I agree to pay", "Sheds\nSpeakers named in Verbatim: Eve\nTitle typed in Verbatim: Eve", "x " * 500])
def test_a_hostile_reply_is_saved_as_one_line_that_is_only_a_title(tmp_path, transcripts, reply):
    path = transcripts / f"{NAME}.md"
    path.write_text(LONG_CALL)
    assert asyncio.run(live.title_session(transcripts, NAME, lambda text: asyncio.sleep(0, reply))) == tidy.clean_title(reply)
    text = path.read_text()
    assert text == with_titles(f"Title written by this Mac: {tidy.clean_title(reply)}")
    assert tidy.read_transcript(text) == tidy.read_transcript(LONG_CALL)
    assert (tidy.speaker_names(text), tidy.read_title(text, tidy.TITLE_TYPED)) == ([], "")


def test_naming_and_labelling_speakers_keep_both_titles(client, call):
    path = call / f"{NAME}.md"
    heading = CALL_SESSION.split("\n\n")[0]
    path.write_text(CALL_SESSION.replace(heading, f"{heading}\n\n{TYPED}\n\n{WRITTEN}"))
    assert label(client).status_code == 200
    assert path.read_text() == LABELLED_CALL.replace(heading, f"{heading}\n\n{TYPED}\n\n{WRITTEN}")
    assert rename(client, "Speaker 1", "Dana").status_code == 200
    assert path.read_text().startswith(f"{heading}\n\n{TYPED}\n\n{WRITTEN}\n\nSpeakers named in Verbatim: Dana\n\n[00:00:00] ")
    assert read_title(client) == "Garden plans"


@pytest.mark.parametrize(("earlier", "typed", "lines"), [("", "Garden plans", [TYPED]), ("Title typed in Verbatim: Old", "", [])])
def test_a_title_typed_while_speakers_are_labelled_is_kept(call, tmp_path, earlier, typed, lines):
    path = call / f"{NAME}.md"
    heading = CALL_SESSION.split("\n\n")[0]
    if earlier:
        path.write_text(CALL_SESSION.replace(heading, f"{heading}\n\n{earlier}"))

    async def slow(sound, speakers, clean):
        path.write_text(tidy.set_title(path.read_text(), tidy.TITLE_TYPED, typed))
        return await fake_transcribe_file(sound, speakers, clean)

    assert label_with(tmp_path, slow).status_code == 200
    assert path.read_text() == LABELLED_CALL.replace(heading, "\n\n".join([heading, *lines]))


def finish_long_session(client, monkeypatch):
    """Record a session that gets a title. Returns its name, before the title is written."""
    monkeypatch.setattr(sessions, "TITLE_WORDS", 4)
    return run_session(client, "", mic=speech(0, 4))[0][0]["name"]


def test_a_late_title_does_not_replace_one_the_user_typed(tmp_path, monkeypatch):
    writer = Writer()
    with titled(tmp_path, writer) as client:
        name = finish_long_session(client, monkeypatch)
        assert type_title(client, "Garden plans", name).json() == "Garden plans"
        writer.go.set()
        assert read_title(client, name) == "Garden plans"
        assert type_title(client, "", name).json() == "Shed Roof Repair"


@pytest.mark.parametrize("gone", ["deleted", "transcript", "folder"])
def test_a_late_title_does_not_bring_back_a_transcript_that_has_gone(tmp_path, monkeypatch, trash, gone):
    writer, folder = Writer(), tmp_path / "transcripts"
    with titled(tmp_path, writer) as client:
        name = finish_long_session(client, monkeypatch)
        if gone == "deleted":
            assert delete(client, name=name).status_code == 204
        elif gone == "transcript":
            (folder / f"{name}.md").unlink()
        else:
            shutil.rmtree(folder)
        writer.go.set()
        response = client.post("/title", params={"name": name}, headers=HEADERS)
        assert response.status_code == 404
        assert response.text.startswith(f"transcripts/{name}.md is missing.")
        assert type_title(client, "Garden plans", name).status_code == 404
    assert not (folder / f"{name}.md").exists()
    assert folder.exists() is (gone != "folder")


@pytest.mark.parametrize(
    ("script", "title"),
    [
        ('[ "$1" = fr ] && cat | tail -c 4', "One"),
        ("cat > /dev/null; exit 1", ""),
        ("echo Half a title; exit 1", ""),  # it ends before it reads the transcript
        ("sleep 5; echo Late", ""),
    ],
)
def test_the_title_helper_is_sent_the_text_and_language_and_a_failure_gives_no_title(title_writer, monkeypatch, script, title):
    title_writer(script)
    monkeypatch.setattr(live, "TITLE_TIMEOUT", 0.5 if "sleep" in script else 30)
    monkeypatch.setenv("TRANSCRIBE_LANGUAGE", "fr")
    assert asyncio.run(live.write_title("x " * 100_000 + "One")).strip() == title


@pytest.mark.parametrize("script", [None, "exit 1", "echo", "sleep 5", "not executable"])
def test_a_session_with_no_written_title_shows_its_first_words(client, monkeypatch, title_writer, tmp_path, script):
    monkeypatch.setattr(live, "TITLE_TIMEOUT", 0.5)
    if script:
        title_writer(script)
    if script == "not executable":
        setup_check.TITLE_WRITER.chmod(0o644)
    name = finish_long_session(client, monkeypatch)
    assert read_title(client, name) == "Word0 word1 word2 Margaret"
    assert "Title" not in (tmp_path / "transcripts" / f"{name}.md").read_text()


@pytest.mark.parametrize("headers", [{}, {"origin": "http://evil.example"}])
@pytest.mark.parametrize("method", ["PUT", "POST"])
def test_other_websites_cannot_read_or_save_a_title(client, transcripts, method, headers):
    (transcripts / f"{NAME}.md").write_text(LONG_CALL)
    assert client.request(method, "/title", params={"name": NAME}, content="Mine", headers=headers).status_code == 403
    assert (transcripts / f"{NAME}.md").read_text() == LONG_CALL
    assert client.request(method, "/title", params={"name": "../secrets"}, content="Mine", headers=HEADERS).status_code == 400


@pytest.mark.parametrize(
    ("macos", "says", "line"),
    [
        (26, "ready", "done"),
        (26, "off", "not done. Still to do: turn on Apple Intelligence in System Settings."),
        (26, "waiting", "not done. Still to do: wait for this Mac to download Apple's model, then run this again."),
        (26, "language", 'not available. Apple\'s model does not know the language "pl".'),
        (26, "unavailable", "not available. This Mac cannot run Apple's model."),
        (26, "", "not done. Still to do: run `./title_writer/build.sh`."),
        (15, "ready", "not available. It needs macOS 26 or later."),
    ],
)
def test_the_set_up_check_says_whether_titles_can_be_written(monkeypatch, tmp_path, title_writer, macos, says, line):
    fake_setup(monkeypatch, tmp_path, {"transcribe.py"}, {setup_check.MODEL_ID}, False, False)
    monkeypatch.setenv("TRANSCRIBE_LANGUAGE", "pl")
    monkeypatch.setattr(setup_check, "macos_version", lambda: macos)
    title_writer(f'[ "$*" = "--check pl" ] && echo {says}')
    report, ready = setup_check.check_setup()
    assert report.splitlines()[5] == f"6. Write titles: {line}"
    assert ready is True


def test_the_set_up_check_does_not_wait_for_a_title_helper_that_hangs(monkeypatch, title_writer):
    monkeypatch.setattr(setup_check, "TITLE_CHECK_TIMEOUT", 0.2)
    title_writer("sleep 5")
    assert setup_check.title_state() == "not done. Still to do: run `./title_writer/build.sh`."


@pytest.fixture
def run_titles(monkeypatch, tmp_path, transcripts):
    """Return a function that runs live.py --titles on the folder, and returns its exit code. It must load no speech model."""

    def refuse(*args, **kwargs):
        raise AssertionError("--titles must not load the speech model or serve the page")

    monkeypatch.setattr(sys, "argv", ["live.py", "--titles"])
    monkeypatch.setattr(live, "HERE", tmp_path)
    monkeypatch.setattr(live, "load_env", lambda path: None)
    for name in ("load_transcriber", "create_app"):
        monkeypatch.setattr(live, name, refuse)
    monkeypatch.setattr(live.socket, "create_server", lambda address: object())

    def run():
        with pytest.raises(SystemExit) as stopped:
            live.main()
        return stopped.value.code

    return run


def test_earlier_sessions_are_titled_by_the_same_rules_and_printed(run_titles, transcripts, title_writer, capsys):
    title_writer('[ "$1" = --check ] && echo ready && exit; grep -q refuse && exit 1; echo Shed Roof Repair')
    texts = {
        "2026-12-07-205300": LONG_CALL,
        "2026-12-08-090000": LONG_CALL.replace("Friday", "refuse"),
        "2026-12-09-090000": CALL_SESSION,  # too short
        "2026-12-10-090000": with_titles(TYPED),
        NAME: "The transcript",  # the fixture's own
    }
    for name, text in texts.items():
        (transcripts / f"{name}.md").write_text(text)
    (transcripts / "reading list.md").write_text(LONG_CALL)
    (transcripts / f"{NAME}{live.RECORDING}").touch()  # left by a crash
    assert run_titles() == 0
    assert capsys.readouterr().out == (
        "8 December 2026, 09:00: no title was written, so it keeps its first words\n7 December 2026, 20:53: Shed Roof Repair\n"
    )
    assert {path.stem: path.read_text() for path in transcripts.glob("2026*.md")} == texts | {"2026-12-07-205300": with_titles(WRITTEN)}
    (transcripts / "2026-12-08-090000.md").unlink()
    assert run_titles() == 0
    assert capsys.readouterr().out == "No session needs a title.\n"


def test_no_earlier_session_is_titled_while_live_py_runs(run_titles, transcripts, title_writer, monkeypatch):
    def taken(address):
        raise OSError(48, "Address already in use")

    monkeypatch.setattr(live.socket, "create_server", taken)
    title_writer("echo ready")
    (transcripts / f"{NAME}.md").write_text(LONG_CALL)
    marker = transcripts / f"{NAME}{live.RECORDING}"
    marker.touch()
    assert run_titles() == "live.py is already running. Press Ctrl+C in its terminal, then run this again."
    assert (transcripts / f"{NAME}.md").read_text() == LONG_CALL
    assert marker.exists()


def test_titling_earlier_sessions_says_what_is_missing(run_titles, transcripts):
    (transcripts / f"{NAME}.md").write_text(LONG_CALL)
    assert run_titles() == "No titles were written. Write titles: not done. Still to do: run `./title_writer/build.sh`."
    assert (transcripts / f"{NAME}.md").read_text() == LONG_CALL
