"""Browser tests of live.html, against the real live.py app with the fake models from test_live.py.

Run them with ./check-page.sh. They need Playwright's browser, so ./check.sh leaves them out.
"""

import contextlib
import json
import re
import socket
import threading
import wave

import pytest
import test_live
import uvicorn
from playwright.sync_api import expect, sync_playwright

import live
import models
import sessions
import setup_check
import tidy
from live_session import Segment

MAC = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
WEBKIT = MAC + "AppleWebKit/605.1.15 (KHTML, like Gecko)"
SAFARI = WEBKIT + " Version/26.0 Safari/605.1.15"
CHROME = MAC + "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0.0.0 Safari/537.36"
SAFARI_MUTED = (
    "Safari muted the microphone, so Verbatim can't hear you. Another page may be using it. "
    "For a call in Safari, use Verbatim from the Dock, as step 3 in SETUP.md says."
)
MUTED = "The microphone is muted, so Verbatim can't hear you. Check your Mac's sound settings and your headset."
SPOKEN = "Word0 word1 word2 Margaret"  # what fake_transcribe reads from the fake microphone
# What transcribe.py is taken to find in the app's sound of a session, when its speakers are labelled
LABELLED = [Segment("Speaker 1", 0.0, 1.0, "Hello there.", True), Segment("Speaker 2", 2.0, 3.0, "We should start.", True)]

# The page's own microphone path, fed with test_live.speech(0, 4). The audio context runs at the model's rate, so the
# page passes each sample on unchanged and fake_transcribe can read the word numbers back from the loudness.
FAKE_MICROPHONE = """
navigator.mediaDevices.getUserMedia = async () => {
  const {stream} = new MediaStreamAudioDestinationNode(new AudioContext());
  window.microphone = stream.getAudioTracks()[0];  // so a test can mute it
  return stream;
};
window.AudioContext = class extends AudioContext {
  constructor() { super({sampleRate: 16000}); }
  createMediaStreamSource() {
    const source = new ConstantSourceNode(this, {offset: 0}), start = this.currentTime + 0.3;
    for (let word = 0; word < 4; word++) {
      source.offset.setValueAtTime(0.1 + word / 1000, start + word * 0.5);
      source.offset.setValueAtTime(0, start + word * 0.5 + 0.4);
    }
    source.start();
    return source;
  }
};
"""


class Server:
    """The live.py app on a free port, with fake models. The tests change what it reports, and can stop it."""

    def __init__(self, tmp_path, monkeypatch):
        self.folder = tmp_path / "transcripts"
        self.speakers_ready = True
        self.jobs_run = threading.Event()  # a file is transcribed, or a draft written, only while this is set
        self.jobs_run.set()
        self.answers_run = threading.Event()  # the model answers only while this is set
        self.answers_run.set()
        self.titles_run = threading.Event()  # a title is written only while this is set
        self.titles_run.set()
        listener = socket.create_server(("127.0.0.1", 0))
        self.url = f"http://localhost:{listener.getsockname()[1]}"
        monkeypatch.setattr(live, "ORIGIN", self.url)
        monkeypatch.setattr(setup_check, "CALL_AUDIO_APP", tmp_path / "CallAudio.app")  # not built
        self.trash = test_live.install_fake_trash(tmp_path, monkeypatch)
        monkeypatch.setattr(setup_check, "speaker_model_ready", lambda: self.speakers_ready)
        for name in ("TRANSCRIBE_MODEL_URL", "TRANSCRIBE_MODEL", "TRANSCRIBE_CLAUDE_MODEL"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setattr(tidy, "has_credentials", lambda: True)

        @contextlib.asynccontextmanager
        async def capture_call(bundle_id, stream):
            stream.feed(test_live.speech(100, 4))
            yield

        monkeypatch.setattr(live, "capture_call", capture_call)

        async def transcribe_file(path, speakers, clean=False):
            await live.asyncio.to_thread(self.jobs_run.wait)
            if path.name.endswith("-them.wav"):
                return list(LABELLED)
            return await test_live.fake_transcribe_file(path, speakers, clean)

        async def write(system, user):
            await live.asyncio.to_thread(self.jobs_run.wait)
            return await test_live.fake_write(system, user)

        async def answer(system, user):
            await live.asyncio.to_thread(self.answers_run.wait)
            async for part in test_live.fake_answer(system, user):
                yield part

        async def title(text):
            await live.asyncio.to_thread(self.titles_run.wait)
            return "Shed Roof Repair"

        app = live.create_app(
            test_live.fake_transcribe,
            write,
            transcribe_file,
            self.folder,
            answer,
            tmp_path / "reference",
            lambda path: None,
            title=title,
        )
        self.uvicorn = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        self.thread = threading.Thread(target=self.uvicorn.run, kwargs={"sockets": [listener]})
        self.thread.start()

    def build_helper(self, apps):
        """Stand in for the CallAudio helper, with these apps running."""
        helper = setup_check.CALL_AUDIO_APP / "Contents" / "MacOS" / "CallAudio"
        helper.parent.mkdir(parents=True)
        helper.write_text(f"#!/bin/sh\necho '{json.dumps(apps)}'\n")
        helper.chmod(0o755)

    def stop(self):
        self.jobs_run.set()
        self.answers_run.set()
        self.titles_run.set()
        self.uvicorn.should_exit = True
        self.thread.join()


@pytest.fixture
def server(tmp_path, monkeypatch):
    server = Server(tmp_path, monkeypatch)
    yield server
    server.stop()


@pytest.fixture(scope="session")
def browser():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(args=["--autoplay-policy=no-user-gesture-required"])
        yield browser
        browser.close()


@pytest.fixture
def page(browser):
    context = browser.new_context(viewport={"width": 1280, "height": 800})
    context.add_init_script(FAKE_MICROPHONE)
    page = context.new_page()
    page.set_default_timeout(10000)
    expect.set_options(timeout=10000)
    errors = []
    page.on("pageerror", errors.append)
    yield page
    context.close()
    assert errors == []


def open_page(page, server):
    """Load the page and wait until live.py has said what is set up."""
    with page.expect_response("**/model"), page.expect_response("**/speakers"), page.expect_response("**/apps"):
        page.goto(server.url)


def regain_focus(page):
    """Fire the event the page gets when its tab or window is chosen again, and wait for what it asks live.py."""
    with page.expect_response("**/model"), page.expect_response("**/speakers"):
        page.evaluate("window.dispatchEvent(new Event('focus'))")


def leave_session(page):
    """Go back to the start page, if a session is on the page."""
    if page.locator("#to-sessions").is_visible():
        page.click("#to-sessions")
        expect(page.locator("#start")).to_be_visible()


def pick_mode(page, mode):
    """Pick Me, Call, Listen or File on the start page."""
    leave_session(page)
    page.click(f"#mode-choice label:has(input[value={mode}])")


def strip_colours(page, canvas="#track canvas"):
    """Return the voices drawn on a strip, by their colour numbers, with 1 for You."""
    return page.locator(canvas).evaluate("""canvas => {
      const styles = getComputedStyle(canvas), {data} = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height);
      const seen = new Set();
      for (let i = 0; i < data.length; i += 4) if (data[i + 3] === 255) seen.add((data[i] << 16 | data[i + 1] << 8 | data[i + 2]).toString(16).padStart(6, "0"));
      return [1, 2, 3, 4, 5].filter(n => seen.has(styles.getPropertyValue(`--pixel-${n}`).trim().slice(1)));
    }""")


def start_session(page):
    """Press Start, and wait until the session is recording."""
    leave_session(page)
    page.click("#toggle")
    expect(page.locator("#toggle")).to_have_text("Stop")
    expect(page.locator("#notes")).to_be_focused()


def set_muted(page, muted):
    """Mute or unmute the fake microphone, as the browser does when another page takes it or gives it back."""
    change = """muted => {
      Object.defineProperty(microphone, "muted", {value: muted, configurable: true});
      microphone.dispatchEvent(new Event(muted ? "mute" : "unmute"));
    }"""
    page.evaluate(change, muted)


def pretend_to_be(page, user_agent, standalone=False):
    """Make the page see this browser, in a window of its own if standalone. Call it before open_page."""
    page.add_init_script(f"""
      Object.defineProperty(navigator, "userAgent", {{value: {json.dumps(user_agent)}}});
      const realMatchMedia = window.matchMedia.bind(window);
      window.matchMedia = query =>
        query === "(display-mode: standalone)" ? {{matches: {json.dumps(standalone)}}} : realMatchMedia(query);
    """)


def choose_file(page):
    """Pick File, and choose a recording that fake_transcribe_file can read."""
    pick_mode(page, "file")
    recording = {"name": "standup.m4a", "mimeType": "audio/mp4", "buffer": b"0 1 Hello there.\n1 2 We should start."}
    page.set_input_files("#file", recording)


def test_a_file_offers_speaker_labels_only_when_the_model_is_there(page, server):
    server.speakers_ready = False
    open_page(page, server)
    pick_mode(page, "file")
    expect(page.locator("label:has(#speakers)")).to_be_hidden()
    expect(page.locator("#mode-hint")).to_have_text(re.compile("Times are always added\\.$"))
    server.speakers_ready = True
    regain_focus(page)
    expect(page.locator("label:has(#speakers)")).to_be_visible()
    expect(page.locator("#speakers")).to_be_enabled()
    expect(page.locator("#mode-hint")).to_have_text(re.compile("takes about twice as long\\.$"))


def test_a_page_with_nothing_set_up_shows_only_what_works(page, server, monkeypatch):
    server.speakers_ready = False
    monkeypatch.setattr(tidy, "has_credentials", lambda: False)
    open_page(page, server)
    expect(page.locator("#mode-choice label:visible")).to_have_text([re.compile("^Me"), re.compile("^File")])
    assert "SETUP.md" not in page.locator("body").inner_text()
    finish_session(page)
    for control in ("#tidy", "#questions-pane", "#label", "#dock-hint"):
        expect(page.locator(control)).to_be_hidden()
    expect(page.locator("#copy-transcript")).to_be_visible()
    shown = page.locator("body").inner_text()
    assert [word for word in ("SETUP.md", "connect", "build.sh") if word in shown] == []
    server.build_helper(CALLS)
    regain_focus(page)
    leave_session(page)
    expect(page.locator("#mode-choice label:visible")).to_have_text([re.compile(f"^{mode}") for mode in ("Me", "Call", "Listen", "File")])


def test_a_failed_apps_request_leaves_the_choices_as_they_are(page, server):
    server.build_helper([{"id": "com.example.calls", "name": "Calls"}, {"id": "com.example.radio", "name": "Radio"}])
    open_page(page, server)
    pick_mode(page, "call")
    page.select_option("#call-app", "com.example.radio")
    page.route("**/apps", lambda route: route.abort())
    with page.expect_event("requestfailed", lambda request: request.url.endswith("/apps")):
        regain_focus(page)
    expect(page.locator("input[name=mode][value=call]")).to_be_checked()
    expect(page.locator("input[name=mode][value=listen]")).to_be_enabled()
    expect(page.locator("#call-app")).to_have_value("com.example.radio")
    expect(page.locator("#toggle")).to_have_text("Start")
    expect(page.locator("#toggle")).to_be_enabled()


def test_a_focus_event_leaves_a_file_that_is_transcribing_alone(page, server):
    server.jobs_run.clear()
    open_page(page, server)
    choose_file(page)
    page.click("#toggle")
    expect(page.locator("#toggle")).to_have_text("Transcribing")
    regain_focus(page)
    expect(page.locator("#toggle")).to_have_text("Transcribing")
    expect(page.locator("#toggle")).to_be_disabled()
    expect(page.locator("#timer")).to_be_visible()
    server.jobs_run.set()
    expect(page.locator("#toggle")).to_have_text("Transcribe")
    expect(page.locator("#toggle")).to_be_enabled()
    expect(page.locator("#transcript .paragraph > p:not(.gap)")).to_have_text(["Hello there. We should start."])


def test_start_says_what_to_do_when_live_py_has_stopped(page, server):
    open_page(page, server)
    server.stop()
    page.click("#toggle")
    expect(page.locator("#status")).to_have_text(
        "Could not reach live.py. Check it is running in the terminal, then press Start again."
    )
    expect(page.locator("#toggle")).to_have_text("Start")
    expect(page.locator("#toggle")).to_be_enabled()
    expect(page.locator("#start")).to_be_visible()


def test_leaving_the_page_during_a_session_asks_first(page, server):
    open_page(page, server)
    start_session(page)
    with page.expect_event("dialog") as asked:
        page.close(run_before_unload=True)
    assert asked.value.type == "beforeunload"
    asked.value.dismiss()
    expect(page.locator("#toggle")).to_have_text("Stop")


def test_leaving_an_empty_page_asks_nothing(page, server):
    open_page(page, server)
    asked = []
    page.on("dialog", asked.append)
    with page.expect_event("close"):
        page.close(run_before_unload=True)
    assert asked == []


def test_a_me_session_runs_from_start_to_stop(page, server):
    open_page(page, server)
    start_session(page)
    expect(page.locator("#start")).to_be_hidden()
    expect(page.locator("#band #toggle")).to_be_visible()
    expect(page.locator("#activity-text")).to_have_text("Your microphone")
    page.keyboard.type("Ask about the ladder")
    expect(page.locator("#transcript .word:not(.live)")).to_have_text(SPOKEN.split())
    page.click("#toggle")
    expect(page.locator("#status")).to_have_text(re.compile(r"^Saved to transcripts/[0-9-]+\.md$"))
    name = page.locator("#status").inner_text().removeprefix("Saved to transcripts/").removesuffix(".md")
    assert (server.folder / f"{name}.md").read_text().endswith(f"\n\n[00:00:00] {SPOKEN}\n")
    assert (server.folder / f"{name}-notes.md").read_text() == "Ask about the ladder"
    expect(page.locator("#reveal")).to_be_visible()
    expect(page.locator("#toggle")).to_have_text("Start")
    expect(page.locator("#toggle")).to_be_enabled()
    expect(page.locator("#start")).to_be_hidden()
    expect(page.locator("#session-title")).to_have_text(SPOKEN)
    expect(page.locator("#session-when")).to_have_text(re.compile("^Me, "))
    assert strip_colours(page) == [1]
    expect(page.locator("#tidy")).to_be_visible()
    expect(page.locator("#play")).to_be_visible()
    expect(page.locator("#notes")).to_have_value("Ask about the ladder")


def test_the_start_page_says_what_each_choice_records(page, server):
    open_page(page, server)
    expect(page.locator("h1").first).to_have_text("Verbatim")
    expect(page.locator("#mode-hint")).to_have_text("The text and audio are saved on this Mac, in the transcripts folder.")
    pick_mode(page, "file")
    expect(page.locator("#mode-hint")).to_have_text(re.compile("^M4A, MP3 and WAV files work"))
    expect(page.locator("#toggle")).to_have_text("Transcribe")
    expect(page.locator(".list-head")).to_be_hidden()  # there are no sessions yet
    pick_mode(page, "me")
    start_session(page)
    expect(page.locator("#start")).to_be_hidden()


def test_the_tab_title_counts_up_while_a_session_records(page, server):
    open_page(page, server)
    expect(page).to_have_title("Verbatim")
    start_session(page)
    expect(page).to_have_title(re.compile("^🔴 00:0[0-2] Verbatim$"))
    regain_focus(page)
    expect(page).to_have_title(re.compile("^🔴 00:0[4-9] Verbatim$"))
    page.click("#toggle")
    expect(page.locator("#toggle")).to_have_text("Start")
    expect(page).to_have_title("Verbatim")


@pytest.mark.parametrize("mode", ["me", "listen"])
def test_the_tab_title_counts_up_when_the_browser_slows_timers(page, server, mode):
    server.build_helper([{"id": "com.example.radio", "name": "Radio"}])
    open_page(page, server)
    pick_mode(page, mode)
    if mode == "listen":
        page.select_option("#call-app", "com.example.radio")
    start_session(page)
    page.evaluate("clearInterval(session.timer)")  # a background tab can hold a timer back for a minute
    expect(page).to_have_title(re.compile("^🔴 00:0[3-9] Verbatim$"))


def test_the_tab_title_says_when_a_file_transcribes(page, server):
    server.jobs_run.clear()
    open_page(page, server)
    choose_file(page)
    page.click("#toggle")
    expect(page).to_have_title("Transcribing a file - Verbatim")
    regain_focus(page)
    expect(page).to_have_title("Transcribing a file - Verbatim")
    server.jobs_run.set()
    expect(page.locator("#toggle")).to_have_text("Transcribe")
    expect(page).to_have_title("Verbatim")


def test_the_tab_title_says_when_a_tidy_runs(page, server):
    open_page(page, server)
    start_session(page)
    expect(page.locator("#transcript .word:not(.live)")).to_have_count(4)
    page.click("#toggle")
    expect(page.locator("#tidy")).to_be_visible()
    server.jobs_run.clear()
    page.click("#tidy")
    expect(page).to_have_title("Tidying - Verbatim")
    server.jobs_run.set()
    expect(page.locator("#draft-pane")).to_be_visible()
    expect(page).to_have_title("Verbatim")


def test_the_tab_has_an_icon_set_inside_the_page(page, server):
    open_page(page, server)
    href = page.locator("link[rel=icon]").get_attribute("href")
    assert href.startswith("data:image/svg+xml,")
    drawn = "async href => { const icon = new Image(); icon.src = href; await icon.decode(); return icon.naturalWidth; }"
    assert page.evaluate(drawn, href) > 0


def test_the_shortcuts_work_while_typing_in_the_notes(page, server):
    open_page(page, server)
    start_session(page)
    expect(page.locator("#transcript .word:not(.live)")).to_have_count(4)
    page.keyboard.type("Sales and As")
    page.keyboard.press("Control+KeyS")
    page.keyboard.press("Shift+KeyG")
    sent = count_answers(page)
    page.keyboard.press("Control+Shift+KeyG")  # not a shortcut
    expect(page.locator("#toggle")).to_have_text("Stop")
    page.keyboard.press("Control+Shift+KeyS")
    expect(page.locator("#status")).to_have_text(re.compile("^Saved to "))
    expect(page.locator("#toggle")).to_have_text("Start")
    expect(page.locator("#notes")).to_have_value("Sales and AsG")
    expect(page.locator("#items > article")).to_have_count(0)
    assert sent == []


def test_the_start_shortcut_starts_a_session(page, server):
    open_page(page, server)
    page.keyboard.press("Control+Shift+KeyS")
    expect(page.locator("#toggle")).to_have_text("Stop")
    expect(page.locator("#notes")).to_be_focused()


def test_a_shortcut_follows_the_letter_a_key_types_not_where_the_key_sits(page, server):
    open_page(page, server)
    key = "new KeyboardEvent('keydown', {key: %r, code: %r, ctrlKey: true, shiftKey: true, bubbles: true, cancelable: true})"
    assert page.evaluate(f"document.body.dispatchEvent({key % ('G', 'KeyG')})") is True  # S is the only shortcut
    # On a Dvorak keyboard the key in the S position types O, and the key in the semicolon position types S
    assert page.evaluate(f"document.body.dispatchEvent({key % ('O', 'KeyS')})") is True
    expect(page.locator("#toggle")).to_have_text("Start")
    assert page.evaluate(f"document.body.dispatchEvent({key % ('S', 'Semicolon')})") is False
    expect(page.locator("#toggle")).to_have_text("Stop")
    expect(page.locator("#transcript .word:not(.live)")).to_have_count(4)
    # A Greek keyboard types no Latin letter, so the key in the S position is used
    assert page.evaluate(f"document.body.dispatchEvent({key % ('Σ', 'KeyS')})") is False
    expect(page.locator("#status")).to_have_text(re.compile("^Saved to "))
    expect(page.locator("#toggle")).to_have_text("Start")


def test_a_shortcut_does_nothing_when_its_button_is_off(page, server):
    server.jobs_run.clear()
    open_page(page, server)
    start_session(page)
    expect(page.locator("#transcript .word:not(.live)")).to_have_count(4)
    page.click("#toggle")
    expect(page.locator("#tidy")).to_be_visible()
    page.click("#tidy")
    expect(page.locator("#toggle")).to_be_disabled()
    page.keyboard.press("Control+Shift+KeyS")
    # A start would clear the status
    expect(page.locator("#status")).to_have_text("claude-opus-5-5 is reading the transcript. It and your notes are sent to Anthropic.")
    expect(page.locator("#toggle")).to_be_disabled()
    server.jobs_run.set()
    expect(page.locator("#draft-pane")).to_be_visible()
    expect(page.locator("#toggle")).to_have_text("Start")


def test_the_start_button_names_its_shortcut(page, server):
    open_page(page, server)
    expect(page.locator("#toggle")).to_have_attribute("title", "Shortcut: Ctrl+Shift+S")


def finish_session(page):
    """Run a Me session to its end, and return its name."""
    start_session(page)
    expect(page.locator("#transcript .word:not(.live)")).to_have_text(SPOKEN.split())
    page.click("#toggle")
    expect(page.locator("#status")).to_have_text(re.compile(r"^Saved to transcripts/[0-9-]+\.md$"))
    expect(page.locator("#toggle")).to_have_text("Start")
    return page.locator("#status").inner_text().removeprefix("Saved to transcripts/").removesuffix(".md")


def ask(page, question):
    """Type a question and press Enter."""
    page.fill("#question", question)
    page.press("#question", "Enter")


def newest(page, part):
    """Return part of the newest item in the panel, such as .said for the answer."""
    return page.locator(f"#items > article:first-child {part}")


def asked(question, transcript=SPOKEN, notes="None"):
    """Return the user message that live.py sends to Claude for a question."""
    return f"Transcript:\n{transcript}\n\nMy notes:\n{notes}\n\nMy question:\n{question}"


def count_answers(page):
    """Return a list that grows each time the page asks live.py for an answer."""
    sent = []
    page.on("request", lambda request: sent.append(request.url) if "/answer?" in request.url else None)
    return sent


def test_a_question_is_sent_with_enter_and_shift_enter_adds_a_line(page, server):
    open_page(page, server)
    finish_session(page)
    expect(page.locator("#questions-pane #question")).to_be_visible()
    expect(page.locator("#top #question")).to_have_count(0)  # the top bar is full
    sent = count_answers(page)
    page.click("#question")
    page.keyboard.press("Enter")
    page.keyboard.press("Shift+Enter")
    page.keyboard.press("Enter")
    expect(page.locator("#question")).to_have_value("\n")
    expect(page.locator("#items > article")).to_have_count(0)
    page.fill("#question", "")
    page.keyboard.type("What rate?")
    page.keyboard.press("Shift+Enter")
    page.keyboard.type("And when?")
    expect(page.locator("#question")).to_have_value("What rate?\nAnd when?")
    assert sent == []
    page.keyboard.press("Enter")
    expect(newest(page, ".said")).to_have_text(f"{models.QUESTION_PROMPT}|{asked('What rate? And when?')}")
    assert newest(page, ".asked").text_content() == "What rate?\nAnd when?"
    expect(page.locator("#question")).to_have_value("")
    page.fill("#question", "Who spoke?")
    page.click("#ask")
    expect(newest(page, ".said")).to_contain_text("My question: Who spoke?")
    assert len(sent) == 2


def test_enter_that_ends_a_japanese_word_or_adds_a_line_does_not_send_the_question(page, server):
    open_page(page, server)
    finish_session(page)
    sent = count_answers(page)
    page.fill("#question", "料金")
    enter = "new KeyboardEvent('keydown', {key: 'Enter', %s, bubbles: true, cancelable: true})"
    # Chrome and Safari say it in different ways. Option and Control with Return are left to the browser
    for held in ("isComposing: true", "keyCode: 229", "altKey: true", "ctrlKey: true"):
        assert page.evaluate(f"$('question').dispatchEvent({enter % held})") is True
    expect(page.locator("#items > article")).to_have_count(0)
    assert sent == []


def test_a_question_sends_the_transcript_grey_text_too_the_notes_and_the_files(page, server, tmp_path):
    (tmp_path / "reference").mkdir()
    (tmp_path / "reference" / "rates.md").write_text("The day rate is 900.")
    open_page(page, server)
    finish_session(page)
    page.set_input_files("#reference", {"name": "cv.txt", "mimeType": "text/plain", "buffer": b"Ten years of plumbing."})
    expect(page.locator("#reference-name")).to_have_text("cv.txt")
    page.fill("#notes", "Ask about VAT")
    spoken = [
        {"speaker": "You", "start": 0, "end": 1, "final": "What is the rate?", "live": ""},
        {"speaker": "Them", "start": 2, "end": 3, "final": "It is", "live": "nine hundred"},
    ]
    page.evaluate("spoken => showParagraphs(spoken)", spoken)
    ask(page, "What did they say?")
    expect(page.locator("#cost")).to_have_text("Estimated cost of this session: $0.009")  # so the answer has ended
    expect(page.locator("#question")).to_have_value("")
    transcript = "You: What is the rate?\nThem: It is nine hundred"
    material = "Reference material:\n\n## rates.md\n\nThe day rate is 900.\n\n## cv.txt\n\nTen years of plumbing."
    assert newest(page, ".said").text_content() == (
        f"{models.QUESTION_PROMPT}\n\n{material}|{asked('What did they say?', transcript, 'Ask about VAT')}"
    )
    [record] = server.folder.glob("*-model.md")
    assert re.search(r"^## Ask, .+\n\nQuestion: What did they say\?\n", record.read_text(), re.MULTILINE)


@pytest.mark.parametrize("mode", ["me", "call", "listen", "file"])
def test_a_question_can_be_asked_after_a_session_until_the_next_one_starts(page, server, mode):
    if mode in ("call", "listen"):
        finish_session_with_an_app(page, server, mode)
        expect(page.locator("#toggle")).to_have_text("Start")
    else:
        open_page(page, server)
        if mode == "file":
            choose_file(page)
            page.click("#toggle")
            expect(page.locator("#tidy")).to_be_visible()
        else:
            finish_session(page)
    ask(page, "Who spoke?")
    expect(newest(page, ".said")).to_contain_text("My question: Who spoke?")
    expect(page.locator("#cost")).to_have_text("Estimated cost of this session: $0.009")  # so the answer has ended
    expect(page.locator("#question")).to_have_value("")
    [record] = server.folder.glob("*-model.md")
    assert re.search(r"^## Ask, .+\n\nQuestion: Who spoke\?\n", record.read_text(), re.MULTILINE)
    page.fill("#question", "A question about the old session")
    choose_file(page)
    page.click("#toggle")
    expect(page.locator("#items > article")).to_have_count(0)
    expect(page.locator("#question")).to_have_value("")


@pytest.mark.parametrize("mode", ["me", "call", "listen"])
def test_nothing_on_the_page_uses_a_model_while_a_session_records(page, server, mode):
    finish_session_with_an_app(page, server, "call")
    expect(page.locator("#questions-pane")).to_be_visible()
    expect(page.locator("#tidy")).to_be_visible()
    pick_mode(page, mode)
    start_session(page)
    expect(page.locator("#transcript .word:not(.live)")).not_to_have_count(0)
    for control in ("#questions-pane", "#question", "#ask", "#reference-pick", "#tidy"):
        expect(page.locator(control)).to_be_hidden()
    assert "claude" not in page.locator("body").inner_text().lower()
    page.click("#toggle")
    expect(page.locator("#questions-pane")).to_be_visible()


def test_a_session_that_records_is_not_listed_in_another_tab_until_it_ends(page, server):
    open_page(page, server)
    start_session(page)
    expect(page.locator("#transcript .word:not(.live)")).to_have_count(4)  # so its transcript is saved
    other = page.context.new_page()
    with other.expect_response("**/sessions") as listed:
        other.goto(server.url)
    assert listed.value.json() == []
    page.click("#toggle")
    expect(page.locator("#head")).to_be_visible()  # so the session has ended
    regain_focus(other)
    expect(other.locator("#sessions b")).to_have_text([SPOKEN])


def test_the_transcript_keeps_clear_of_the_edge_with_no_panel_beside_it(page, server, monkeypatch):
    monkeypatch.setattr(tidy, "has_credentials", lambda: False)
    gap = "innerWidth - $('transcript-pane').getBoundingClientRect().right"
    open_page(page, server)
    start_session(page)
    assert page.evaluate(gap) == 16
    expect(page.locator("#transcript .word:not(.live)")).to_have_count(4)
    page.click("#toggle")
    expect(page.locator("#head")).to_be_visible()
    assert page.evaluate(gap) == 16


def test_the_panel_shows_when_the_connection_is_lost_during_a_session(page, server):
    open_page(page, server)
    start_session(page)
    expect(page.locator("#transcript .word:not(.live)")).to_have_count(4)
    page.evaluate("session.ws.close()")
    expect(page.locator("#status")).to_have_text(re.compile("^The connection to live.py was lost."))
    ask(page, "Who spoke?")
    expect(newest(page, ".said")).to_contain_text("My question: Who spoke?")


@pytest.mark.parametrize("mode", ["me", "file"])
def test_a_chosen_file_is_named_under_the_box_and_can_be_removed(page, server, mode):
    open_page(page, server)
    if mode == "file":
        choose_file(page)
        page.click("#toggle")
        expect(page.locator("#tidy")).to_be_visible()
    else:
        finish_session(page)
    expect(page.locator("#questions-pane #reference-pick")).to_be_visible()
    expect(page.locator("#reference-name")).to_have_text("Add file")
    expect(page.locator("#reference-remove")).to_be_hidden()
    page.set_input_files("#reference", {"name": "cv.txt", "mimeType": "text/plain", "buffer": b"Ten years of plumbing."})
    expect(page.locator("#reference-name")).to_have_text("cv.txt")
    ask(page, "Who spoke?")
    expect(newest(page, ".said")).to_contain_text("## cv.txt Ten years of plumbing.|Transcript:")
    expect(newest(page, ".files")).to_have_text("Files sent: cv.txt")
    page.click("#reference-remove")
    expect(page.locator("#reference-name")).to_have_text("Add file")
    expect(page.locator("#reference-remove")).to_be_hidden()
    ask(page, "And now?")
    expect(newest(page, ".said")).to_contain_text("My question: And now?")
    expect(newest(page, ".files")).to_have_text("Files sent: none")


def test_a_file_that_is_not_text_is_not_added(page, server):
    open_page(page, server)
    finish_session(page)
    page.set_input_files("#reference", {"name": "cv.pdf", "mimeType": "application/pdf", "buffer": b"%PDF"})
    expect(page.locator("#status")).to_have_text("Choose a .md or .txt file.")
    expect(page.locator("#reference-name")).to_have_text("Add file")


def test_each_question_adds_an_item_with_the_newest_at_the_top(page, server, tmp_path):
    (tmp_path / "reference").mkdir()
    (tmp_path / "reference" / "prix élevé – 料金.md").write_text("The day rate is 900.")
    open_page(page, server)
    finish_session(page)
    ask(page, "Who spoke?")
    expect(newest(page, ".said")).to_contain_text("My question: Who spoke?")
    ask(page, "And when?")
    expect(newest(page, ".said")).to_contain_text("My question: And when?")
    expect(page.locator("#items h3")).to_have_text(["Your question"] * 2)
    expect(page.locator("#items .asked")).to_have_text(["And when?", "Who spoke?"])
    expect(page.locator("#items .when")).to_have_text([re.compile(r"^\d\d:\d\d")] * 2)
    expect(page.locator("#items .files")).to_have_text(["Files sent: prix élevé – 料金.md"] * 2)


def test_two_questions_at_once_both_finish_in_their_own_items(page, server):
    open_page(page, server)
    finish_session(page)
    server.answers_run.clear()
    ask(page, "Who spoke?")
    ask(page, "And when?")
    expect(page.locator("#items .said")).to_have_text(["Reading the transcript…"] * 2)
    server.answers_run.set()
    expect(page.locator("#items .said").nth(0)).to_contain_text("My question: And when?")
    expect(page.locator("#items .said").nth(1)).to_contain_text("My question: Who spoke?")
    expect(page.locator("#cost")).to_have_text("Estimated cost of this session: $0.019")
    [record] = server.folder.glob("*-model.md")
    assert re.findall(r"^Question: (.+)$", record.read_text(), re.MULTILINE) == ["Who spoke?", "And when?"]
    assert record.read_text().count("Estimated cost: $0.009256") == 2


def test_a_second_enter_does_not_send_the_same_question_twice(page, server):
    open_page(page, server)
    finish_session(page)
    server.answers_run.clear()
    sent = count_answers(page)
    ask(page, "Who spoke?")
    page.press("#question", "Enter")
    expect(page.locator("#question")).to_have_value("")
    server.answers_run.set()
    expect(newest(page, ".said")).to_contain_text("My question: Who spoke?")
    assert len(sent) == 1


def test_a_request_still_running_when_a_new_session_starts_adds_nothing_to_it(page, server):
    open_page(page, server)
    finish_session(page)
    server.answers_run.clear()
    ask(page, "Who spoke?")
    expect(page.locator("#items > article")).to_have_count(1)
    start_session(page)
    expect(page.locator("#items > article")).to_have_count(0)
    server.answers_run.set()
    expect(page.locator("#transcript .word:not(.live)")).to_have_count(4)
    page.click("#toggle")
    expect(page.locator("#toggle")).to_have_text("Start")
    ask(page, "Who speaks now?")
    expect(newest(page, ".said")).to_contain_text("My question: Who speaks now?")
    expect(page.locator("#items > article")).to_have_count(1)
    expect(page.locator("#question")).to_have_value("")


def test_the_panel_folds_and_opens_again(page, server):
    open_page(page, server)
    finish_session(page)
    fold = page.locator("#fold-questions")
    expect(fold).to_have_attribute("aria-label", "Hide questions")
    fold.click()
    expect(page.locator("#question")).to_be_hidden()
    expect(fold).to_have_attribute("aria-expanded", "false")
    expect(fold).to_have_attribute("aria-label", "Show questions")
    assert page.locator("#questions-pane").bounding_box()["width"] < 60
    expect(page.locator("#notes")).to_be_visible()  # each pane folds on its own
    page.click("#fold-notes")
    expect(page.locator("#notes")).to_be_hidden()
    fold.click()
    expect(page.locator("#question")).to_be_visible()
    expect(fold).to_have_attribute("aria-expanded", "true")
    expect(page.locator("#notes")).to_be_hidden()


def test_new_items_do_not_move_an_earlier_one_the_user_is_reading(page, server):
    open_page(page, server)
    finish_session(page)
    for number in range(3):
        ask(page, f"Question {number}?")
        expect(newest(page, ".said")).to_contain_text(f"My question: Question {number}?")
    top = "document.querySelector('#items article:last-child').getBoundingClientRect().top"
    page.evaluate("$('items').scrollTop = $('items').scrollHeight")
    before = page.evaluate(top)
    assert page.evaluate("$('items').scrollTop") > 100
    server.answers_run.clear()
    ask(page, "A new one?")
    expect(page.locator("#items > article")).to_have_count(4)
    assert page.evaluate(top) == pytest.approx(before, abs=1)
    server.answers_run.set()  # the new item grows as its answer is written
    expect(newest(page, ".said")).to_contain_text("My question: A new one?")
    expect(newest(page, ".files")).to_have_text("Files sent: none")
    assert page.evaluate(top) == pytest.approx(before, abs=1)
    # At the top, the newest item shows
    page.evaluate("$('items').scrollTop = 0")
    ask(page, "The last one?")
    expect(newest(page, ".said")).to_contain_text("My question: The last one?")
    assert page.evaluate("$('items').scrollTop") == 0


def test_the_panel_adds_up_what_claude_costs(page, server):
    open_page(page, server)
    finish_session(page)
    cost = page.locator("#cost")
    expect(cost).to_have_text("")
    ask(page, "Who spoke?")
    expect(cost).to_have_text("Estimated cost of this session: $0.009")
    page.fill("#notes", "refuse")  # fake_write refuses this, and it is still billed
    page.click("#tidy")
    expect(page.locator("#status")).to_have_text("Could not tidy up. Claude would not tidy this transcript.")
    expect(cost).to_have_text("Estimated cost of this session: $0.019")
    page.fill("#notes", "ladder")
    page.click("#tidy")
    expect(page.locator("#draft-pane")).to_be_visible()
    expect(cost).to_have_text("Estimated cost of this session: $0.028")
    ask(page, "cut off")  # what this one used is not known
    expect(cost).to_have_text("Estimated cost of this session: at least $0.028")
    page.click("#back")
    start_session(page)
    expect(cost).to_have_text("")


def test_the_panel_says_so_when_the_cost_does_not_arrive(page, server):
    open_page(page, server)
    finish_session(page)
    page.evaluate("const wait = AbortSignal.timeout; AbortSignal.timeout = ms => wait.call(AbortSignal, ms === 5000 ? 300 : ms)")
    page.route("**/cost?*", lambda route: None)  # never answered
    ask(page, "Who spoke?")
    expect(page.locator("#cost")).to_have_text("Estimated cost of this session: not known, because live.py did not reply")
    page.unroute("**/cost?*")
    ask(page, "And now?")
    expect(page.locator("#cost")).to_have_text("Estimated cost of this session: $0.019")


def test_an_answer_cut_off_by_live_py_keeps_its_words(page, server):
    open_page(page, server)
    finish_session(page)
    # A reply that breaks off part way, which a routed reply cannot do
    page.evaluate("""() => {
      const real = window.fetch;
      window.fetch = (url, options) => String(url).startsWith("/answer") ? Promise.resolve(new Response(new ReadableStream({
        start(out) { out.enqueue(new TextEncoder().encode("They said")); setTimeout(() => out.error(new Error("gone")), 100); }
      }))) : real(url, options);
    }""")
    ask(page, "Who spoke?")
    expect(newest(page, ".said")).to_have_text(f"They said {NO_REPLY}")
    expect(page.locator("#question")).to_have_value("Who spoke?")


def test_a_failed_question_does_not_replace_one_typed_since(page, server):
    open_page(page, server)
    finish_session(page)
    server.answers_run.clear()
    ask(page, "no key")
    page.fill("#question", "And when?")
    server.answers_run.set()
    expect(newest(page, ".said")).to_have_text("Could not answer the question. Claude needs a sign-in.")
    expect(page.locator("#question")).to_have_value("And when?")
    expect(newest(page, ".asked")).to_have_text("no key")


def test_an_answer_that_starts_with_a_question_line_is_shown_whole(page, server):
    open_page(page, server)
    finish_session(page)
    page.route("**/answer?*", lambda route: route.fulfill(body="Question: is the first word.\nYes."))
    ask(page, "Who spoke?")
    expect(newest(page, ".said")).to_have_text("Question: is the first word. Yes.")
    expect(newest(page, ".asked")).to_have_text("Who spoke?")


def test_a_question_typed_while_claude_answers_is_kept(page, server):
    open_page(page, server)
    finish_session(page)
    page.evaluate("$('question').value = 'Who spoke?'; askQuestion(); $('question').value = 'And when?'")
    expect(newest(page, ".said")).to_contain_text("My question: Who spoke?")
    expect(page.locator("#question")).to_have_value("And when?")


NO_REPLY = (
    "Could not answer the question, because live.py did not reply. Check it is running in the terminal, then press Ask again."
)


@pytest.mark.parametrize(
    ("question", "shown"),
    [
        ("no key", "Could not answer the question. Claude needs a sign-in."),
        ("silent", "Could not answer the question. The model gave no answer. Press Ask again."),
        ("cut off", f"{models.QUESTION_PROMPT}| Claude stopped early."),
    ],
)
def test_a_question_that_fails_says_why_and_stays_in_the_box(page, server, question, shown):
    open_page(page, server)
    finish_session(page)
    ask(page, question)
    expect(newest(page, ".said")).to_have_text(shown)
    expect(newest(page, ".asked")).to_have_text(question)
    expect(page.locator("#question")).to_have_value(question)
    expect(page.locator("#ask")).to_be_enabled()


def test_a_question_with_no_words_in_the_transcript_says_what_to_do(page, server):
    open_page(page, server)
    finish_session(page)
    page.evaluate("showParagraphs([])")
    ask(page, "Who spoke?")
    expect(newest(page, ".said")).to_have_text(
        "Could not answer the question. There are no words in the transcript to ask about. Start a new session."
    )
    expect(page.locator("#question")).to_have_value("Who spoke?")


def test_a_question_can_be_sent_again_when_live_py_does_not_reply(page, server):
    open_page(page, server)
    finish_session(page)
    page.route("**/answer?*", lambda route: route.abort())
    ask(page, "Who spoke?")
    expect(newest(page, ".said")).to_have_text(NO_REPLY)
    expect(page.locator("#question")).to_have_value("Who spoke?")
    page.unroute("**/answer?*")
    page.press("#question", "Enter")
    expect(newest(page, ".said")).to_contain_text("My question: Who spoke?")
    expect(page.locator("#question")).to_have_value("")


def test_a_question_says_so_when_live_py_hangs(page, server):
    open_page(page, server)
    finish_session(page)
    page.evaluate("const wait = AbortSignal.timeout; AbortSignal.timeout = ms => wait.call(AbortSignal, ms === MODEL_WAIT ? 300 : ms)")
    page.route("**/answer?*", lambda route: None)  # never answered
    ask(page, "Who spoke?")
    expect(newest(page, ".said")).to_have_text(NO_REPLY)
    expect(page.locator("#question")).to_have_value("Who spoke?")


def test_the_box_says_what_is_sent_and_shows_only_while_a_model_is_connected(page, server, monkeypatch):
    open_page(page, server)
    finish_session(page)
    sending = (
        "Ask sends the transcript, your notes and any reference files to claude-opus-5-5, through Anthropic. "
        "It can be wrong, so check an answer before you use it. Answers are saved in the transcripts folder."
    )
    expect(page.locator("#ask-note")).to_have_text(sending)
    page.fill("#question", "Who spoke?")
    monkeypatch.setattr(tidy, "has_credentials", lambda: False)
    regain_focus(page)
    expect(page.locator("#questions-pane")).to_be_hidden()
    expect(page.locator("#tidy")).to_be_hidden()
    monkeypatch.setattr(tidy, "has_credentials", lambda: True)
    regain_focus(page)
    expect(page.locator("#tidy")).to_be_enabled()
    expect(page.locator("#question")).to_have_value("Who spoke?")
    expect(page.locator("#ask-note")).to_have_text(sending)


def test_a_model_server_is_named_and_shows_no_cost(page, server, monkeypatch):
    monkeypatch.setenv("TRANSCRIBE_MODEL_URL", "http://localhost:9/v1")
    monkeypatch.setenv("TRANSCRIBE_MODEL", "small-model")
    open_page(page, server)
    finish_session(page)
    place = "a model server on this Mac"
    expect(page.locator("#ask-note")).to_contain_text(f"to small-model, through {place}. It can be wrong")
    expect(page.locator("#tidy")).to_have_attribute("title", f"Uses small-model. Sends the transcript and your notes to {place}.")
    with page.expect_response("**/cost?*"):
        ask(page, "Who spoke?")
    expect(newest(page, ".said")).to_contain_text("My question: Who spoke?")
    expect(page.locator("#cost")).to_have_text("")
    server.jobs_run.clear()
    page.click("#tidy")
    expect(page.locator("#status")).to_have_text(f"small-model is reading the transcript. It and your notes are sent to {place}.")
    server.jobs_run.set()
    expect(page.locator("#draft-pane")).to_be_visible()


LONG_TRANSCRIPT = """showParagraphs(Array.from({length: 60}, (_, i) =>
  ({speaker: i % 2 ? "You" : "Them", start: i * 10, end: i * 10 + 9, final: "Some words that were said.", live: ""})))"""


def test_the_notes_the_transcript_and_the_panel_fit_a_small_window(page, server):
    page.set_viewport_size({"width": 1280, "height": 700})
    open_page(page, server)
    finish_session(page)
    ask(page, "Who spoke?")
    expect(newest(page, ".said")).to_contain_text("My question: Who spoke?")
    page.evaluate(LONG_TRANSCRIPT)
    boxes = [page.locator(pane).bounding_box() for pane in ("#notes-pane", "#transcript-pane", "#questions-pane")]
    assert [box["width"] >= least for box, least in zip(boxes, (300, 500, 300), strict=True)] == [True] * 3
    for left, right in zip(boxes, [*boxes[1:], {"x": 1280}], strict=True):
        assert left["x"] + left["width"] == pytest.approx(right["x"], abs=1)
    assert page.evaluate("['notes-pane', 'transcript-pane', 'questions-pane', 'items'].filter(id => $(id).scrollWidth > $(id).clientWidth)") == []
    assert page.evaluate("document.documentElement.scrollHeight") == 700
    assert page.locator("#notes").bounding_box()["height"] > 300
    assert page.locator("#items").bounding_box()["height"] > 230
    # A paragraph that is played scrolls into view whole, from above and from below
    clear = """from => {
      const pane = $("transcript-pane"), view = [...views.values()][20];
      pane.scrollTop = from === "above" ? 0 : pane.scrollHeight;
      playFrom(view.paragraph.start + 1);
      view.el.scrollIntoView({block: "nearest"});
      const box = view.el.getBoundingClientRect();
      return box.top >= pane.getBoundingClientRect().top && box.bottom <= pane.getBoundingClientRect().bottom;
    }"""
    assert page.evaluate(clear, "above") is True
    assert page.evaluate(clear, "below") is True


@pytest.mark.parametrize("width", [900, 1000, 1280])
def test_the_end_of_the_transcript_stays_in_view_after_stop(page, server, width):
    page.set_viewport_size({"width": width, "height": 800})
    open_page(page, server)
    start_session(page)
    expect(page.locator("#transcript .word:not(.live)")).to_have_count(4)
    page.evaluate(LONG_TRANSCRIPT.replace("Some words", "Some words that take more than one line to show in a narrow pane, and more"))
    below = "() => { const pane = $('transcript-pane'); return pane.scrollHeight - pane.scrollTop - pane.clientHeight; }"
    assert page.evaluate(below) < 2
    page.click("#toggle")
    expect(page.locator("#toggle")).to_have_text("Start")
    expect(page.locator("#questions-pane")).to_be_visible()
    assert page.evaluate(below) < 2


@pytest.mark.parametrize("width", [760, 1000])
def test_every_pane_can_be_reached_in_a_narrow_window(page, server, width):
    page.set_viewport_size({"width": width, "height": 700})
    open_page(page, server)
    finish_session(page)
    ask(page, "Who spoke?")
    expect(newest(page, ".said")).to_contain_text("My question: Who spoke?")
    # A new answer shows without scrolling to the panel
    expect(newest(page, ".said")).to_be_in_viewport()
    assert page.evaluate("$('questions-pane').getBoundingClientRect().bottom <= innerHeight + 1") is True
    assert page.evaluate("document.querySelector('main').scrollWidth <= innerWidth") is True
    for pane, least in (("#notes", 60), ("#transcript", 20), ("#items", 100)):
        page.locator(pane).scroll_into_view_if_needed()
        assert page.locator(pane).bounding_box()["height"] >= least
    page.click("#fold-questions")
    page.click("#fold-notes")
    expect(page.locator("#items")).to_be_hidden()
    expect(page.locator("#notes")).to_be_hidden()
    expect(page.locator("#transcript")).to_be_visible()


def test_the_panel_stays_beside_a_draft(page, server):
    open_page(page, server)
    finish_session(page)
    ask(page, "Who spoke?")
    expect(newest(page, ".said")).to_contain_text("My question: Who spoke?")
    page.click("#tidy")
    expect(page.locator("#draft-pane")).to_be_visible()
    expect(page.locator("#transcript-pane")).to_be_hidden()
    expect(page.locator("#items > article")).to_have_count(1)
    assert page.locator("#draft-pane").bounding_box()["width"] > 800
    page.click("#show-transcript")
    expect(page.locator("#transcript-pane")).to_be_visible()
    assert page.locator("#draft-pane").bounding_box()["width"] > 300
    expect(page.locator("#question")).to_be_visible()


def finish_session_with_an_app(page, server, mode):
    """Run a Call or Listen session to its end, and return its name."""
    server.build_helper([{"id": "com.example.calls", "name": "Calls"}])
    open_page(page, server)
    pick_mode(page, mode)
    page.select_option("#call-app", "com.example.calls")
    start_session(page)
    expect(page.locator("#label")).to_be_hidden()
    expect(page.locator("#transcript .word:not(.live)")).not_to_have_count(0)
    page.click("#toggle")
    expect(page.locator("#status")).to_have_text(re.compile(r"^Saved to transcripts/[0-9-]+\.md$"))
    return page.locator("#status").inner_text().removeprefix("Saved to transcripts/").removesuffix(".md")


CALLS = [{"id": "com.example.calls", "name": "Calls"}]


def choose_app(page, server, mode, apps=CALLS):
    """Open the page with Call or Listen picked, and the first of these apps."""
    server.build_helper(apps)
    open_page(page, server)
    pick_mode(page, mode)
    page.select_option("#call-app", apps[0]["id"])


def test_the_bars_stay_on_one_row_with_a_long_app_name_and_a_long_title(page, server):
    choose_app(page, server, "call", [{"id": "com.example.long", "name": "Microsoft Teams (work or school)"}])
    middles = """ids => ids.map(id => { const box = $(id).getBoundingClientRect(); return Math.round(box.top + box.height / 2); })"""
    start_session(page)
    page.keyboard.type("Context: " + "a very long title " * 20)
    assert len(set(page.evaluate(middles, ["activity", "levels", "toggle"]))) == 1
    expect(page.locator("#transcript .word:not(.live)")).to_have_count(8)
    page.click("#toggle")
    expect(page.locator("#session-title")).to_have_text(re.compile("^A very long title"))
    row = ["to-sessions", "session-title", "session-when", "copy-transcript", "tidy"]
    assert len(set(page.evaluate(middles, row))) == 1
    page.click("#tidy")
    expect(page.locator("#draft-pane")).to_be_visible()
    assert len(set(page.evaluate(middles, ["to-sessions", "session-title", "copy", "back"]))) == 1
    page.click("#back")
    expect(page.locator("#show-draft")).to_be_visible()
    assert len(set(page.evaluate(middles, [*row, "show-draft"]))) == 1
    assert page.evaluate("document.documentElement.scrollWidth") == 1280


def pill_colours(page):
    return page.locator("#transcript .pill").evaluate_all("pills => pills.map(pill => getComputedStyle(pill).color)")


def test_label_speakers_names_the_apps_voices_after_a_call(page, server):
    name = finish_session_with_an_app(page, server, "call")
    page.fill("#notes", "Ask about the ladder")
    expect(page.locator("#label")).to_be_visible()
    expect(page.locator("#label")).to_be_enabled()
    assert strip_colours(page) == [1, 2]
    server.jobs_run.clear()
    page.click("#label")
    expect(page).to_have_title("Labelling speakers - Verbatim")
    expect(page.locator("#status")).to_have_text("Labelling speakers. This can take a minute.")
    for control in ("#toggle", "#tidy", "#label", "#modes input[value=me]", "#clean"):
        expect(page.locator(control)).to_be_disabled()
    server.jobs_run.set()
    expect(page.locator("#status")).to_have_text(f"Saved to transcripts/{name}.md")
    expect(page.locator("#reveal")).to_be_visible()
    expect(page.locator("#transcript .pill")).to_have_text(["You", "Speaker 1", "Speaker 2"])
    expect(page.locator("#transcript .paragraph > p:not(.gap)")).to_have_text(
        ["Word0 word1 word2 Margaret", "Hello there.", "We should start."]
    )
    assert (server.folder / f"{name}.md").read_text().endswith(
        "\n\n[00:00:00] You: Word0 word1 word2 Margaret\n\n[00:00:00] Speaker 1: Hello there.\n\n[00:00:02] Speaker 2: We should start.\n"
    )
    assert len(set(pill_colours(page))) == 3  # You and Speaker 1 would share a colour without the shift
    assert page.evaluate("[1, 2, 3, 4, 5, 6, 9].map(n => speakerColour(`Speaker ${n}`)).includes(speakerColour('You'))") is False
    expect(page).to_have_title("Verbatim")
    expect(page.locator("#notes")).to_have_value("Ask about the ladder")
    expect(page.locator("#transcript button.at")).to_have_count(3)
    assert strip_colours(page) == [1, 2, 3]  # the strip is drawn again for the new paragraphs
    for control in ("#toggle", "#tidy", "#label", "#transcript button.at >> nth=1"):
        expect(page.locator(control)).to_be_enabled()


def test_label_speakers_names_the_voices_after_listen(page, server):
    name = finish_session_with_an_app(page, server, "listen")
    page.click("#label")
    expect(page.locator("#status")).to_have_text(f"Saved to transcripts/{name}.md")
    expect(page.locator("#transcript .pill")).to_have_text(["Speaker 1", "Speaker 2"])
    assert len(set(pill_colours(page))) == 2
    assert (server.folder / f"{name}.md").read_text().endswith(
        "\n\n[00:00:00] Speaker 1: Hello there.\n\n[00:00:02] Speaker 2: We should start.\n"
    )


def test_label_speakers_is_not_offered_after_me_or_file(page, server):
    open_page(page, server)
    start_session(page)
    expect(page.locator("#transcript .word:not(.live)")).to_have_text(SPOKEN.split())
    page.click("#toggle")
    expect(page.locator("#tidy")).to_be_visible()
    expect(page.locator("#label")).to_be_hidden()
    choose_file(page)
    page.click("#toggle")
    expect(page.locator("#transcript .paragraph > p:not(.gap)")).to_have_text(["Hello there. We should start."])
    expect(page.locator("#tidy")).to_be_visible()
    expect(page.locator("#label")).to_be_hidden()


def test_label_speakers_shows_only_when_the_speaker_model_is_there(page, server):
    server.speakers_ready = False
    finish_session_with_an_app(page, server, "call")
    expect(page.locator("#toggle")).to_have_text("Start")
    expect(page.locator("#label")).to_be_hidden()
    server.speakers_ready = True
    regain_focus(page)
    expect(page.locator("#label")).to_be_visible()
    expect(page.locator("#label")).to_be_enabled()


def test_label_speakers_can_be_pressed_again_when_live_py_does_not_reply(page, server):
    name = finish_session_with_an_app(page, server, "call")
    page.route("**/label?*", lambda route: route.abort())
    page.click("#label")
    expect(page.locator("#status")).to_have_text(
        "Could not label the speakers, because live.py did not reply. Check it is running in the terminal, "
        "then press Label speakers again."
    )
    expect(page.locator("#label")).to_be_enabled()
    expect(page.locator("#transcript .pill")).to_have_text(["You", "Them"])
    page.unroute("**/label?*")
    page.click("#label")
    expect(page.locator("#status")).to_have_text(f"Saved to transcripts/{name}.md")
    expect(page.locator("#transcript .pill")).to_have_text(["You", "Speaker 1", "Speaker 2"])


def test_label_speakers_shows_why_a_run_failed_and_can_be_pressed_again(page, server):
    finish_session_with_an_app(page, server, "call")
    failed = "Could not transcribe the file. Check that it plays, then try again."
    page.route("**/label?*", lambda route: route.fulfill(status=500, body=failed))
    page.click("#label")
    expect(page.locator("#status")).to_have_text(failed)
    expect(page.locator("#label")).to_be_enabled()
    expect(page.locator("#toggle")).to_be_enabled()
    expect(page.locator("#transcript .pill")).to_have_text(["You", "Them"])


def test_label_speakers_is_hidden_while_a_draft_shows(page, server):
    finish_session_with_an_app(page, server, "call")
    page.click("#tidy")
    expect(page.locator("#draft-pane")).to_be_visible()
    expect(page.locator("#label")).to_be_hidden()
    page.click("#back")
    expect(page.locator("#label")).to_be_visible()


@pytest.mark.parametrize(
    ("user_agent", "standalone", "warning"),
    [(SAFARI, False, SAFARI_MUTED), (SAFARI, True, MUTED), (WEBKIT, False, MUTED), (CHROME, False, MUTED)],
)
def test_a_muted_microphone_shows_a_warning_until_it_comes_back(page, server, user_agent, standalone, warning):
    pretend_to_be(page, user_agent, standalone)
    open_page(page, server)
    start_session(page)
    expect(page.locator("#status")).to_have_text("")
    set_muted(page, True)
    expect(page.locator("#status")).to_have_text(warning)
    set_muted(page, False)
    expect(page.locator("#status")).to_have_text("")


def test_a_microphone_that_comes_back_leaves_other_messages_alone(page, server):
    open_page(page, server)
    start_session(page)
    set_muted(page, True)
    page.evaluate("setStatus('Copied the transcript')")
    set_muted(page, False)
    expect(page.locator("#status")).to_have_text("Copied the transcript")


@pytest.mark.parametrize(
    ("user_agent", "standalone", "shown"),
    [(SAFARI, False, True), (SAFARI, True, False), (WEBKIT, False, False), (CHROME, False, False)],
)
def test_the_dock_hint_shows_only_in_a_safari_tab(page, server, user_agent, standalone, shown):
    server.build_helper([{"id": "com.apple.Safari", "name": "Safari"}])
    pretend_to_be(page, user_agent, standalone)
    open_page(page, server)
    pick_mode(page, "call")
    page.select_option("#call-app", "com.apple.Safari")
    expect(page.locator("#dock-hint")).to_be_visible(visible=shown)


def test_the_dock_hint_shows_only_for_a_call_in_safari_before_it_starts(page, server):
    server.build_helper([{"id": "com.apple.Safari", "name": "Safari"}, {"id": "com.example.calls", "name": "Calls"}])
    pretend_to_be(page, SAFARI)
    open_page(page, server)
    hint = page.locator("#dock-hint")
    pick_mode(page, "call")
    expect(hint).to_be_hidden()
    page.select_option("#call-app", "com.example.calls")
    expect(hint).to_be_hidden()
    page.select_option("#call-app", "com.apple.Safari")
    expect(hint).to_have_text("In a Safari tab, Safari mutes you in the call. Use Verbatim from the Dock instead.")
    expect(hint).to_be_visible()
    pick_mode(page, "listen")
    expect(hint).to_be_hidden()
    pick_mode(page, "call")
    expect(hint).to_be_visible()
    start_session(page)
    expect(hint).to_be_hidden()
    expect(page.locator("#transcript .word:not(.live)")).not_to_have_count(0)
    page.click("#toggle")
    expect(page.locator("#toggle")).to_have_text("Start")
    expect(hint).to_be_hidden()


def test_the_dock_icon_loads(page, server):
    open_page(page, server)
    href = page.locator("link[rel=apple-touch-icon]").get_attribute("href")
    drawn = "async href => { const icon = new Image(); icon.src = href; await icon.decode(); return icon.naturalWidth; }"
    assert page.evaluate(drawn, href) == 512


OLD = "2025-12-08-140200"
OLD_CALL = (
    "# Transcript, 8 December 2025, 14:02\n\n[00:00:00] Speaker 1: Is the permit in?\n\n[00:00:03] You: I sent it on Monday.\n\n"
    "[00:00:06] Speaker 2: I can ring them.\n"
)
OLD_RECORD = """# Model record, 8 December 2025, 14:02

## Ask, 8 December 2025, 14:05

Question: Is the permit in?

Yes, on Monday.

Reference: plan.md
Model: claude-opus-5-5
Tokens: 1 input, 0 cache write, 0 cache read, 1 output
Estimated cost: $0.000024

## Tidy up, 8 December 2025, 14:07

Model: claude-opus-5-5
Tokens: 1 input, 0 cache write, 0 cache read, 1 output
Estimated cost: $0.000024

## Ask, 8 December 2025, 14:10

Question: Who rings?

Speaker 2.

Reference: none
Tokens: usage unknown
Estimated cost: unknown
"""


@pytest.fixture
def old(server):
    """Save an earlier call with no audio, as live.py leaves one whose sound was deleted. Returns the folder."""
    server.folder.mkdir()
    (server.folder / f"{OLD}.md").write_text(OLD_CALL)
    (server.folder / f"{OLD}-notes.md").write_text("Context: the water permit\n\nChase it")
    (server.folder / f"{OLD}-model.md").write_text(OLD_RECORD)
    return server.folder


def open_old(page, server):
    """Open the page, then the earlier call."""
    open_page(page, server)
    page.click("#sessions .open")
    expect(page.locator("#session-title")).to_have_text("The water permit")


def test_an_earlier_session_opens_with_its_transcript_notes_and_answers(page, server, old):
    open_page(page, server)
    expect(page.locator("#session-count")).to_have_text("1 saved on this Mac")
    expect(page.locator("#sessions b")).to_have_text(["The water permit"])
    expect(page.locator("#sessions .when")).to_have_text(["Call, 8 Dec 2025, 14:02"])
    assert strip_colours(page, "#sessions canvas") == [1, 2, 3]
    open_old(page, server)
    expect(page.locator("#transcript .pill")).to_have_text(["Speaker 1", "You", "Speaker 2"])
    expect(page.locator("#transcript .paragraph > p:not(.gap)")).to_have_text(["Is the permit in?", "I sent it on Monday.", "I can ring them."])
    expect(page.locator("#notes")).to_have_value("Context: the water permit\n\nChase it")
    expect(page.locator("#items h3")).to_have_text(["Your question"] * 2)
    expect(page.locator("#items .asked")).to_have_text(["Who rings?", "Is the permit in?"])
    expect(page.locator("#items .said")).to_have_text(["Speaker 2.", "Yes, on Monday."])
    expect(page.locator("#items .when")).to_have_text(["8 December 2025, 14:10", "8 December 2025, 14:05"])
    expect(page.locator("#items .files")).to_have_text(["Files sent: none", "Files sent: plan.md"])
    assert strip_colours(page) == [1, 2, 3]


def test_an_earlier_session_with_no_audio_says_so_and_still_shows_who_spoke(page, server, old):
    open_old(page, server)
    expect(page.locator("#status")).to_have_text("The audio for this session is missing from the transcripts folder, so it cannot be played.")
    for control in ("#play", "#player-time", "#speed"):
        expect(page.locator(control)).to_be_hidden()
    expect(page.locator("#track canvas")).to_be_visible()


def test_an_earlier_session_can_be_edited_asked_about_and_tidied(page, server, old):
    open_old(page, server)
    page.fill("#notes", "Context: the permit call")
    ask(page, "Who spoke?")
    expect(newest(page, ".said")).to_contain_text("Speaker 2: I can ring them.")
    page.click("#tidy")
    expect(page.locator("#draft-pane")).to_be_visible()
    assert (old / f"{OLD}-notes.md").read_text() == "Context: the permit call"
    assert (old / f"{OLD}-tidy.md").exists()
    points = page.locator("#topics").inner_text()
    page.click("#to-sessions")
    expect(page.locator("#sessions b")).to_have_text(["The permit call"])  # the list is read again
    page.click("#sessions .open")
    expect(page.locator("#notes")).to_be_visible()
    page.click("#show-draft")
    expect(page.locator("#draft-pane")).to_be_visible()
    assert page.locator("#topics").inner_text() == points


def test_a_session_that_ends_joins_the_list_and_another_can_start(page, server, old):
    open_page(page, server)
    finish_session(page)
    page.click("#to-sessions")
    expect(page.locator("#sessions b")).to_have_text([SPOKEN, "The water permit"])
    page.click("#sessions .open >> nth=1")
    expect(page.locator("#session-title")).to_have_text("The water permit")
    finish_session(page)
    expect(page.locator("#items > article")).to_have_count(0)
    expect(page.locator("#notes")).to_have_value("")


def test_notes_that_are_not_saved_keep_the_session_open(page, server, old):
    open_old(page, server)
    page.route("**/notes?*", lambda route: route.abort())
    page.fill("#notes", "New")
    page.click("#to-sessions")
    expect(page.locator("#notes-status")).to_contain_text("Your latest notes are not saved.")
    expect(page.locator("#start")).to_be_hidden()
    page.unroute("**/notes?*")
    expect(page.locator("#notes-status")).to_have_text("")
    page.click("#to-sessions")
    expect(page.locator("#start")).to_be_visible()


def test_a_session_that_has_gone_says_what_to_do(page, server, old):
    open_page(page, server)
    expect(page.locator("#sessions .open")).to_have_count(1)
    (old / f"{OLD}.md").unlink()
    page.click("#sessions .open")
    expect(page.locator("#status")).to_have_text(f"transcripts/{OLD}.md is missing. Put it back, then open the session again.")
    expect(page.locator("#toggle")).to_be_enabled()
    page.route("**/session?*", lambda route: route.abort())
    page.click("#sessions .open")
    expect(page.locator("#status")).to_have_text(re.compile("^Could not open the session, because live.py did not reply."))


def test_the_list_says_when_live_py_does_not_reply(page, server, old):
    page.route("**/sessions", lambda route: route.abort())
    open_page(page, server)
    expect(page.locator("#sessions-problem")).to_have_text(re.compile("^Could not list earlier sessions, because live.py did not reply."))
    page.unroute("**/sessions")
    regain_focus(page)
    expect(page.locator("#sessions .open")).to_have_count(1)
    expect(page.locator("#sessions-problem")).to_have_text("")


def test_a_speaker_can_be_named_on_every_line(page, server, old):
    open_old(page, server)
    voices = page.locator("#voices .voice")
    expect(voices).to_have_text(["You38%", "Speaker 131%", "Speaker 231%"])
    expect(voices.nth(0)).to_be_disabled()
    colours = pill_colours(page)
    voices.nth(2).click()
    page.keyboard.type("Bob")
    page.keyboard.press("Enter")
    expect(page.locator("#transcript .pill")).to_have_text(["Speaker 1", "You", "Bob"])
    expect(voices).to_have_text(["You38%", "Speaker 131%", "Bob31%"])
    assert pill_colours(page) == colours
    saved = (old / f"{OLD}.md").read_text()
    assert saved == OLD_CALL.replace("14:02\n\n", "14:02\n\nSpeakers named in Verbatim: Bob\n\n").replace("Speaker 2:", "Bob:")
    voices.nth(2).click()
    page.keyboard.type("by")
    page.keyboard.press("Escape")
    expect(voices.nth(2)).to_have_text("Bob31%")
    assert (old / f"{OLD}.md").read_text() == saved


def test_a_name_that_cannot_be_used_says_why_and_changes_nothing(page, server, old):
    open_old(page, server)
    page.locator("#voices .voice").nth(1).click()
    page.keyboard.type("You")
    page.keyboard.press("Enter")
    expect(page.locator("#status")).to_have_text('"You" is a label Verbatim uses. Choose another name.')
    expect(page.locator("#voices .voice").nth(1)).to_have_text("Speaker 131%")
    assert (old / f"{OLD}.md").read_text() == OLD_CALL


def test_you_are_drawn_above_the_line_and_everyone_else_below(page, server, old):
    open_old(page, server)
    sides = page.locator("#track canvas").evaluate("""canvas => {
      const pen = canvas.getContext("2d"), middle = Math.floor((canvas.height / 6 - 1) / 2) * 6;
      const colour = n => getComputedStyle(canvas).getPropertyValue(`--pixel-${n}`).trim();
      const has = (top, height, wanted) => {
        const {data} = pen.getImageData(0, top, canvas.width, height);
        for (let i = 0; i < data.length; i += 4) {
          if ("#" + [0, 1, 2].map(k => data[i + k].toString(16).padStart(2, "0")).join("") === wanted) return true;
        }
        return false;
      };
      return [1, 2, 3].map(n => [has(0, middle, colour(n)), has(middle + 6, canvas.height - middle - 6, colour(n))]);
    }""")
    assert sides == [[True, False], [False, True], [False, True]]


def test_a_second_click_on_stop_does_not_press_tidy_up(page, server):
    open_page(page, server)
    start_session(page)
    expect(page.locator("#transcript .word:not(.live)")).to_have_count(4)
    sent = []
    page.on("request", lambda request: sent.append(request.url) if "/tidy" in request.url else None)
    stop = page.locator("#toggle").bounding_box()
    at = (stop["x"] + stop["width"] / 2, stop["y"] + 8)
    page.mouse.click(*at)
    expect(page.locator("#head")).to_be_visible()
    tidy_box = page.locator("#tidy").bounding_box()
    assert tidy_box["y"] < at[1] < tidy_box["y"] + tidy_box["height"]  # so the click would land on it
    page.mouse.click(*at)
    expect(page.locator("#tidy")).to_be_enabled()
    assert sent == []


def test_two_speakers_can_be_named_in_a_row_and_a_half_typed_name_is_not_saved(page, server, old):
    open_old(page, server)
    voices = page.locator("#voices .voice")
    voices.nth(1).click()
    page.keyboard.type("An")
    voices.nth(1).click(delay=100)  # with a box open, this is Speaker 2
    expect(page.locator("#voices input")).to_have_attribute("aria-label", "Name Speaker 2")
    page.keyboard.type("Bob")
    page.keyboard.press("Enter")
    expect(voices).to_have_text(["You38%", "Speaker 131%", "Bob31%"])
    expect(voices.nth(2)).to_be_focused()
    assert (old / f"{OLD}.md").read_text().count("An:") == 0


def test_a_late_reply_to_a_name_leaves_the_next_session_alone(page, server, old):
    other = OLD.replace("2025", "2024")
    (old / f"{other}.md").write_text(OLD_CALL.replace("Is the permit in?", "Another call."))
    open_page(page, server)
    page.click("#sessions .open >> nth=0")
    held = []
    page.route("**/rename?*", lambda route: held.append(route))
    page.locator("#voices .voice").nth(1).click()
    page.keyboard.type("Ana")
    page.keyboard.press("Enter")
    page.click("#to-sessions")
    page.click("#sessions .open >> nth=1")
    expect(page.locator("#transcript")).to_contain_text("Another call.")
    with page.expect_response("**/rename?*"):
        held[0].continue_()
    page.evaluate("new Promise(done => setTimeout(done, 100))")
    expect(page.locator("#transcript")).to_contain_text("Another call.")
    expect(page.locator("#transcript .pill").first).to_have_text("Speaker 1")


def test_a_draft_shown_again_uses_the_names_given_since(page, server, old):
    open_old(page, server)
    page.click("#tidy")
    expect(page.locator("#draft-pane")).to_be_visible()
    page.click("#back")
    page.locator("#voices .voice").nth(1).click()
    page.keyboard.type("Ana")
    page.keyboard.press("Enter")
    expect(page.locator("#transcript .pill").first).to_have_text("Ana")
    page.click("#show-draft")
    expect(page.locator("#draft-pane")).to_be_visible()
    page.click("#back")
    expect(page.locator("#transcript .pill")).to_have_text(["Ana", "You", "Speaker 2"])


def test_a_lost_session_does_not_show_the_last_ones_title(page, server, old):
    open_old(page, server)
    start_session(page)
    page.evaluate("session.ws.close()")
    expect(page.locator("#status")).to_have_text(re.compile("^The connection to live.py was lost."))
    expect(page.locator("#session-title")).to_have_text("")
    expect(page.locator("#session-when")).to_have_text(re.compile("^Me, "))


def test_focus_follows_the_view(page, server, old):
    open_old(page, server)
    expect(page.locator("#session-title")).to_be_focused()
    page.click("#track")  # with no audio there is nothing to play, and it must not fail
    page.click("#to-sessions")
    expect(page.locator("#old-title")).to_be_focused()


def test_saved_answers_show_with_no_model_connected(page, server, old, monkeypatch):
    monkeypatch.setattr(tidy, "has_credentials", lambda: False)
    open_old(page, server)
    expect(page.locator("#items .said")).to_have_text(["Speaker 2.", "Yes, on Monday."])
    expect(page.locator("#ask-area")).to_be_hidden()
    expect(page.locator("#tidy")).to_be_hidden()


NEWER = OLD.replace("-08-", "-09-")


@pytest.fixture
def two(old):
    """Save a second, newer session, with sound that can be played. Returns the folder."""
    (old / f"{NEWER}.md").write_text(OLD_CALL.replace("Is the permit in?", "Another call."))
    for track in ("you", "them"):
        with wave.open(str(old / f"{NEWER}-{track}.wav"), "wb") as sound:
            sound.setparams((1, 2, 16000, 0, "NONE", ""))
            sound.writeframes(bytes(16000 * 2 * 8))
    return old


def names_in(folder):
    return sorted(path.name for path in folder.iterdir())


def open_newer(page, server):
    """Open the page, then the newer of the two sessions."""
    open_page(page, server)
    page.click("#sessions .open >> nth=0")
    expect(page.locator("#session-title")).to_have_text("Another call. I sent it on Monday. I can")
    expect(page.locator("#delete-audio")).to_be_visible()


MOVED_SESSION = "The session is in the Trash. To free the space, empty the Trash."
MOVED_AUDIO = "The audio is in the Trash. To free the space, empty the Trash. The text is still here."
GONE = "The audio for this session is missing from the transcripts folder, so it cannot be played."


def test_a_session_is_deleted_from_the_list_only_after_the_question_is_answered(page, server, two):
    open_page(page, server)
    before = names_in(two)
    page.get_by_role("button", name="Delete session, The water permit, 8 Dec 2025, 14:02").click()
    question = page.get_by_role("dialog", name="Delete this session?")
    expect(question).to_contain_text("The water permit, 8 Dec 2025, 14:02")
    expect(question.get_by_role("button", name="Cancel")).to_be_focused()
    question.get_by_role("button", name="Cancel").click()
    expect(question).to_be_hidden()
    assert (names_in(two), names_in(server.trash)) == (before, [])
    page.get_by_role("button", name="Delete session, The water permit").click()
    question.get_by_role("button", name="Delete session").click()
    expect(page.locator("#status")).to_have_text(MOVED_SESSION)
    expect(page.locator("#sessions .open")).to_have_count(1)
    expect(page.locator("#sessions b")).to_have_text(["Another call. I sent it on Monday. I can"])
    assert names_in(server.trash) == [f"{OLD}-model.md", f"{OLD}-notes.md", f"{OLD}.md"]
    assert names_in(two) == [f"{NEWER}-them.wav", f"{NEWER}-you.wav", f"{NEWER}.md"]


def test_an_open_session_is_deleted_with_the_keyboard(page, server, two):
    open_page(page, server)
    page.click("#sessions .open >> nth=1")
    expect(page.locator("#session-title")).to_have_text("The water permit")
    page.locator("#delete-session").focus()
    page.keyboard.press("Enter")
    expect(page.locator("#delete-cancel")).to_be_focused()
    page.keyboard.press("Escape")
    expect(page.locator("#delete-dialog")).to_be_hidden()
    expect(page.locator("#delete-session")).to_be_focused()
    assert names_in(server.trash) == []
    page.keyboard.press("Enter")
    page.keyboard.press("Tab")
    page.keyboard.press("Enter")
    expect(page.locator("#start")).to_be_visible()
    expect(page.locator("#status")).to_have_text(MOVED_SESSION)
    expect(page.locator("#sessions .open")).to_have_count(1)
    expect(page.locator("#old-title")).to_be_focused()
    assert f"{OLD}.md" in names_in(server.trash)


def test_the_audio_is_deleted_and_the_session_still_opens(page, server, two):
    open_newer(page, server)
    text = page.locator("#transcript").inner_text()
    expect(page.locator("#label")).to_be_visible()
    page.focus("#delete-audio")
    page.keyboard.press("Enter")
    question = page.get_by_role("dialog", name="Delete the audio of this session?")
    expect(question).to_contain_text("Another call. I sent it on Monday. I can, 9 Dec 2025, 14:02")
    expect(question).to_contain_text("Playback and Label speakers will no longer work for this session.")
    question.get_by_role("button", name="Cancel").click()
    assert names_in(server.trash) == []
    page.click("#delete-audio")
    question.get_by_role("button", name="Delete audio").click()
    expect(page.locator("#status")).to_have_text(MOVED_AUDIO)
    without = ("#play", "#player-time", "#speed", "#delete-audio", "#label")
    for control in without:
        expect(page.locator(control)).to_be_hidden()
    assert names_in(server.trash) == [f"{NEWER}-them.wav", f"{NEWER}-you.wav"]
    page.click("#tidy")
    page.click("#back")
    expect(page.locator("#label")).to_be_hidden()
    page.click("#to-sessions")
    page.click("#sessions .open >> nth=0")
    expect(page.locator("#status")).to_have_text(GONE)
    assert page.locator("#transcript").inner_text() == text
    for control in without:
        expect(page.locator(control)).to_be_hidden()


def test_notes_typed_just_before_a_delete_do_not_come_back(page, server, old):
    open_old(page, server)
    held = []
    page.route("**/notes?*", lambda route: held.append(route))
    page.fill("#notes", "Typed just before")
    deleted = []
    page.on("request", lambda request: deleted.append(request.url) if "/delete?" in request.url else None)
    page.click("#delete-session")
    page.click("#delete-yes")
    page.wait_for_timeout(300)
    assert (len(held), deleted) == (1, [])  # the delete waits for the save
    held[0].continue_()
    expect(page.locator("#status")).to_have_text(MOVED_SESSION)
    page.wait_for_timeout(1200)  # longer than the page waits to save again
    assert names_in(old) == []
    assert (server.trash / f"{OLD}-notes.md").read_text() == "Typed just before"


def test_notes_that_could_not_be_saved_do_not_stop_a_delete_or_come_back(page, server, old):
    open_old(page, server)
    page.route("**/notes?*", lambda route: route.abort())
    page.fill("#notes", "Never saved")
    expect(page.locator("#notes-status")).to_contain_text("Your latest notes are not saved.")
    page.click("#delete-session")
    page.click("#delete-yes")
    expect(page.locator("#status")).to_have_text(MOVED_SESSION)
    page.unroute("**/notes?*")
    page.wait_for_timeout(1200)
    assert names_in(old) == []


def test_notes_typed_in_another_tab_after_a_delete_say_so(page, server, old):
    open_old(page, server)
    (old / f"{OLD}-notes.md").unlink()
    page.evaluate("name => fetch(`/delete?name=${name}&what=session`, {method: 'POST'})", OLD)
    page.fill("#notes", "Too late")
    expect(page.locator("#status")).to_have_text(re.compile("^This session is in the Trash, so your notes are not saved."))
    assert names_in(old) == []
    page.click("#to-sessions")
    expect(page.locator("#start")).to_be_visible()


@pytest.mark.parametrize("control", ["#delete-session", "#delete-audio"])
def test_a_refused_delete_says_why_and_can_be_tried_again(page, server, two, control):
    open_newer(page, server)
    server.answers_run.clear()
    ask(page, "Who spoke?")
    page.click(control)
    page.click("#delete-yes")
    expect(page.locator("#status")).to_have_text(
        "Label speakers, Tidy up or an answer is still running for this session. Wait for it to finish, then try again."
    )
    expect(page.locator(control)).to_be_enabled()
    expect(page.locator(control)).to_be_focused()
    page.fill("#notes", "Still here")
    server.answers_run.set()
    expect(newest(page, ".said")).to_contain_text("Another call.")
    expect(page.locator("#session-title")).to_be_visible()
    assert names_in(server.trash) == []
    page.click(control)
    page.click("#delete-yes")
    expect(page.locator("#status")).to_have_text(MOVED_SESSION if control == "#delete-session" else MOVED_AUDIO)


def test_a_file_that_cannot_be_moved_is_named_on_the_page(page, server, old):
    open_page(page, server)
    stuck = old / f"{OLD}-notes.md"
    stuck.chmod(0o444)
    page.click("#sessions .delete")
    page.click("#delete-yes")
    expect(page.locator("#status")).to_have_text(
        f"Could not move transcripts/{stuck.name} to the Trash, so the session is not deleted yet. "
        "Some of its other files are in the Trash already. Check in Finder that the file is not locked, then try again."
    )
    expect(page.locator("#sessions .open")).to_have_count(1)


def test_a_delete_says_so_when_live_py_does_not_reply(page, server, old):
    open_old(page, server)
    page.route("**/delete?*", lambda route: route.abort())
    page.click("#delete-session")
    page.click("#delete-yes")
    expect(page.locator("#status")).to_have_text(
        "Could not check that it was deleted, because live.py did not reply. Check it is running in the terminal, then try again."
    )
    expect(page.locator("#delete-session")).to_be_enabled()
    expect(page.locator("#session-title")).to_have_text("The water permit")


def test_delete_says_so_when_live_py_hangs(page, server, old):
    page.add_init_script("const timeout = AbortSignal.timeout; AbortSignal.timeout = ms => timeout.call(AbortSignal, ms / 100)")
    open_old(page, server)
    page.route("**/delete?*", lambda route: None)
    page.click("#delete-session")
    page.click("#delete-yes")
    expect(page.locator("#status")).to_have_text(re.compile("^Could not check that it was deleted"))


def test_the_top_of_an_open_session_stays_on_one_row_with_the_delete_controls(page, server, two):
    open_newer(page, server)
    middles = """ids => ids.map(id => { const box = $(id).getBoundingClientRect(); return Math.round(box.top + box.height / 2); })"""

    def rows():
        return [
            len(set(page.evaluate(middles, ["to-sessions", "session-title", "edit-title", "session-when"]))),
            len(set(page.evaluate(middles, ["play", "track", "player-time", "speed", "delete-audio"]))),
            page.evaluate("Math.round($('voices-row').getBoundingClientRect().height / $('delete-session').getBoundingClientRect().height)"),
        ]

    assert rows() == [1, 1, 1]
    page.click("#tidy")
    expect(page.locator("#draft-pane")).to_be_visible()
    assert rows() == [1, 1, 1]
    page.click("#back")
    expect(page.locator("#show-draft")).to_be_visible()
    assert rows() == [1, 1, 1]
    assert page.evaluate("document.documentElement.scrollWidth") == 1280


def test_edit_title_sits_beside_the_title_and_a_long_title_leaves_room_for_it(page, server, old):
    open_old(page, server)
    gap = "$('edit-title').getBoundingClientRect().left - $('session-title').getBoundingClientRect().right"
    assert 0 < page.evaluate(gap) < 20
    page.click("#tidy")
    page.click("#back")
    expect(page.locator("#show-draft")).to_have_text("Show tidied notes")
    page.click("#edit-title")
    page.keyboard.type("A long title " * 6)
    page.keyboard.press("Enter")
    expect(page.locator("#session-title")).to_have_text(("A long title " * 6).strip())
    assert 0 < page.evaluate(gap) < 20
    assert page.evaluate("$('session-title').clientWidth") > 200
    assert page.evaluate("document.documentElement.scrollWidth") == 1280


def test_nothing_offers_a_delete_while_a_session_records(page, server, old):
    open_page(page, server)
    start_session(page)
    for control in ("#delete-session", "#delete-audio", "#sessions .delete"):
        expect(page.locator(control)).to_be_hidden()


def test_the_delete_controls_are_off_while_another_job_runs(page, server, two):
    open_newer(page, server)
    server.jobs_run.clear()
    page.click("#label")
    for control in ("#delete-session", "#delete-audio"):
        expect(page.locator(control)).to_be_disabled()
    server.jobs_run.set()
    expect(page.locator("#status")).to_have_text(f"Saved to transcripts/{NEWER}.md")
    for control in ("#delete-session", "#delete-audio"):
        expect(page.locator(control)).to_be_enabled()


def test_a_shortcut_does_nothing_while_the_question_is_open(page, server, old):
    open_page(page, server)
    page.click("#sessions .delete")
    page.keyboard.press("Control+Shift+S")
    page.click("#delete-cancel")
    page.wait_for_timeout(300)
    expect(page.locator("#toggle")).to_have_text("Start")
    expect(page.locator("#band")).to_be_hidden()


def test_notes_that_were_not_saved_are_saved_after_the_audio_is_deleted(page, server, two):
    open_newer(page, server)
    page.route("**/notes?*", lambda route: route.abort())
    page.fill("#notes", "Keep this")
    expect(page.locator("#notes-status")).to_contain_text("Your latest notes are not saved.")
    page.click("#delete-audio")
    page.click("#delete-yes")
    expect(page.locator("#status")).to_have_text(MOVED_AUDIO)
    page.unroute("**/notes?*")
    expect(page.locator("#notes-status")).to_have_text("")
    assert (two / f"{NEWER}-notes.md").read_text() == "Keep this"


def test_audio_the_browser_cannot_play_can_still_be_deleted(page, server, old):
    (old / f"{OLD}-them.wav").write_text("not sound")
    open_old(page, server)
    expect(page.locator("#play")).to_be_hidden()
    page.click("#delete-audio")
    page.click("#delete-yes")
    expect(page.locator("#status")).to_have_text(MOVED_AUDIO)
    expect(page.locator("#delete-audio")).to_be_hidden()
    assert names_in(server.trash) == [f"{OLD}-them.wav"]


def test_a_recording_that_fails_to_start_does_not_offer_to_delete_the_last_session(page, server, two, monkeypatch):
    open_newer(page, server)
    page.click("#to-sessions")

    def full(*args):
        raise OSError("No space left on device")

    stream = live.Stream
    monkeypatch.setattr(live, "Stream", full)
    page.click("#toggle")
    expect(page.locator("#status")).to_have_text(re.compile("^The connection to live.py was lost."))
    expect(page.locator("#head")).to_be_visible()
    for control in ("#delete-session", "#delete-audio", "#edit-title"):
        expect(page.locator(control)).to_be_hidden()
    monkeypatch.setattr(live, "Stream", stream)
    page.click("#to-sessions")
    page.click("#sessions .open >> nth=0")
    expect(page.locator("#delete-session")).to_be_visible()


def test_the_reason_a_delete_failed_is_in_view_from_low_in_a_long_list(page, server, old):
    for second in range(1, 40):
        (old / f"{OLD[:-2]}{second:02}.md").write_text(OLD_CALL)
    (old / f"{OLD}-notes.md").chmod(0o444)
    open_page(page, server)
    page.locator("#sessions .delete").last.click()  # the oldest
    page.click("#delete-yes")
    expect(page.locator("#status")).to_have_text(re.compile("^Could not move"))
    expect(page.locator("#status")).to_be_in_viewport()


def test_a_title_written_after_a_session_shows_on_the_page_and_in_the_list_without_a_reload(page, server, monkeypatch):
    monkeypatch.setattr(sessions, "TITLE_WORDS", 4)
    server.titles_run.clear()
    open_page(page, server)
    finish_session(page)
    title = page.locator("#session-title")
    expect(title).to_have_text(SPOKEN)
    expect(page.locator("#status")).to_have_text(re.compile("^Saved to transcripts/"))
    server.titles_run.set()
    expect(title).to_have_text("Shed Roof Repair")
    server.titles_run.clear()
    start_session(page)
    expect(page.locator("#transcript")).to_contain_text(SPOKEN)
    page.click("#toggle")
    expect(title).to_have_text(SPOKEN)
    page.click("#to-sessions")
    expect(page.locator("#sessions b")).to_have_text([SPOKEN, "Shed Roof Repair"])
    server.titles_run.set()
    expect(page.locator("#sessions b")).to_have_text(["Shed Roof Repair", "Shed Roof Repair"])


def test_a_title_can_be_edited_left_as_it_was_and_taken_away(page, server, old):
    open_old(page, server)
    title, box, edit = (page.locator(f"#{name}") for name in ("session-title", "title-box", "edit-title"))
    when = "Call, 8 Dec 2025, 14:02"
    expect(page.locator("#session-when")).to_have_text(when)
    edit.click()
    expect(box).to_be_focused()
    expect(box).to_have_value("The water permit")
    expect(title).to_be_hidden()
    page.keyboard.type("Half")  # the old title is selected, so this replaces it
    page.keyboard.press("Escape")
    expect(title).to_have_text("The water permit")
    expect(edit).to_be_focused()
    edit.click()
    page.keyboard.type("Half")
    page.click("#notes")
    expect(box).to_have_count(0)
    expect(title).to_have_text("The water permit")
    assert (old / f"{OLD}.md").read_text() == OLD_CALL
    edit.click()
    page.keyboard.type("Pond plans")
    page.keyboard.press("Enter")
    expect(title).to_have_text("Pond plans")
    expect(edit).to_be_focused()
    assert (old / f"{OLD}.md").read_text() == OLD_CALL.replace("14:02\n\n", "14:02\n\nTitle typed in Verbatim: Pond plans\n\n")
    expect(page.locator("#session-when")).to_have_text(when)
    page.click("#to-sessions")
    expect(page.locator("#sessions b")).to_have_text("Pond plans")
    expect(page.locator("#sessions .open .when")).to_have_text(when)
    page.click("#sessions .open")
    expect(title).to_have_text("Pond plans")
    edit.click()
    page.keyboard.press("Backspace")
    page.keyboard.press("Enter")
    expect(title).to_have_text("The water permit")
    assert (old / f"{OLD}.md").read_text() == OLD_CALL


def test_a_title_can_be_typed_while_speakers_are_labelled(page, server):
    name = finish_session_with_an_app(page, server, "call")
    server.jobs_run.clear()
    page.click("#label")
    page.click("#edit-title")
    page.keyboard.type("Pond plans")
    page.keyboard.press("Enter")
    expect(page.locator("#session-title")).to_have_text("Pond plans")
    server.jobs_run.set()
    expect(page.locator("#status")).to_have_text(f"Saved to transcripts/{name}.md")
    expect(page.locator("#session-title")).to_have_text("Pond plans")
    assert "\n\nTitle typed in Verbatim: Pond plans\n\n" in (server.folder / f"{name}.md").read_text()


def test_a_title_that_arrives_while_the_user_types_one_does_not_disturb_it(page, server, monkeypatch):
    monkeypatch.setattr(sessions, "TITLE_WORDS", 4)
    server.titles_run.clear()
    open_page(page, server)
    finish_session(page)
    expect(page.locator("#session-title")).to_have_text(SPOKEN)
    page.click("#edit-title")
    page.keyboard.type("Pond")
    with page.expect_response(lambda response: "/title" in response.url and response.request.method == "POST"):
        server.titles_run.set()
    page.keyboard.type(" plans")
    expect(page.locator("#title-box")).to_have_value("Pond plans")
    page.keyboard.press("Enter")
    expect(page.locator("#session-title")).to_have_text("Pond plans")


def test_the_first_words_can_be_kept_when_a_title_arrives_with_the_box_open(page, server, monkeypatch):
    monkeypatch.setattr(sessions, "TITLE_WORDS", 4)
    server.titles_run.clear()
    open_page(page, server)
    name = finish_session(page)
    expect(page.locator("#session-title")).to_have_text(SPOKEN)
    page.click("#edit-title")
    server.titles_run.set()
    expect(page.locator("#session-title")).to_have_text("Shed Roof Repair")  # behind the box
    page.keyboard.press("Enter")
    expect(page.locator("#session-title")).to_have_text(SPOKEN)
    assert f"\n\nTitle typed in Verbatim: {SPOKEN}\n\n" in (server.folder / f"{name}.md").read_text()


def test_a_title_that_is_not_saved_says_why(page, server, old):
    open_old(page, server)
    (old / f"{OLD}.md").unlink()
    page.click("#edit-title")
    page.keyboard.type("Pond plans")
    page.keyboard.press("Enter")
    expect(page.locator("#status")).to_have_text(f"transcripts/{OLD}.md is missing. Put it back, then try again.")
    expect(page.locator("#session-title")).to_have_text("The water permit")
    page.route("**/title?*", lambda route: route.abort())
    page.click("#edit-title")
    page.keyboard.type("Pond plans")
    page.keyboard.press("Enter")
    expect(page.locator("#status")).to_have_text(re.compile("^Could not save the title, because live.py did not reply."))
    page.unroute("**/title?*")
    (old / f"{OLD}.md").write_text(OLD_CALL)
    page.click("#edit-title")
    page.keyboard.type("Pond plans")
    page.keyboard.press("Enter")
    expect(page.locator("#session-title")).to_have_text("Pond plans")
    expect(page.locator("#status")).to_have_text("")


def test_a_file_with_no_speech_has_no_title_to_edit(page, server, monkeypatch):
    async def nothing(path, speakers, clean=False):
        return []

    monkeypatch.setattr(test_live, "fake_transcribe_file", nothing)
    open_page(page, server)
    choose_file(page)
    page.click("#toggle")
    expect(page.locator("#session-when")).to_have_text(re.compile("^File, "))
    expect(page.locator("#to-sessions")).to_be_enabled()  # the reply has been shown
    expect(page.locator("#edit-title")).to_be_hidden()


def test_sessions_are_grouped_by_date_and_a_group_can_be_folded(page, server):
    server.folder.mkdir()
    for name in ("2025-12-08-140200", "2026-11-30-090000", "2026-12-01-090000", "2026-12-21-090000", "2026-12-22-235900", "2026-12-23-000100"):
        (server.folder / f"{name}.md").write_text(OLD_CALL)
    page.clock.set_fixed_time("2026-12-23T12:00:00")
    open_page(page, server)
    groups = page.locator("#sessions summary")
    expect(groups).to_have_text(["Today1", "Yesterday1", "December 20262", "November 20261", "December 20251"])
    rows = page.locator("#sessions details >> nth=2").locator(".open")
    expect(rows).to_have_count(2)
    groups.nth(2).click()
    expect(rows.first).to_be_hidden()
    page.locator("#sessions .open").first.click()
    expect(page.locator("#head")).to_be_visible()
    page.click("#edit-title")
    page.keyboard.type("Pond plans")
    page.keyboard.press("Enter")
    expect(page.locator("#session-title")).to_have_text("Pond plans")
    page.click("#to-sessions")
    expect(page.locator("#sessions b").first).to_have_text("Pond plans")  # the list was drawn again
    expect(rows.first).to_be_hidden()
    groups.nth(2).press("Enter")
    expect(rows.first).to_be_visible()
    assert strip_colours(page, "#sessions details >> nth=2 >> canvas >> nth=0") == [1, 2, 3]
    page.clock.set_fixed_time("2026-12-24T12:00:00")
    regain_focus(page)
    expect(groups).to_have_text(["Yesterday1", "December 20263", "November 20261", "December 20251"])
