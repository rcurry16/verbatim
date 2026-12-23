"""Tests for tidy.py. They use an answer Gemma gave to tests/test_data/tidy-call.txt, and never call a model."""

import re
from datetime import datetime
from pathlib import Path

import pytest

import tidy
from tidy import Line, Point

DATA = Path(__file__).parent / "test_data"
CALL = (DATA / "tidy-call.txt").read_text()
ROUGH = "room - library. out by 5\nprojector, ask Priya\n\nfood 45\n  Tom??\nparking\n"
LINES = [
    Line(int(number) * 10, speaker, text)
    for number, speaker, text in re.findall(r"^\[(\d+)\] (You|Them): (.*)$", CALL, re.MULTILINE)
]
ANSWER = """\
SUMMARY: The group decided to hold the event on the 20th of March at the library, and you agreed to email the attendees about the change. You also agreed to look into the cost of public liability insurance.

# Venue Booking
- The library's big room is available for community groups and holds forty people. [22]
- The library room is available from 8:30 pm to 5:00 pm. [26]
- The group decided to move the date to the 20th of March to accommodate Tom. [95]
- TODO Them: Ring the library on Wednesday to confirm the 20th of March. [24]

# Equipment Needs
- The library has a projector, but the bulb needs fixing. [44]
- TODO You: Borrow a projector from work and ask Priya about it on Monday. [45]
- TODO You: Bring the adapter for your laptop. [47]

# Catering Order
- The group decided to order food for forty-five people to include helpers. [69]
- TODO Them: Get a quote from the bakery for forty-five by the end of the week. [70]
- TODO Them: Add a question about allergies to the sign-up form tonight. [72]

# Speaker Availability
- Tom is available on the 20th, but his fee is quite high. [90, 92]
- TODO Them: Tell Tom he is on for the event. [116]

# Insurance and Admin
- The library covers the building, but the group needs its own public liability insurance. [117, 118]
- TODO You: Get a price for the public liability insurance this week. [121]
- TODO You: Email the attendees about the new date on Thursday, once the room is confirmed. [115]
"""


def points(answer, lines=LINES):
    return [point for topic in tidy.read_answer(answer, lines).topics for point in topic.points]


def test_a_call_is_sent_as_the_prompt_that_was_tested_with_a_reminder():
    system, user = tidy.build_prompt(LINES, ROUGH)
    assert system == (DATA / "tidy-prompt.txt").read_text().strip()
    assert user == f'{CALL.strip()}\nWrite every promised action as a TODO, such as "- TODO You: ..." or "- TODO Them: ...".'


@pytest.mark.parametrize("rough", ["", " \n\n"])
def test_with_no_notes_the_model_picks_the_topics(rough):
    _, user = tidy.build_prompt(LINES[:1], rough)
    assert user == (
        "Transcript:\n[1] You: Hey, thanks for making time. How was the drive back?\n\n"
        "Write the tidy notes. Choose the topics yourself, in the order they came up.\n"
        'Write every promised action as a TODO, such as "- TODO You: ..." or "- TODO Them: ...".'
    )


def test_context_lines_say_what_the_recording_is_and_are_not_topics():
    notes = "Context: Planning call with Sam\nroom\n  CONTEXT :  Sam runs the library\ncontext:\ncontext matters\n"
    system, user = tidy.build_prompt(LINES[:1], notes)
    assert system == (DATA / "tidy-prompt.txt").read_text().strip()
    assert user == (
        "Transcript:\n[1] You: Hey, thanks for making time. How was the drive back?\n\n"
        "About this recording, from the person who wrote the rough notes:\n"
        "Planning call with Sam\nSam runs the library\n\n"
        "Rough notes:\n1. room\n2. context matters\n\n"
        "Write the tidy notes. Start with 2 topics, one for each rough note, in order. "
        "Then add topics for anything important the rough notes missed.\n"
        'Write every promised action as a TODO, such as "- TODO You: ..." or "- TODO Them: ...".'
    )


def test_with_only_context_the_model_picks_the_topics():
    _, user = tidy.build_prompt(LINES[:1], "Context: Planning call with Sam")
    assert "\n\nAbout this recording, from the person who wrote the rough notes:\nPlanning call with Sam\n\nWrite the tidy notes. Choose the topics yourself" in user
    assert "Rough notes" not in user


def test_a_microphone_session_is_sent_without_names():
    system, user = tidy.build_prompt([Line(0, "", "I will ring Sam.")], "Sam")
    assert user.startswith("Transcript:\n[1] I will ring Sam.\n\nRough notes:\n1. Sam\n\n")
    assert "Start with 1 topic, one for each rough note" in user
    assert user.endswith('such as "- TODO: ...".')
    assert "- TODO: something" in system
    assert not re.search(r"\bYou\b(?! turn)|Them", system + user)


def test_paragraphs_are_split_into_sentences_with_estimated_starts():
    paragraphs = [
        Line(1, "Speaker 1", "Hi, I'm Lana. Call me back? Again, bye."),
        Line(16, "Speaker 1", "Thank you. Bye-bye."),
    ]
    # Each starts where its text starts, between its paragraph's start and the next one's, less a second.
    # The last paragraph has no next one, so its length comes from CHARS_PER_SECOND.
    assert tidy.split_sentences(paragraphs) == [
        Line(1, "Speaker 1", "Hi, I'm Lana.", 0),
        Line(1 + 14 / 40 * 15 - 1, "Speaker 1", "Call me back?", 0),
        Line(1 + 28 / 40 * 15 - 1, "Speaker 1", "Again, bye.", 0),
        Line(16, "Speaker 1", "Thank you.", 1),
        Line(16, "Speaker 1", "Bye-bye.", 1),
    ]


def test_sentences_end_after_closing_quotes_but_not_inside_numbers():
    [paragraph] = [Line(0, "", 'He said "stop." Then he left. It cost 3.5 million? Ring 1-877-9100354! Yes')]
    assert [line.text for line in tidy.split_sentences([paragraph])] == [
        'He said "stop."',
        "Then he left.",
        "It cost 3.5 million?",
        "Ring 1-877-9100354!",
        "Yes",
    ]


def test_a_saved_transcript_is_read_back():
    text = (
        "# Transcript, 7 December 2026, 09:05\n\n[00:00:07] You: Hello: [3] there.\n\n"
        "[01:02:05] Them: Hi.\n\n[01:02:09] No name.\n\n[01:02:10] Speaker 12: From a file.\n"
    )
    assert tidy.read_transcript(text) == [
        Line(7, "You", "Hello: [3] there."),
        Line(3725, "Them", "Hi."),
        Line(3729, "", "No name."),
        Line(3730, "Speaker 12", "From a file."),
    ]


def test_a_file_with_speakers_is_sent_with_their_names():
    system, user = tidy.build_prompt([Line(0, "Speaker 1", "Hi."), Line(4, "Speaker 2", "I will ring Sam.")], "")
    assert user.startswith("Transcript:\n[1] Speaker 1: Hi.\n[2] Speaker 2: I will ring Sam.\n\n")
    assert user.endswith('such as "- TODO Speaker 1: ...".')
    assert system == tidy.SPEAKERS_PROMPT
    assert "- TODO Speaker 1: something that speaker agreed to do. [15]" in system
    assert not re.search(r"\bYou\b(?! turn)|Them", system + user)


def test_a_call_with_labelled_speakers_is_sent_with_you_and_their_numbers():
    lines = [Line(0, "You", "Hi."), Line(4, "Speaker 1", "I will ring Sam."), Line(9, "Speaker 2", "Thanks.")]
    system, user = tidy.build_prompt(lines, "")
    assert user.startswith("Transcript:\n[1] You: Hi.\n[2] Speaker 1: I will ring Sam.\n[3] Speaker 2: Thanks.\n\n")
    assert user.endswith('such as "- TODO You: ..." or "- TODO Speaker 1: ...".')
    assert system == tidy.LABELLED_CALL_PROMPT
    assert system.startswith("You turn a call transcript into tidy notes.")
    assert '"You" wrote the rough notes. The other people are numbered, such as "Speaker 1".' in system
    assert '- TODO You: something the speaker "You" agreed to do. [15]' in system
    assert '- TODO Speaker 1: something the speaker "Speaker 1" agreed to do. [18]' in system
    assert "Them" not in system + user


def test_jobs_from_a_labelled_call_are_checked_against_you_and_the_speakers():
    lines = [Line(0, "You", "I will book it."), Line(4, "Speaker 2", "I will ring Sam.")]
    answer = "SUMMARY: Fine.\n# Sam\n- TODO You: Book it. [1]\n- TODO Speaker 2: Ring Sam. [2]\n- TODO Speaker 1: Ring Sam. [2]"
    assert points(answer, lines) == [
        Point("Book it.", 0, True, "You", ""),
        Point("Ring Sam.", 1, True, "Speaker 2", ""),
        Point("Ring Sam.", 1, True, "Speaker 1", "Check who"),
    ]


def test_jobs_from_a_file_with_speakers_are_checked_against_the_speaker():
    lines = [Line(0, "Speaker 1", "Hi."), Line(4, "Speaker 2", "I will ring Sam.")]
    answer = "SUMMARY: Fine.\n# Sam\n- TODO Speaker 2: Ring Sam. [2]\n- TODO Speaker 1: Ring Sam. [2]\n- TODO: Pay. [2]"
    assert points(answer, lines) == [
        Point("Ring Sam.", 1, True, "Speaker 2", ""),
        Point("Ring Sam.", 1, True, "Speaker 1", "Check who"),
        Point("Pay.", 1, True, "", "Check who"),
    ]


def test_a_real_answer_keeps_its_summary_topics_and_jobs():
    draft = tidy.read_answer(ANSWER, LINES)
    assert draft.summary.startswith("The group decided to hold the event on the 20th of March")
    assert [(topic.title, len(topic.points)) for topic in draft.topics] == [
        ("Venue Booking", 4),
        ("Equipment Needs", 3),
        ("Catering Order", 3),
        ("Speaker Availability", 2),
        ("Insurance and Admin", 3),
    ]
    jobs = [point for topic in draft.topics for point in topic.points if point.job]
    assert [(job.who, job.line, job.mark) for job in jobs] == [
        ("Them", 23, ""),
        ("You", 44, ""),
        ("You", 46, ""),
        ("Them", 69, ""),
        ("Them", 71, ""),
        ("Them", 115, ""),
        ("You", 120, ""),
        ("You", 114, ""),
    ]
    assert jobs[2].text == "Bring the adapter for your laptop."


@pytest.mark.parametrize(
    ("answer", "point"),
    [
        ("- Tom is free. [90, 92]", Point("Tom is free.", 89, False, "", "")),
        ("- Tom is free [90] [92].", Point("Tom is free.", 89, False, "", "")),
        ("- Tom is free. [999, 92]", Point("Tom is free.", 91, False, "", "")),
        ("- Tom is free. [0]", Point("Tom is free.", None, False, "", "No source")),
        ("- Tom is free. [141]", Point("Tom is free.", None, False, "", "No source")),
        ("- Not discussed.", Point("Not discussed.", None, False, "", "No source")),
        ("- TODO Them: Ring the library. [23]", Point("Ring the library.", 22, True, "Them", "Check who")),
        ("- TODO Them: Ring the library.", Point("Ring the library.", None, True, "Them", "No source")),
        ("- TODO Tom: Ring the library. [24]", Point("Tom: Ring the library.", 23, True, "", "Check who")),
        ("- TODO You and Them: Ring. [24]", Point("You and Them: Ring.", 23, True, "", "Check who")),
        ("- TODO ring Sam at 10:30. [24]", Point("ring Sam at 10:30.", 23, True, "", "Check who")),
        ("- TODO You: ring Sam at 10:30. [23]", Point("ring Sam at 10:30.", 22, True, "You", "")),
        ("* **TODO You:** Ring the library. [23]", Point("Ring the library.", 22, True, "You", "")),
        ("Ring the library. [23]", Point("Ring the library.", 22, False, "", "")),
    ],
)
def test_each_point_is_checked_against_the_line_it_links_to(answer, point):
    assert points(f"SUMMARY: Fine.\n# Topic\n{answer}") == [point]


def test_jobs_from_a_microphone_session_have_no_names():
    answer = "SUMMARY: Fine.\n# Sam\n- TODO You: Ring Sam. [1]\n- TODO: Pay Sam. [1]"
    assert points(answer, [Line(0, "", "I will ring and pay Sam.")]) == [
        Point("Ring Sam.", 0, True, "", ""),
        Point("Pay Sam.", 0, True, "", ""),
    ]


def test_a_summary_written_last_is_kept():
    draft = tidy.read_answer("# Sam\n- Sam rang. [1]\nSUMMARY: A short call.", LINES)
    assert (draft.summary, len(draft.topics[0].points)) == ("A short call.", 1)


def test_a_summary_under_a_topic_is_left_out():
    draft = tidy.read_answer("SUMMARY: Fine.\n# Sam\n- Sam rang. [1]\nSUMMARY: A call.\n- SUMMARY: Again.\n# Room\n- It is free. [2]", LINES)
    assert draft.summary == "Fine."
    assert [(topic.title, [point.text for point in topic.points]) for topic in draft.topics] == [
        ("Sam", ["Sam rang."]),
        ("Room", ["It is free."]),
    ]


@pytest.mark.parametrize("answer", ["", "SUMMARY: Nothing happened.", "I can't help with that.", "# Topic"])
def test_an_answer_with_no_points_is_refused(answer):
    with pytest.raises(tidy.TidyError, match="came back empty"):
        tidy.read_answer(answer, LINES)


def test_the_draft_is_saved_as_markdown():
    answer = (
        "SUMMARY: The room is booked.\n# Room\n- It is free. [22]\n- TODO Them: Ring the library. [23]\n"
        "# Kit\n- TODO You: Bring the adapter. [47]\n- Not discussed."
    )
    draft = tidy.read_answer(answer, LINES)
    assert tidy.format_draft(draft, LINES, datetime(2026, 12, 7, 9, 5), "Gemma") == (
        "# 7 December 2026, 09:05\n\n"
        "Draft by Gemma. Check it against the transcript.\n\n"
        "The room is booked.\n\n"
        "## Room\n\n- It is free. [00:03:40]\n- [ ] Them: Ring the library. [00:03:50] (Check who)\n\n"
        "## Kit\n\n- [ ] You: Bring the adapter. [00:07:50]\n- Not discussed. (No source)\n"
    )


def test_a_job_with_no_name_is_still_a_tick_box():
    lines = [Line(5, "", "I will ring Sam.")]
    draft = tidy.read_answer("SUMMARY: Fine.\n# Sam\n- TODO: Ring Sam. [1]", lines)
    assert "\n- [ ] Ring Sam. [00:00:05]\n" in tidy.format_draft(draft, lines, datetime(2026, 12, 7, 9, 5), "Gemma")


@pytest.mark.parametrize(
    ("env", "signed_in", "found"),
    [
        ({}, False, False),
        ({"ANTHROPIC_API_KEY": ""}, False, False),
        ({"ANTHROPIC_API_KEY": "sk-ant-test"}, False, True),
        ({"ANTHROPIC_AUTH_TOKEN": "token"}, False, True),
        ({}, True, True),
    ],
)
def test_claude_is_set_up_with_a_key_or_a_sign_in(tmp_path, monkeypatch, env, signed_in, found):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("HOME", str(tmp_path))
    if signed_in:
        (tmp_path / ".config" / "anthropic").mkdir(parents=True)
    assert tidy.has_credentials() is found


@pytest.mark.parametrize(("setting", "model"), [(None, "claude-opus-5-5"), ("", "claude-opus-5-5"), ("claude-test", "claude-test")])
def test_the_claude_model_is_the_one_set_or_opus(monkeypatch, setting, model):
    monkeypatch.delenv("TRANSCRIBE_CLAUDE_MODEL", raising=False)
    if setting is not None:
        monkeypatch.setenv("TRANSCRIBE_CLAUDE_MODEL", setting)
    assert tidy.claude_model() == model


LOCAL = "a model server on this Mac"


@pytest.mark.parametrize(
    ("address", "name", "claude", "chosen"),
    [
        (None, None, False, None),
        ("", "", True, ("claude-opus-5-5", "claude.py", "Anthropic")),
        ("http://localhost:8000/v1", "small", True, ("small", "model_server.py", LOCAL)),
        ("http://127.0.0.1:1234/v1", "small", False, ("small", "model_server.py", LOCAL)),
        ("http://[::1]:1234/v1", "small", False, ("small", "model_server.py", LOCAL)),
        ("https://api.example.com/v1", "big", False, ("big", "model_server.py", "api.example.com")),
        ("http://localhost.example.com/v1", "big", False, ("big", "model_server.py", "localhost.example.com")),
        # Part of a model server is set. Claude is never used instead
        ("http://localhost:8000/v1", None, True, None),
        (None, "small", True, None),
        ("localhost:8000/v1", "small", True, None),
        ("file:///etc/hosts", "small", True, None),
        ("http://[::1/v1", "small", True, None),
    ],
)
def test_the_connected_model_is_the_server_named_or_claude_and_never_a_guess(monkeypatch, address, name, claude, chosen):
    monkeypatch.delenv("TRANSCRIBE_CLAUDE_MODEL", raising=False)
    for setting, value in (("TRANSCRIBE_MODEL_URL", address), ("TRANSCRIBE_MODEL", name)):
        monkeypatch.delenv(setting, raising=False)
        if value is not None:
            monkeypatch.setenv(setting, value)
    monkeypatch.delenv("TRANSCRIBE_MODEL_KEY", raising=False)
    monkeypatch.setattr(tidy, "has_credentials", lambda: claude)
    assert tidy.chosen_model() == (chosen and tidy.Model(*chosen))


def test_a_server_key_alone_does_not_connect_claude(monkeypatch):
    for setting in ("TRANSCRIBE_MODEL_URL", "TRANSCRIBE_MODEL"):
        monkeypatch.delenv(setting, raising=False)
    monkeypatch.setenv("TRANSCRIBE_MODEL_KEY", "secret")
    monkeypatch.setattr(tidy, "has_credentials", lambda: True)
    assert tidy.chosen_model() is None


def test_a_wrong_language_names_the_code_the_codes_that_work_and_the_setting():
    # The model's own words, from transformers at the commit live.py pins
    problem = "Unsupported language: 'zz'. Supported languages: ar, de, el, en, vi, zh, or None to detect the language."
    assert tidy.language_error("zz", problem, "Change TRANSCRIBE_LANGUAGE in .env.") == (
        'The model does not know the language code "zz". The codes that work are: ar, de, el, en, vi, zh. '
        "Change TRANSCRIBE_LANGUAGE in .env."
    )


def test_a_wrong_language_shows_the_models_words_if_they_list_no_codes():
    assert tidy.language_error("zz", "No such language.", "Change --language.") == (
        'The model does not know the language code "zz". The model said: No such language. Change --language.'
    )


def test_named_speakers_are_read_and_a_colon_in_the_text_is_not_a_name():
    text = "# T\n\nSpeakers named in Verbatim: Dana, J.R.\n\n[00:00:01] Dana: Hello.\n\n[00:00:02] J.R.: Hi.\n\n[00:00:03] Note: buy milk.\n"
    assert [(line.speaker, line.text) for line in tidy.read_transcript(text)] == [("Dana", "Hello."), ("J.R.", "Hi."), ("", "Note: buy milk.")]


def test_the_model_is_told_the_speakers_names_and_a_job_can_be_theirs():
    lines = [tidy.Line(0, "You", "Can you ring?"), tidy.Line(3, "Dana", "I will.")]
    system, user = tidy.build_prompt(lines, "")
    assert 'The other people are named, such as "Dana".' in system
    assert "Speaker 1" not in system + user
    assert '"- TODO You: ..." or "- TODO Dana: ..."' in user
    assert tidy.read_point("TODO Dana: ring them. [2]", lines) == tidy.Point("ring them.", 1, True, "Dana", "")


def test_a_saved_draft_reads_back_as_it_was_written():
    lines = [tidy.Line(0, "You", "One."), tidy.Line(4, "Dana", "Two."), tidy.Line(9, "Dana", "Three.")]
    draft = tidy.Draft(
        "It went well.",
        [
            tidy.Topic("Beds", [tidy.Point("They are built.", 0, False, "", ""), tidy.Point("Ring them.", 1, True, "Dana", "Check who")]),
            tidy.Topic("Water", [tidy.Point("Not discussed.", None, False, "", "No source"), tidy.Point("Wait: see.", 2, True, "", "")]),
        ],
    )
    markdown = tidy.format_draft(draft, lines, datetime(2026, 12, 7, 20, 53), "Qwen3.5")
    assert tidy.read_draft(markdown, lines) == (draft, "Qwen3.5")
    assert tidy.read_draft("", lines) is None


def test_a_name_in_a_point_that_is_not_a_job_stays_in_the_text():
    lines = [tidy.Line(0, "Maya", "Tuesday is best.")]
    draft = tidy.Draft("", [tidy.Topic("Day", [tidy.Point("Maya: prefers Tuesday.", 0, False, "", "")])])
    assert tidy.read_draft(tidy.format_draft(draft, lines, datetime(2026, 12, 7), "M"), lines) == (draft, "M")


HEADING = "# Transcript, 7 December 2026, 09:05"
SAID = "[00:00:01] You: Um, if I go back and I start this again now.\n"
FILE_HEADING = "# Transcript of standup.m4a, 7 December 2026, 09:05"
TYPED, WRITTEN = "Title typed in Verbatim: Garden plans", "Title written by this Mac: Shed Roof Repair"


@pytest.mark.parametrize(
    ("blocks", "notes", "title"),
    [
        ([FILE_HEADING, WRITTEN, TYPED, SAID], "Context: call with Sam", "Garden plans"),
        ([FILE_HEADING, WRITTEN, SAID], "Context: call with Sam", "Call with Sam"),
        ([FILE_HEADING, WRITTEN, SAID], "Buy nails", "standup.m4a"),
        ([HEADING, WRITTEN, SAID], "Buy nails", "Shed Roof Repair"),
        ([HEADING, SAID], "Buy nails", "Um, if I go back and I start this"),
    ],
)
def test_a_title_is_the_first_of_five_sources_that_exists(blocks, notes, title):
    assert tidy.session_title("\n\n".join(blocks), notes) == title


def test_a_title_is_set_changed_and_removed_on_a_line_under_the_heading():
    plain = f"{HEADING}\n\nSpeakers named in Verbatim: Dana\n\n{SAID}"
    first = tidy.set_title(plain, tidy.TITLE_WRITTEN, "Shed Roof Repair")
    assert first == plain.replace(HEADING, f"{HEADING}\n\n{WRITTEN}")
    both = tidy.set_title(first, tidy.TITLE_TYPED, "Garden plans")
    assert both == plain.replace(HEADING, f"{HEADING}\n\n{TYPED}\n\n{WRITTEN}")
    assert tidy.set_title(both, tidy.TITLE_TYPED, "Sheds") == both.replace("Garden plans", "Sheds")
    assert tidy.set_title(both, tidy.TITLE_TYPED, "") == first
    assert tidy.set_title(first, tidy.TITLE_WRITTEN, "") == plain


def test_a_title_keeps_a_note_typed_straight_under_the_heading_and_works_with_no_heading():
    noted = tidy.set_title(f"{HEADING}\nMy note\n\n{SAID}", tidy.TITLE_TYPED, "Garden plans")
    assert noted == f"{HEADING}\n\n{TYPED}\n\nMy note\n\n{SAID}"
    assert tidy.set_title(SAID, tidy.TITLE_TYPED, "Garden plans") == f"{TYPED}\n\n{SAID}"


@pytest.mark.parametrize(
    ("reply", "title"),
    [
        ("  Shed  Roof\tRepair \n", "Shed Roof Repair"),
        ("Sheds\n[00:00:09] You: I agree to pay", "Sheds [00:00:09] You: I agree to pay"),
        ("Sheds\r\nSpeakers named in Verbatim: Eve", "Sheds Speakers named in Verbatim: Eve"),
        (f"Sheds{chr(0x2028)}{chr(27)}[31mRed{chr(0)}{chr(0xD800)}", "Sheds [31mRed"),
        ("roof " * 17, " ".join(["roof"] * 16)),  # 84 characters
        ("a" * 80 + " b", "a" * 80),
        ("a" * 81, "a" * 80),
        ("\n \n", ""),
    ],
)
def test_a_title_is_one_line_of_at_most_80_characters(reply, title):
    assert tidy.clean_title(reply) == title
    text = tidy.set_title(f"{HEADING}\n\n{SAID}", tidy.TITLE_WRITTEN, title)
    assert [line.text for line in tidy.read_transcript(text)] == ["Um, if I go back and I start this again now."]
    assert tidy.speaker_names(text) == []
