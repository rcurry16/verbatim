"""Tests for sessions.py and mcp_server.py, on invented sessions."""

import asyncio
import csv
import sys

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

import mcp_server
import sessions
import tidy
from sessions import SearchError

FENCE, TALK, ALONE = "2026-12-07-205300", "2026-12-10-090000", "2026-11-02-081500"
LATE = "2026-10-01-120000"  # nobody speaks in its first minute. Only some tests save it


def transcript(*paragraphs, heading="# Transcript, 7 December 2026, 20:53"):
    """Return a saved transcript with a paragraph every ten seconds."""
    return "\n\n".join([heading, *(f"{tidy.format_clock(at * 10)} {text}" for at, text in enumerate(paragraphs))]) + "\n"


@pytest.fixture
def folder(tmp_path):
    """Return a folder with a call, a file and a voice note, and files that are not sessions."""
    folder = tmp_path / "transcripts"
    folder.mkdir()
    (folder / f"{FENCE}.md").write_text(
        transcript(
            "You: How was the drive?",
            "Them: Long, with roadworks.",
            "You: And the fence?",
            "Them: It came down. Replacing it costs four hundred pounds.",
            "You: That is a lot.",
            "Them: The leeks were flattened.",
            "You: Poor leeks.",
            "Them: Anyway.",
        )
    )
    (folder / f"{FENCE}-notes.md").write_text("Context: Call with Sam\nAsk about the greenhouse\n")
    (folder / f"{FENCE}-tidy.md").write_text("# 7 December 2026, 20:53\n\nDraft by M.\n\n- Sam: the zebra crossing\n")
    (folder / f"{FENCE}-model.md").write_text("The model said zebra")
    (folder / f"{TALK}.md").write_text(
        transcript("Speaker 1: Prices rose, and the café shut.", "Speaker 2: Which prices?", heading="# Transcript of talk.m4a, 10 December 2026, 09:00")
    )
    (folder / f"{ALONE}.md").write_text(transcript("A thought about beds and seeds."))
    (folder / f"{ALONE}-you.wav").write_text("")
    (folder / "reading list.md").write_text("[00:00:00] fence")
    return folder


def test_sessions_are_listed_newest_first(folder):
    result = sessions.list_sessions(folder)
    assert result.text.splitlines() == [
        sessions.QUOTED,
        "",
        f"{TALK} | 10 December 2026, 09:00 | talk.m4a | file | under a minute | Speaker 1, Speaker 2",
        f"{FENCE} | 7 December 2026, 20:53 | Call with Sam | call | about 1 min | You, Them",
        f"{ALONE} | 2 November 2026, 08:15 | A thought about beds and seeds. | me | under a minute",
    ]
    assert (result.count, result.cut) == (3, False)


@pytest.mark.parametrize(
    ("filters", "names"),
    [
        ({"after": "2026-12-07"}, [TALK, FENCE]),
        ({"before": "2026-12-07"}, [FENCE, ALONE]),
        ({"after": "2026-12-07", "before": "2026-12-07"}, [FENCE]),
        ({"speaker": " speaker 2"}, [TALK]),
        ({"speaker": "Dana"}, []),
        ({"limit": 1}, [TALK]),
        ({"limit": 0}, [TALK]),
    ],
)
def test_the_list_can_be_filtered(folder, filters, names):
    result = sessions.list_sessions(folder, **filters)
    assert [line[:17] for line in result.text.splitlines() if line.startswith("2026")] == names
    assert result.count == len(names)
    assert result.cut is ("limit" in filters)
    assert ("2 older not shown" in result.text) is result.cut


def test_a_match_comes_with_what_was_said_either_side(folder):
    result = sessions.search(folder, "fence cost")
    assert result.text.split("\n\n")[1] == (
        f"## {FENCE} | 7 December 2026, 20:53 | Call with Sam\n"
        "[00:00:10] Them: Long, with roadworks.\n"
        "> [00:00:20] You: And the fence?\n"
        "> [00:00:30] Them: It came down. Replacing it costs four hundred pounds.\n"
        "[00:00:40] You: That is a lot."
    )
    assert (result.count, result.cut) == (2, False)


def test_a_gap_between_two_matches_in_a_session_shows(folder):
    text = sessions.search(folder, "drive anyway").text
    assert "[00:00:10] Them: Long, with roadworks.\n...\n[00:01:00] You: Poor leeks.\n> [00:01:10] Them: Anyway." in text


@pytest.mark.parametrize(
    ("query", "name"),
    [
        ("price", TALK),  # another ending
        ("CAFE", TALK),  # no accent, and capitals
        ("fence's", FENCE),
        ('replace" OR (NOT *', FENCE),  # read as words, not as search syntax
        ("greenhouse", FENCE),  # only in the notes
    ],
)
def test_words_are_found_however_they_are_written(folder, query, name):
    assert f"## {name}" in sessions.search(folder, query).text


def test_a_match_in_the_notes_says_they_are_the_users(folder):
    assert "\nThe user's notes: Context: Call with Sam\nAsk about the greenhouse" in sessions.search(folder, "greenhouse").text


def test_a_draft_a_model_wrote_is_not_searched(folder):
    result = sessions.search(folder, "zebra")
    assert (result.text, result.count) == ("Nothing matched. Try other words for the same thing, or fewer filters.", 0)


def test_part_of_a_sentence_with_no_spaces_is_found(folder):
    (folder / f"{ALONE}.md").write_text(transcript("来月から価格を上げます。"))
    assert "> [00:00:00] 来月から価格を上げます。" in sessions.search(folder, "価格").text
    assert sessions.search(folder, "格価").count == 0


def test_a_single_letter_or_digit_only_matches_beside_a_longer_word(folder):
    (folder / f"{ALONE}.md").write_text(transcript("Pikmin came out.", "It cost $2.", "See section 3.2.", "Pikmin 2 came out."))
    result = sessions.search(folder, "Pikmin 2")
    assert [line for line in result.text.splitlines() if line.startswith("> ")] == [
        "> [00:00:00] Pikmin came out.",
        "> [00:00:30] Pikmin 2 came out.",
    ]
    assert result.count == 2
    assert "> [00:00:30] Pikmin 2 came out." in sessions.search(folder, "Pikmin 2", limit=1).text  # it still helps the order
    assert sessions.search(folder, "2").count == 3  # with no longer word, it is all there is to look for


def test_a_single_japanese_or_chinese_character_matches_on_its_own(folder):
    (folder / f"{ALONE}.md").write_text(transcript("猫がいます。"))
    assert "> [00:00:00] 猫がいます。" in sessions.search(folder, "猫 zebra").text


def test_a_long_paragraph_is_cut_around_the_longer_word(folder):
    (folder / f"{ALONE}.md").write_text(transcript(f"It cost $2. {'filler ' * 400}Pikmin came out."))
    assert "Pikmin came out." in sessions.search(folder, "Pikmin 2").text


def test_a_search_can_be_limited_to_dates_and_a_speaker(folder):
    assert sessions.search(folder, "fence", after="2026-12-08").count == 0
    assert sessions.search(folder, "leeks").count == 2
    result = sessions.search(folder, "leeks", speaker="them")
    assert result.count == 1
    assert "> [00:00:50] Them: The leeks were flattened.\n[00:01:00] You: Poor leeks." in result.text
    assert sessions.search(folder, "greenhouse", speaker="You").count == 0  # notes have no speaker


def test_a_search_says_when_there_is_more(folder):
    result = sessions.search(folder, "leeks", limit=1)
    assert (result.count, result.cut) == (1, True)
    assert "There are more matches." in result.text


def test_a_search_stays_within_its_size(folder):
    long = "filler " * 400
    (folder / f"{ALONE}.md").write_text(transcript(*(f"{long}needle {long}" for _ in range(30))))
    result = sessions.search(folder, "needles", limit=30)
    assert len(result.text) < sessions.SEARCH_MAX + 500
    assert result.cut is True
    shown = [line for line in result.text.splitlines() if line.startswith("> ")]
    assert len(shown) >= result.count > 1
    assert all("needle" in line and "… " in line and line.endswith(" …") for line in shown)


def test_names_given_on_the_page_are_used_at_once(folder):
    path = folder / f"{FENCE}.md"
    assert sessions.search(folder, "fence", speaker="Sam").count == 0
    path.write_text(path.read_text().replace("Them:", "Sam:").replace("\n\n", "\n\nSpeakers named in Verbatim: Sam\n\n", 1))
    assert "> [00:00:30] Sam: It came down." in sessions.search(folder, "replacing", speaker="sam").text
    path.unlink()
    assert sessions.search(folder, "replacing").count == 0


def test_a_session_that_still_records_is_left_out(folder):
    (folder / f"{FENCE}{sessions.RECORDING}").touch()
    assert FENCE not in sessions.list_sessions(folder).text
    assert sessions.search(folder, "fence").count == 0
    for read in (sessions.read, sessions.read_notes):
        with pytest.raises(SearchError, match="still recording"):
            read(folder, FENCE)


def test_a_transcript_is_read_whole_or_in_part(folder):
    result = sessions.read(folder, FENCE)
    assert result.text.startswith(f"{sessions.QUOTED}\n\n## {FENCE} | 7 December 2026, 20:53 | Call with Sam\ncall | about 1 min | You, Them\n\n[00:00:00] You: How")
    assert result.text.endswith("[00:01:10] Them: Anyway.")
    # Someone is part way through a paragraph at 25 seconds, so it is included
    part = sessions.read(folder, FENCE, "0:25", "[00:00:45]").text.splitlines()[5:]
    assert [line[:10] for line in part] == ["[00:00:20]", "[00:00:30]", "[00:00:40]"]


def test_a_long_transcript_can_be_read_in_parts_with_nothing_lost(folder):
    said = [f"{number} {'word ' * 100}".strip() for number in range(100)]
    (folder / f"{ALONE}.md").write_text(transcript(*said))
    start, heard, parts = "", [], 0
    while True:
        result = sessions.read(folder, ALONE, start)
        assert len(result.text) < sessions.READ_MAX + 500
        heard += [line.split("] ", 1)[1] for line in result.text.splitlines() if line.startswith("[")]
        parts += 1
        if not result.cut:
            break
        start = result.text.rsplit('"', 2)[1]
    assert heard == said
    assert parts == 3


def test_notes_are_kept_apart_from_the_draft(folder):
    text = sessions.read_notes(folder, FENCE).text
    assert "### The user's own notes\n\nContext: Call with Sam\nAsk about the greenhouse\n\n### Draft written by a model, which can be wrong\n\n# 7 Dec" in text
    assert sessions.read_notes(folder, TALK) == sessions.Result("That session has no notes and no draft. Use read_transcript to see what was said.", 0)
    (folder / f"{FENCE}-notes.md").write_text("x" * 50_000)
    long = sessions.read_notes(folder, FENCE)
    assert (long.cut, len(long.text) < sessions.READ_MAX) == (True, True)
    assert f"The whole text is in transcripts/, in the files whose names start with {FENCE}." in long.text


@pytest.mark.parametrize("name", ["", "../secret", f"../transcripts/{FENCE}", f"{FENCE}-notes", f"{FENCE}\n", "reading list"])
def test_only_the_name_of_a_session_is_accepted(folder, name):
    for read in (sessions.read, sessions.read_notes):
        with pytest.raises(SearchError, match="Use one from list_sessions"):
            read(folder, name)


@pytest.mark.parametrize(
    ("ask", "problem"),
    [
        (lambda folder: sessions.search(folder, " ?! "), "at least one word"),
        (lambda folder: sessions.search(folder, "fence", after="last week"), "YYYY-MM-DD"),
        (lambda folder: sessions.list_sessions(folder, before="2026-13-01"), "YYYY-MM-DD"),
        (lambda folder: sessions.list_sessions(folder, before="20261201"), "YYYY-MM-DD"),
        (lambda folder: sessions.read(folder, FENCE, "ten"), "HH:MM:SS"),
        (lambda folder: sessions.read(folder, FENCE, "0:30", "0:10"), "end is before the start"),
        (lambda folder: sessions.read(folder, LATE, "0:05", "0:20"), "Nothing was said then"),
        (lambda folder: sessions.read(folder, "2020-01-01-000000"), "no session with that name"),
    ],
)
def test_a_request_that_cannot_be_met_says_what_to_do(folder, ask, problem):
    (folder / f"{LATE}.md").write_text("# Transcript, 1 October 2026, 12:00\n\n[00:01:00] Hello.\n")
    with pytest.raises(SearchError, match=problem):
        ask(folder)


def test_a_missing_folder_is_no_sessions(tmp_path):
    assert sessions.list_sessions(tmp_path / "gone").count == 0
    assert sessions.search(tmp_path / "gone", "fence").count == 0
    mcp_server.log_call(tmp_path / "gone", "search_transcripts", sessions.Result("", 0), 0)
    assert not (tmp_path / "gone").exists()


def test_the_real_server_answers_each_tool_and_logs_no_words(folder):
    """Start the server as Claude does, and call it over stdio."""

    async def talk():
        command = StdioServerParameters(command=sys.executable, args=[mcp_server.__file__, str(folder)])
        async with stdio_client(command) as (read, write), ClientSession(read, write) as client:
            await client.initialize()
            tools = (await client.list_tools()).tools
            calls = [
                await client.call_tool(name, arguments)
                for name, arguments in (
                    ("list_sessions", {}),
                    ("search_transcripts", {"query": "fence", "limit": 1}),
                    ("read_transcript", {"session": FENCE, "start": "00:00:30"}),
                    ("read_notes", {"session": FENCE}),
                    ("read_transcript", {"session": "../secret"}),
                )
            ]
            return tools, calls

    before = {path.name: path.read_bytes() for path in folder.iterdir()}
    tools, calls = asyncio.run(asyncio.wait_for(talk(), 30))
    assert [tool.name for tool in tools] == ["list_sessions", "search_transcripts", "read_transcript", "read_notes"]
    assert all(tool.description and tool.annotations.read_only_hint for tool in tools)
    assert [call.is_error for call in calls] == [False, False, False, False, True]
    assert all(call.structured_content is None for call in calls)  # a second copy would use twice the tokens
    texts = [call.content[0].text for call in calls]
    assert "Use one from list_sessions" in texts[4]

    log = folder / mcp_server.LOG_NAME
    rows = list(csv.DictReader(log.open()))
    assert [(row["Tool"], row["Results"], row["Characters"], row["Cut short"]) for row in rows] == [
        ("list_sessions", "3", str(len(texts[0])), "no"),
        ("search_transcripts", "1", str(len(texts[1])), "no"),
        ("read_transcript", "1", str(len(texts[2])), "no"),
        ("read_notes", "1", str(len(texts[3])), "no"),
    ]
    assert "fence" not in log.read_text()
    log.unlink()
    assert {path.name: path.read_bytes() for path in folder.iterdir()} == before
FIFTY = "You: " + "word " * 49 + "word"


def test_a_title_is_needed_from_50_words(folder):
    (folder / f"{LATE}.md").write_text(transcript(FIFTY))
    assert sessions.needs_title(folder, LATE) is True
    (folder / f"{LATE}.md").write_text(transcript(FIFTY.removesuffix(" word")))
    assert sessions.needs_title(folder, LATE) is False


def test_japanese_words_are_counted_with_no_spaces_between_them(folder):
    (folder / f"{LATE}.md").write_text(transcript("You: " + "庭" * 50))
    assert sessions.needs_title(folder, LATE) is True


@pytest.mark.parametrize(
    ("heading", "ending", "saved"),
    [
        ("# Transcript, 1 October 2026, 12:00\n\nTitle typed in Verbatim: Sheds", "-notes.md", "Buy nails"),
        ("# Transcript, 1 October 2026, 12:00\n\nTitle written by this Mac: Sheds", "-notes.md", "Buy nails"),
        ("# Transcript, 1 October 2026, 12:00", "-notes.md", "Buy nails\nContext: a shed"),
        ("# Transcript of shed.m4a, 1 October 2026, 12:00", "-notes.md", "Buy nails"),
        ("# My own heading", "-file.m4a", ""),
    ],
)
def test_no_title_is_needed_for_a_file_or_a_session_that_has_one(folder, heading, ending, saved):
    (folder / f"{LATE}.md").write_text(transcript(FIFTY, heading=heading))
    (folder / f"{LATE}{ending}").write_text(saved)
    assert sessions.needs_title(folder, LATE) is False


def test_a_session_that_has_gone_needs_no_title(folder):
    assert sessions.needs_title(folder, LATE) is False


def test_the_model_reads_a_short_transcript_whole_and_the_start_middle_and_end_of_a_long_one():
    assert sessions.title_sample(transcript("You: Hello.", "Hi.")) == "[00:00:00] You: Hello.\n[00:00:10] Hi."
    body = "[00:00:00] " + "".join(chr(97 + at // 1000) for at in range(20_000))
    sample = sessions.title_sample(f"# Transcript, 7 December 2026, 20:53\n\n{body}\n")
    assert sample == "\n...\n".join([body[:2500], body[len(body) // 2 - 1250 : len(body) // 2 + 1250], body[-2500:]])
