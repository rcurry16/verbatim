# /// script
# requires-python = ">=3.11"
# dependencies = ["mcp==2.4.1"]
# ///
"""Let Claude search the sessions saved in transcripts/. Claude Desktop or Claude Code starts this file.

It only reads sessions. It opens no port and makes no network requests, but what its tools return goes to the model that
asked, which for Claude is at Anthropic. Step 5 in SETUP.md connects it. live.py need not be running.

To use another folder, such as one of invented sessions: uv run mcp_server.py FOLDER
"""

import csv
import io
import sys
import time
from collections.abc import Callable
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

import sessions

LOG_NAME = "mcp-usage.csv"
LOG_HEADER = "Time,Tool,Results,Characters,Cut short,Milliseconds\n"
INSTRUCTIONS = (
    "Verbatim holds transcripts of the user's own calls, recordings and voice notes. Use these tools when the user asks what "
    "was said, agreed or noted in one. Name the session's date and the time in it for each thing you report. If the "
    "sessions do not hold the answer, say so."
)


def log_call(folder: Path, tool: str, result: sessions.Result, seconds: float) -> None:
    """Add a row to the usage log. It holds no words from the search or the sessions.

    A row is added to the end, not written through live.py's save(), because two apps can each run a copy of this server.
    """
    row = io.StringIO()
    when = time.strftime("%Y-%m-%d %H:%M:%S")
    csv.writer(row, lineterminator="\n").writerow(
        [when, tool, result.count, len(result.text), "yes" if result.cut else "no", round(seconds * 1000)]
    )
    path = folder / LOG_NAME
    try:
        if folder.exists():
            with path.open("a") as log:
                log.write(("" if log.tell() else LOG_HEADER) + row.getvalue())
    except OSError as error:  # the user still gets their answer
        print(f"Could not add a row to {path.name}: {error}", file=sys.stderr, flush=True)


def create_server(folder: Path) -> MCPServer:
    """Build the server for a folder of sessions."""
    server = MCPServer("verbatim", title="Verbatim", instructions=INSTRUCTIONS, log_level="WARNING")
    # Without structured_output=False each answer is sent twice, and uses twice as much of the user's plan
    tool = server.tool(annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False), structured_output=False)

    def run(name: str, work: Callable[[], sessions.Result]) -> str:
        """Do the work, log it and return its text. A request that cannot be met goes to the model as an error it can act on."""
        began = time.monotonic()
        try:
            result = work()
        except sessions.SearchError as error:
            raise ToolError(str(error)) from None
        log_call(folder, name, result, time.monotonic() - began)
        return result.text

    @tool
    def list_sessions(after: str = "", before: str = "", speaker: str = "", limit: int = 20) -> str:
        """List the user's saved sessions, newest first: name, date, title, kind, length and speakers.

        Set after and before as YYYY-MM-DD to choose dates. Both days are included. Set speaker to a name as it is in the
        transcripts. The user is "You" in a call.
        """
        return run("list_sessions", lambda: sessions.list_sessions(folder, after, before, speaker, limit))

    @tool
    def search_transcripts(query: str, after: str = "", before: str = "", speaker: str = "", limit: int = 10) -> str:
        """Search what was said in the user's sessions, and their notes, by keyword.

        It finds paragraphs with any of the words, best first, and other endings of a word, but not other words that mean
        the same. Use a few telling words, not a sentence. If the results are weak, search again with words the speakers
        may have used: for pricing, try cost, budget or quote. Software wrote the transcripts, so names can be misspelt.
        Set after and before as YYYY-MM-DD, and speaker to a name as it is in the transcripts.
        """
        return run("search_transcripts", lambda: sessions.search(folder, query, after, before, speaker, limit))

    @tool
    def read_transcript(session: str, start: str = "", end: str = "") -> str:
        """Read a session's transcript, by the name that the other tools give.

        An hour of talk is long, so set start and end as HH:MM:SS to read only the part around a search result.
        """
        return run("read_transcript", lambda: sessions.read(folder, session, start, end))

    @tool
    def read_notes(session: str) -> str:
        """Read the notes the user typed in a session, and the tidy draft a model made from them, if there is one."""
        return run("read_notes", lambda: sessions.read_notes(folder, session))

    return server


def main() -> None:
    """Answer requests from the app that started this file, until it closes."""
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "transcripts"
    create_server(folder).run()


if __name__ == "__main__":
    main()
