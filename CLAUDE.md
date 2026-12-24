# Verbatim

Local speech-to-text for a Mac with Apple silicon, built on Cohere Transcribe 2 Nano. The app is called Verbatim. `README.md` covers use, `SETUP.md` covers setup.

## Check command

Run `./check.sh` before saying a change is done. It runs ruff on every Python file, mypy on `live.py`, `live_session.py`, `tidy.py`, `claude.py`, `model_server.py`, `transcribe.py`, `sessions.py`, `models.py`, `setup_check.py` and `mcp_server.py`, then pytest on every file in `tests/` except `test_page.py`. The tests use fake models, and run `claude.py` and `model_server.py` against stand-ins for their servers, so they need no downloads beyond the packages `uvx` fetches, and no key.

## Page tests

Run `./check-page.sh` after any change to `live.html`. It runs `tests/test_page.py`, which drives the page in a headless browser against the real `live.py` app and the fake models in `test_live.py`. `./check.sh` does not run it, because it needs Playwright and a browser download. The one-off install is in the README, under "Change the code".

## How it fits together

- `live.py` is a Starlette app on `localhost:8778`. It serves `live.html` and its Dock icon (`icon.png`), takes microphone audio over a WebSocket and saves sessions to `transcripts/`.
- `models.py` and `setup_check.py` hold what `live.py` uses that needs no web request: calling a model, and saying what is set up. Neither may import `live`. `live.py` runs as a script, so an import would load a second copy of it.
- `live_session.py` turns a stream of audio into committed text. `LiveTrack` re-transcribes the current utterance as it grows and commits it on a pause, with the time of each word. `group_paragraphs` uses those times to cut a committed block where the other person starts to talk.
- `transcribe.py` transcribes a file. `live.py` runs it with `--json` for File mode, and for Label speakers, which names the voices in a session's app sound after it ends. `replace_app_text` in `live.py` puts that text in the saved transcript, cut where You spoke.
- What Tidy up writes is a draft in the code, and "tidied notes" on the page and in the README.
- `tidy.py` holds the prompt for a draft, transcript parsing and draft formatting. It imports nothing heavy, so it also holds the small checks the scripts share, such as `language_error`. `chosen_model` says which model the user connected: the server that `TRANSCRIBE_MODEL_URL` and `TRANSCRIBE_MODEL` name, or Claude. If only part of a server is set it returns None, never Claude, so text meant for the user's own Mac is not sent to Anthropic.
- `claude.py` and `model_server.py` each call a model, and behave the same to `live.py`. They read the system and user messages as JSON, print the answer, and print what the call used as JSON between two of `USAGE_MARK`: when the reply starts, and at the end. So a call that is cut short still has its model. `claude.py` calls the Anthropic API. `model_server.py` calls any server with an OpenAI-style API, with the standard library only. `--answer` asks for a quick answer to a question, not a draft.
- `run_model` in `models.py` runs the right script for both Tidy up (`run_tidy`) and questions (`run_answer`, through `POST /answer`). `explain_failure` turns an exit code into a message. `build_question_prompt` builds a question's prompt from the transcript and notes the page sends, the files in `reference/` and any file chosen on the page. What each call used goes in the session's model record, `NAME-model.md`, and the usage log.
- The Questions panel in `live.html` holds each answer as an item, made by `addItem`: the question, the time, the answer and the files sent. Requests run side by side. `clearItems` stops them and empties the panel when the next session starts. `/answer` names the files it sent in an `X-Files` header. `POST /cost` returns the session's estimated cost, from the calls `spend` in `live.py` has counted since it started, or null for a model server, whose prices are not known.
- Verbatim is a notetaker. Nothing uses a model while a session records, and the page hides the panel until it ends. Keep it that way. `test_nothing_on_the_page_uses_a_model_while_a_session_records` checks it.
- `transcripts/model-usage.csv` is the usage log. `log_usage` in `live.py` adds one row for each call to a model, with its tokens and a cost. The cost is an estimate, from the prices in `PRICES` in `models.py`, which name the date they were checked. A model that is not in `PRICES` has an "unknown" cost, never 0. The log holds no words from a session.
- `live.html` has three views, set by `showView`: the start page, a session that records, and one that has ended or been opened again. Start and Stop are one button, which moves between them. `drawStrip` draws who spoke when, as pixels: You above the line, everyone else below. `drawLevels` draws loudness while a session records.
- `POST /sessions` lists the sessions with a transcript, except one that still records, and `POST /session` sends one. There is no index: both read `transcripts/` each time. `session_kind` tells Me, Call, Listen and File apart by their audio files. `tidy.read_draft` and `models.read_record` read back what `tidy.format_draft` and `models.format_answer` wrote, so change each pair together.
- `POST /rename` names a speaker in the saved transcript (`name_speaker`). The "Speakers named in Verbatim" line under the heading lists the names given, so `tidy.read_transcript` can tell a name from a colon in the text.
- `POST /delete` moves a session's files to the Trash, or only its audio (`what=session` or `what=audio`), with `/usr/bin/trash` (`move_to_trash`). Nothing may delete a session's file for good. The transcript goes last, so a delete that fails part way leaves the session in the list. It is refused while the session records, and while `/label`, `/tidy` or `/answer` runs for it, which the `Working` middleware counts. A new route that saves a file when it finishes needs that middleware too. `/notes` and `/answer` refuse a session that is in the Trash (`in_trash`), so a late save or question cannot bring a file back.
- `title_writer/` is a Swift helper that writes a session's title with Apple's model, through the FoundationModels framework. The text stays on the Mac. It is a plain command with its own build script, apart from `call_audio/`, because it needs macOS 26 but no permission. `write_title` in `live.py` runs it, and returns nothing if it fails, so a title never shows an error. `sessions.needs_title` says which sessions get one, and `sessions.title_sample` what the model reads.
- `tidy.session_title` picks the title: typed, `Context:`, file name, written by the Mac, first words. The typed and written ones each have a line under the heading (`TITLE_TYPED`, `TITLE_WRITTEN`), so the file shows who wrote it. Make any title safe with `clean_title` first. `start_title` runs when a session ends. `POST /title` waits for it and sends the title, and `PUT /title` saves a typed one. Anything that rewrites a transcript after a wait must keep both lines as they are in the file now, as `/label` does.
- `uv run live.py --titles` titles earlier sessions, then exits. It takes the port first, so it never runs beside `live.py`.
- `sessions.py` reads and searches `transcripts/`, with the standard library only. `live.py` shares its `session_kind`, `audio_path` and `NAME_PATTERN`. `search` builds an SQLite full-text index in memory each time, so there is no index on disk to keep in step with the files. It matches words and their endings, not meaning, so the tools' descriptions tell Claude to try other words. What it returns is capped (`SEARCH_MAX`, `READ_MAX`), because it uses up the user's Claude plan.
- `mcp_server.py` offers `sessions.py` to Claude Desktop and Claude Code as four read-only tools, over stdio. The app starts it, not `live.py`. It logs each call, without any words, in `transcripts/mcp-usage.csv`. It cannot see `live.py`'s `recording` set, so `live.py` keeps an empty `NAME.recording` file while a session records, and the tools leave that session out.
- `call_audio/` is a Swift helper that records one app's sound and sends it to `live.py` over a Unix socket. macOS gives it silence unless it runs as its own app, so `live.py` starts it with `open`.

`uv run live.py --check` prints which steps in `SETUP.md` are done (`check_setup` in `setup_check.py`), then exits. It loads no model and opens no port. If `SETUP.md` gains or loses a step, change `check_setup` and its tests to match.

The page asks `live.py` what is set up (`/apps`, `/speakers`, `/model`) when it loads and when it regains focus, and hides what is not. It does not nudge people to set things up: the README, `SETUP.md` and `live.py --check` do that. `test_a_page_with_nothing_set_up_shows_only_what_works` checks it.

`live.py` runs `transcribe.py`, `claude.py` and `model_server.py` as separate processes with `uv run --offline --script`, so a transcription model's memory is freed when it ends. They report failures by exit code. The codes are defined in `tidy.py` (`MODEL_MISSING`, `TOO_LONG`, `NO_KEY`, `OFFLINE`, `REFUSED`, `REJECTED`), and `live.py` turns each into a message for the page.

## Conventions

- Dependencies live in each script's inline `# /// script` block. There is no `pyproject.toml`. `check.sh` lints every Python file, and type checks the ten files named above. If one of those files gains a dependency, add it to the matching `--with` list in `check.sh`. The `anthropic` version there must match the one in `claude.py`, and `mcp` the one in `mcp_server.py`. The exception is `transcribe.py`: mypy checks it without torch or transformers, and treats them as untyped, so the check stays light. It has no tests, because it loads the model when it starts.
- Settings a user may change are read from the environment: `TRANSCRIBE_LANGUAGE`, `TRANSCRIBE_MODEL_URL`, `TRANSCRIBE_MODEL`, `TRANSCRIBE_MODEL_KEY` and `TRANSCRIBE_CLAUDE_MODEL`. `live.py` loads `.env` (`load_env`) and the scripts it runs inherit it. Add new ones the same way, so a pull never conflicts with someone's settings. List each one in `.env.example`, commented out.
- `transformers` is pinned to a commit. `find_speaker_turns` in `transcribe.py` gives the speaker model a long recording in chunks, with a chunk size of our own, so recheck it before changing that pin.
- Routes that save files or return session data, and the WebSocket, check the `Origin` header (`session_name()` in `live.py` does it for every route about one session). Any website can send requests to a localhost port, so add the check to any new route like these.
- Write text files in `transcripts/` (transcripts, notes, drafts) through `save()` in `live.py`. It writes atomically and recreates the folder if someone moved it. The exception is `mcp-usage.csv`, which `mcp_server.py` adds to in place, because two apps can each run a copy. Audio is written directly, as it streams.
- Errors shown to the user (`TidyError`, `FileError`, `PlainTextResponse` bodies) say what to do next. Messages that point to setup name a step in `SETUP.md`, and tests match on that text. Renumber them together.
- Write docs, comments and page text in plain English, with short sentences and everyday words.
- Comments explain why, not what. Docstrings on public functions.
- Keep the app small. Before adding a model, a heavy dependency, start-up time or a new file format, say so and offer a lighter option. A script run after the session, like Tidy up, is often enough.

## Tests

The tests and their data are in `tests/`. The code they import is one folder up, so `check.sh` and `check-page.sh` set `PYTHONPATH`. To run one test by hand, set it too.

- `test_live.py` covers `live.py`, `live_session.py`, `models.py` and `setup_check.py`. `fake_transcribe` reads numbered words back from the loudness of synthetic audio, so tests can check exact text.
- `title_writer` in `test_live.py` stands in for the title helper with a shell script. No test runs Apple's model.
- `install_fake_trash` in `test_live.py` stands in for `/usr/bin/trash` in every test there and in `test_page.py`, so no test puts files in the user's Trash.
- `test_page.py` covers `live.html`. Each test starts `live.py`'s app on a free port. The fake microphone plays `speech(0, 4)`, so a session's text is exact.
- `test_sessions.py` covers `sessions.py`, and starts the real `mcp_server.py` over stdio.
- `test_tidy.py` covers `tidy.py` against `tests/test_data/`, which holds an invented call. Keep test data invented. Never add a real transcript.

## Private files

Git ignores `transcripts/`, `reference/` (the user's own material for the question box), `.env` (any API key and the user's settings) and audio files. Never commit them or print what `.env` holds.
