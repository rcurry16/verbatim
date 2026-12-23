# Set up

This gets Verbatim running on your Mac. Step 1 is needed. Steps 2 to 6 are optional. Do only the ones you want.

Transcribing runs on your Mac, and so do the titles in step 6. Step 4 connects a model for tidied notes and questions, which can run on your Mac or online.

## What you need

- A Mac with Apple silicon (M1 or later).
- macOS 14.4 or later to record an app's sound (Call and Listen), 15 or later to delete sessions from the page, and 26 or later for titles (step 6).
- About 2 GB of disk space.
- [Homebrew](https://brew.sh). Then install `uv` and `ffmpeg`:

```bash
brew install uv ffmpeg
```

Run every command below from this folder.

## 1. Transcribe (needed)

```bash
uv sync --script transcribe.py
uv sync --script live.py
uvx --from huggingface_hub hf download CohereLabs/cohere-transcribe-2.0-nano
```

The first two commands install the Python packages. The third downloads [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano), the speech model. It needs no account. The packages and the model are about 0.9 GB each.

`live.py` runs the other scripts without using the network, so it can't install anything for them. That is why each script you use needs its own `uv sync` first.

Check it works:

```bash
uv run live.py
```

When the terminal says "Ready", open `http://localhost:8778` in your browser. Pick Me, press Start and say something. The first time you press Start, in Me or Call, your browser asks whether the page can use the microphone. Click Allow. Press Ctrl+C in the terminal to quit.

To see which steps are done, at any time:

```bash
uv run live.py --check
```

It prints one line for each step on this page. A step that is not done shows what to run. It also prints the language and the model in use. It only reports, and it works while `live.py` runs in another terminal. For step 4 it checks that your settings are there, not that the model answers. For step 5 it checks that the package is installed, not that Claude is connected. For step 6 it asks macOS whether Apple's model is ready, and writes no title.

## 2. Label speakers (optional)

This lets `transcribe.py --speakers`, the File mode in the page and the "Label speakers" button after a Call or Listen start each paragraph with "Speaker 1", "Speaker 2" and so on. It uses [pyannote](https://github.com/pyannote/pyannote-audio), which also runs on your Mac.

The model is free, but you must accept its terms first:

1. Create a free account at [huggingface.co](https://huggingface.co/join), if you don't have one.
2. Open the [`speaker-diarization-community-1` model page](https://huggingface.co/pyannote/speaker-diarization-community-1) and accept the terms.
3. Create an access token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens). The "Read" type is enough.
4. Log in with that token: `uvx --from huggingface_hub hf auth login`
5. Download the model: `uvx --from huggingface_hub hf download pyannote/speaker-diarization-community-1`

If the download says you don't have access, check that you accepted the terms with the same account.

## 3. Record an app (optional)

Call and Listen record an app's sound, such as FaceTime, Zoom or Safari. They need a small helper app, which you build once. It needs Apple's command line tools.

```bash
xcode-select --install
./call_audio/build.sh
```

The first time you press Start in Call or Listen, macOS asks whether "Verbatim" can record audio. That is the helper. Click Allow. It can ask again after a rebuild.

### Add Verbatim to the Dock

Do this if you take calls in Safari, such as Google Meet. Safari lets one page use the microphone at a time, so Verbatim in a tab and the call mute each other. From the Dock, Verbatim runs as its own app and both can hear you.

1. Run `uv run live.py`, and open `http://localhost:8778` in Safari.
2. Choose File, then Add to Dock, then Add.
3. Close the Safari tab, and open Verbatim from the Dock.
4. Press Start. If macOS asks whether Verbatim can use the microphone, click Allow.

The Dock app shows the same page, so `live.py` must be running when you use it.

After you pull a new version of Verbatim, press Cmd+R in the Dock app, because it can keep showing the old page. To get a new icon, remove Verbatim from your Applications folder, then add it to the Dock again.

## 4. Connect a model (optional)

"Tidy up" and the question box need a model. Verbatim does not come with one. Connect your own, in one of these two ways. The settings go in a file called `.env` in this folder. Git ignores it. If you have no `.env` yet, run `cp -n .env.example .env`, then remove the `# ` from the lines you want.

Start `live.py` again after a change. If both ways are set, the model server is used, not Claude.

### A model server

This works with any server that has an OpenAI-style API (one that answers at `/v1/chat/completions`). [oMLX](https://omlx.ai), [LM Studio](https://lmstudio.ai) and [Ollama](https://ollama.com) run one on your Mac, so your text stays there, unless you pick an online model that the server passes it on to. Many online services have one too, and then your text goes to them.

1. Start the server, and load or download a chat model in it.
2. Put its address and the model's name in `.env`:

```
TRANSCRIBE_MODEL_URL=http://localhost:8000/v1
TRANSCRIBE_MODEL=the-name-of-your-model
```

3. If the server needs a key, add `TRANSCRIBE_MODEL_KEY=` and the key, then run `chmod 600 .env` so only you can read it.

- The server shows its address. Usual ones are port 8000 for oMLX, 1234 for LM Studio and 11434 for Ollama. The address usually ends in `/v1`.
- To see the names it knows, run `curl http://localhost:8000/v1/models` with your own address.
- Set the model's context length, which is how much text it can read at once, to at least 32,000 tokens for an hour-long call. Some servers start with much less, and can drop the start of a long transcript without saying so.
- If answers show the model's thinking, turn on the setting in your server that keeps reasoning separate.
- If only one of the two lines is set, or the address does not start with `http://` or `https://`, Verbatim uses no model. It does not use Claude instead.
- A bigger model usually writes better tidied notes, but needs more memory and takes longer. Verbatim waits up to 5 minutes.

### Claude

This sends your text to Anthropic. Each call is billed to an Anthropic Console account, which is separate from a claude.ai plan. First install the package:

```bash
uv sync --script claude.py
```

To use an API key:

1. Create a key at [platform.claude.com/settings/keys](https://platform.claude.com/settings/keys).
2. Put it in `.env`, as one line: `ANTHROPIC_API_KEY=sk-ant-...`.
3. Run `chmod 600 .env` so only you can read it.

Or sign in, with no key to store:

```bash
brew install anthropics/tap/ant
ant auth login
```

A browser tab opens. Sign in to the Console, or create an account, and approve. The sign-in runs out after some weeks, so run `ant auth login` again when the page asks for a sign-in. If you use Claude Code, keep its own login current. If its login runs out, Claude Code can switch to this sign-in and bill your Console account.

A key set in the terminal takes priority over `.env`. A key also takes priority over a sign-in.

## 5. Search your sessions from Claude (optional)

This lets Claude Desktop or Claude Code search and read your saved sessions, so you can ask "What did we agree about pricing last week?". It is separate from step 4, and needs no API key.

**Before you start:** the parts of your transcripts, notes and tidied notes that Claude looks up go to Anthropic, with each session's title, date and speakers. This is so even if you connected a model on your own Mac in step 4. Claude decides what to look up, in any chat where the tools are on. What it reads also counts towards your Claude plan's limits.

Transcripts hold other people's words, which could include instructions meant for Claude. Verbatim's tools can only read, and they label the text as quoted. Take more care in a chat that also has tools that can send or delete things.

First install the package:

```bash
uv sync --script mcp_server.py
```

### Claude Code

Run this from this folder:

```bash
claude mcp add --scope user verbatim -- "$(which uv)" run --offline --quiet --script "$PWD/mcp_server.py"
```

To check it, run `claude mcp list`. To undo it, run `claude mcp remove --scope user verbatim`.

### Claude Desktop

1. Run `which uv` and `pwd` in this folder, and keep what they print.
2. In Claude Desktop, open Settings, then Developer, then Edit Config. This shows a file called `claude_desktop_config.json`.
3. Add `verbatim` to it, as below. Replace `/opt/homebrew/bin/uv` with what `which uv` printed, and `/path/to/verbatim` with what `pwd` printed. If the file already has `mcpServers`, add only the `verbatim` part inside it.

```json
{
  "mcpServers": {
    "verbatim": {
      "command": "/opt/homebrew/bin/uv",
      "args": ["run", "--offline", "--quiet", "--script", "/path/to/verbatim/mcp_server.py"]
    }
  }
}
```

4. Quit Claude Desktop and open it again.

If you move this folder, set it up again with the new path. `live.py` need not be running.

## 6. Write titles (optional)

This gives each Me, Call and Listen session a title that says what it was about, such as "Shed Roof Repair", a few seconds after it ends. It uses the model that comes with macOS. The text stays on your Mac, and it costs nothing.

What you need:

- macOS 26 or later.
- Apple Intelligence turned on, in System Settings. Not every Mac can run it.
- Apple's command line tools, version 26 or later. If you have none, run `xcode-select --install`.

Build the helper once:

```bash
./title_writer/build.sh
```

It needs no permission from macOS, and it does not need step 3. To check it, run `uv run live.py --check`. If you have only just turned on Apple Intelligence, macOS can take a while to download the model.

To title the sessions you already have, press Ctrl+C where `live.py` runs, then:

```bash
uv run live.py --titles
```

It prints each title as it is written.

Without this step, a session's title is its first words, unless you type one or start a line of your notes with `Context:`. The same happens if the model is not ready, does not know your language or will not title a session. Nothing else changes.

## Model licences

You download each model yourself, under its own licence:

- Cohere Transcribe 2 Nano: Apache 2.0
- pyannote `speaker-diarization-community-1`: CC BY 4.0, after you accept its terms
- The model you connect in step 4: under its own licence, or the terms of the service you use

## If something goes wrong

- Run `uv run live.py --check`. It lists each step above as done or not done, and what to run for the ones that are not.
- The page shows what to do for most errors. The terminal running `live.py` shows the full error.
- "is not downloaded" or a failed file transcription usually means a step above was skipped. Run its `uv sync` and download commands again.
- Port 8778 already in use means `live.py` is already running in another terminal.
