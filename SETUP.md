# Set up

This gets Verbatim running on your Mac. Step 1 is needed. Steps 2 to 5 are optional. Do only the ones you want.

Everything runs on your Mac, except Claude tidy and the questions you ask Claude, which both use step 5.

## What you need

- A Mac with Apple silicon (M1 or later). Local tidy uses MLX, which runs only on Apple silicon.
- macOS 14.4 or later to record an app's sound (Call and Listen).
- About 2 GB of disk space, plus 7 GB for Local tidy.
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

It prints one line for each step on this page. A step that is not done shows what to run. It also prints the language and the Claude model in use. It only reports, and it works while `live.py` runs in another terminal. For step 5 it checks that a sign-in or a key is there, not that it still works.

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

## 4. Local tidy (optional)

Local tidy turns your notes and the transcript into a draft, using Google's Gemma model on your Mac. Nothing is sent anywhere.

```bash
uv sync --script tidy.py
uvx --from huggingface_hub hf download lmstudio-community/gemma-4-E4B-it-MLX-4bit
```

The model is about 6.9 GB. It needs no account. Tidying takes about half a minute and 8 GB of memory, which is freed when it finishes.

## 5. Claude tidy and questions (optional)

Claude tidy does the same job using Claude, through Anthropic's API. It sends the transcript and your notes to Anthropic. It never sends the audio.

Each tidy is billed to an Anthropic Console account. That is separate from a claude.ai plan.

First install the package:

```bash
uv sync --script claude.py
```

Then sign in, or use an API key.

To sign in:

```bash
brew install anthropics/tap/ant
ant auth login
```

A browser tab opens. Sign in to the Console, or create an account, and approve. No key is created or stored in this folder. The sign-in runs out after some weeks, so run `ant auth login` again when Claude tidy asks for a sign-in.

If you use Claude Code, keep its own login current. If its login runs out, Claude Code can switch to this sign-in and bill your Console account.

To use an API key instead:

1. Create a key at [platform.claude.com/settings/keys](https://platform.claude.com/settings/keys).
2. Put it in a file called `.env` in this folder, as one line: `ANTHROPIC_API_KEY=sk-ant-...`. If you have no `.env` yet, you can start from an example: run `cp -n .env.example .env`, then remove the `# ` before `ANTHROPIC_API_KEY` and put your key in.
3. Run `chmod 600 .env` so only you can read it. Git ignores the file.

A key set in the terminal takes priority over `.env`. A key also takes priority over a sign-in.

Start `live.py` again, then press "Claude tidy" after a session.

Until Claude has a sign-in or a key, "Claude tidy", "Add file" and "Ask" are greyed out in the page. After you sign in, go back to the page and they work. After you add a key to `.env`, start `live.py` again first. The page does not check the package, so run the `uv sync` line above as well.

The questions you ask in the From Claude panel use the same set-up. Each one sends the transcript and your notes to Anthropic, with any files in your `reference/` folder and any file you added on the page. It is billed the same way. The tokens each call used and its estimated cost are saved in `transcripts/NAME-claude.md`, and in `transcripts/claude-usage.csv` for all sessions together.

## Model licences

You download each model yourself, under its own licence:

- Cohere Transcribe 2 Nano: Apache 2.0
- pyannote `speaker-diarization-community-1`: CC BY 4.0, after you accept its terms
- Gemma 4: Apache 2.0, see the [Gemma 4 licence page](https://ai.google.dev/gemma/docs/gemma_4_license)
- Claude: under your Anthropic Console account's terms

## If something goes wrong

- Run `uv run live.py --check`. It lists each step above as done or not done, and what to run for the ones that are not.
- The page shows what to do for most errors. The terminal running `live.py` shows the full error.
- "is not downloaded" or a failed file transcription usually means a step above was skipped. Run its `uv sync` and download commands again.
- Port 8778 already in use means `live.py` is already running in another terminal.
