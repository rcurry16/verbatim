# Verbatim

Verbatim is a notetaker that runs on your Mac. It writes down a call, a recording or your own voice, beside the rough notes you type. Then a model you choose can turn both into tidied notes. It uses [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano), an open speech model. The audio never leaves your Mac.

- `live.py` transcribes your microphone, a call, or any app's sound as it plays. It can also transcribe a file you pick in the page.
- `transcribe.py` transcribes a recording from the terminal. It can add times and speaker labels.

Two optional features need a model that you connect. It can be a model on your own Mac, such as one in oMLX, LM Studio or Ollama, or an online one such as Claude. They work only after a session ends, and send text when you press their button, never the audio:

- Tidy up turns your notes and the transcript into tidied notes. It sends both to the model.
- The question box answers your questions about a session. It sends the transcript, your notes and any reference files you add.

Verbatim comes with no model for these. Without one, everything else works.

Each session can also get a title that says what it was about, once you set that up. Apple's model writes it on your Mac, so the text stays there.

Claude Desktop and Claude Code can also search your past sessions. This is off until you set it up. It sends the text that Claude looks up to Anthropic, never the audio. See [Search past sessions from Claude](#search-past-sessions-from-claude).

![The page after a call, in dark mode. A strip of coloured pixels across the top shows who spoke when. Rough notes are on the left. The transcript is in the middle, with a name on each paragraph. The question box and an answer are on the right.](docs/screenshot.png)

It needs a Mac with Apple silicon. To set it up, follow [SETUP.md](SETUP.md).

## Transcribe live

```bash
uv run live.py
```

When the terminal says "Ready", open `http://localhost:8778` in your browser, or open Verbatim from the Dock if you [added it there](SETUP.md#add-verbatim-to-the-dock). Pick what to record on the left, then press Start. Grey text can still change. Solid text is saved.

- Me records your microphone.
- Call records your microphone and an app, such as FaceTime or Zoom.
- Listen records an app only, such as Safari playing a video or a podcast app. The microphone is not used. You still hear the app as normal.
- File transcribes a recording. See [Transcribe a file in the page](#transcribe-a-file-in-the-page).

Call and Listen need a helper, which you build once (step 3 in [SETUP.md](SETUP.md)). The page remembers your last choice.

While it records, the strip across the top shows how loud each side is: you above the line, the app below it.

Tick "Remove filler words" before you press Start or Transcribe to drop words such as "um" and "you know", and words said twice. It applies to that session only.

Ctrl+Shift+S presses Start or Stop, anywhere on the page, including while you type notes. In File, it presses Transcribe. It works only where the button is: Start on the start page, and Stop while a session records.

The page shows only what you have set up. To see what else there is, run `uv run live.py --check`.

Type rough notes beside the transcript. They are saved as you type. You can keep editing them after you press Stop, or when you open the session again.

Start a line with `Context:` to say what the session is, such as `Context: call with Sam about the March talk` or `Context: voice memo from my phone`. Tidy up reads it as background, not as a topic. It is also the session's title, unless you type another. See [Titles](#titles).

After a session, click a time in the transcript, or anywhere on the strip at the top, to hear it from there. A call plays both sides together. To record another, press "‹ Sessions".

Each session is saved in `transcripts/`, named by date and time:

- the text as a `.md` file
- any notes as a `-notes.md` file
- any tidied notes as a `-tidy.md` file
- any answers to your questions, and what each call to the model used, as a `-model.md` file
- the transcript as it was before "Label speakers", as a `-before-labels.md` file
- the audio as `.wav` files, about 115 MB an hour for each side

`transcripts/model-usage.csv` lists every call to a model, from all sessions. See [What a model costs](#what-a-model-costs).

When a session ends, the page says where the transcript is saved. Press "Show in Finder" beside it to open the folder with the file selected. The same button shows after a file is transcribed and after a tidy.

Git ignores `transcripts/`. Press Ctrl+C in the terminal to quit.

### Open an earlier session

The start page lists every session that has a transcript, newest first. Click one to open it, with its transcript, notes, audio, answers and tidied notes. You can edit the notes, ask questions and press "Tidy up", as you can when a session has just ended.

- The strip on each session shows who spoke when. You are above the line and everyone else is below it. A column's height is the length of the word said then, not how loud it was. A gap is a silence.
- Sessions are in groups: today, yesterday, then one for each month. Click a group's heading to fold it away or open it. All of them are open again when you reload the page.
- Each session shows its title, with the date and time beside it. See [Titles](#titles).
- A session that still records is not in the list, so a second tab cannot open it.
- The list is read from `transcripts/` each time, so changes you make to the files show. If the audio has gone, the rest still opens.

### Titles

A few seconds after a Me, Call or Listen session ends, your Mac writes it a title, such as "Shed Roof Repair". It uses the model that comes with macOS, so the text stays on your Mac and it costs nothing. It needs step 6 in [SETUP.md](SETUP.md).

To change a title, open the session, press "Edit title", type a new one and press Enter. Escape, or a click elsewhere, leaves it as it was. You can do this without step 6 too.

The title is the first of these that there is:

1. The title you typed.
2. The `Context:` line in your notes.
3. The name of the file, for a recording you picked.
4. The title your Mac wrote.
5. The first words said.

- If you empty the title, it goes back to the next one in the list.
- Your Mac writes no title for a session under 50 words, or for one that already has a title from 1, 2 or 3.
- It reads the start, middle and end of a long session, not all of it. The title can be vague or wrong.
- The transcript file holds the title on a line under its heading: "Title typed in Verbatim" or "Title written by this Mac".
- To title the sessions you already have, press Ctrl+C where `live.py` runs, then run `uv run live.py --titles`. It follows the same rules, and prints each title.

### Delete a session

To delete a session, press "Delete" beside it in the list, or "Delete session" when it is open. To free space but keep the text, open it and press "Delete audio" beside the player. Each asks you first, and moves the files to the Mac's Trash.

- "Delete session" moves every file in `transcripts/` that starts with the session's name. The two logs, `model-usage.csv` and `mcp-usage.csv`, stay as they are.
- "Delete audio" leaves the transcript, notes, tidied notes and answers. You can no longer play the session or label its speakers. A Me or Listen session no longer shows which it was.
- The space is free only when you empty the Trash. Until then, you can drag the files back into `transcripts/`, and the session is in the list again.
- You cannot delete a session while it records, or while "Label speakers", "Tidy up" or an answer is running for it.
- It needs macOS 15 or later. On an older Mac, delete the files in Finder.

### Name the speakers

After a session, the names under the strip show who spoke, with each one's share of the words. Click a name, such as "Speaker 2" or "Them", type the real one and press Enter. Escape, or a click elsewhere, leaves it as it was.

- The name changes on every line of the page and of the saved transcript. A line at the top of the file, "Speakers named in Verbatim", lists the names you gave.
- Tidy up and your questions use the names. Tidied notes you already have do not change.
- You cannot rename "You", or give two people the same name.

### Record an app

Pick Call or Listen, and the app from the list, before you press Start.

- The list shows every open app that appears in the Dock, plus FaceTime. Apps that live only in the menu bar are not listed.
- The helper records all the sound from that app. For Safari, that includes every tab.
- In Call, your microphone is labelled "You" and the app's sound is labelled "Them". Wear headphones. Otherwise your microphone can pick up the other person, and their words appear twice.
- In Listen, the app's words have no label.
- The app's audio is saved as `NAME-them.wav`.
- Tell people you are recording. Some places require everyone to agree.

For a call that runs in Safari, such as Google Meet, use Verbatim from the Dock, not from a Safari tab. Safari lets one page use the microphone at a time, so a tab would mute you in the call, or the call would mute Verbatim. To add it to the Dock, see step 3 in [SETUP.md](SETUP.md). Then pick Call, and Safari as the app.

If several people speak in the app, press "Label speakers" under the strip after the session ends. It transcribes the app's sound again, and starts each paragraph with "Speaker 1", "Speaker 2" and so on.

- It replaces the app's text, so some words can change. The first time you press it, the transcript as it was is saved beside it, as `NAME-before-labels.md`. Later presses leave that copy alone, so it does not hold edits you made in between.
- In a Call, the app's text is every paragraph marked "Them", "Speaker 1", "Speaker 2" and so on, or with a name you gave on the page. Everything else in the file stays, such as what "You" said and notes you typed. In a Listen, every paragraph that starts with a time is replaced.
- Name the speakers after you label them. Labelling again numbers them afresh, so names you gave on the page go. A name you typed into the file yourself is kept, so in a Call that person's words would appear twice.
- `live.py` runs `transcribe.py` for this, as it does for a file. On a 16 GB Mac, a 45-minute call took between one and four minutes.
- It can tell up to 8 voices apart. With more, some people share a number.
- It needs step 2 in [SETUP.md](SETUP.md). Until then the button does not show.
- It drops filler words if "Remove filler words" is ticked when you press it.

### Ask a question about a session

When a session or a File transcript ends, or you open an earlier one, the Questions panel shows beside the transcript. If you folded it away earlier, press « to open it. Type a question in the box at the top and press Enter. Shift+Enter adds a line. The answer appears under the box as it is written.

What it needs and sends:

- It uses the model you connected in step 4 of [SETUP.md](SETUP.md). Until there is one, the panel and "Tidy up" do not show.
- Each question sends the transcript on the page, your notes, the files in `reference/` and any file you added. The page names the model and says where they go. The audio is never sent.
- The panel is hidden while a session records, and nothing is sent then.

To answer from your own files:

- Make a folder called `reference/` beside `live.py` and put `.md` or `.txt` files in it. The model reads them with every question. Git ignores it.
- To add a file for one meeting, press "Add file" under the box and choose a `.md` or `.txt` file. Its name then shows there, with a × to remove it. The file is sent with each question. It is not saved, and it goes when you reload the page.
- Keep the folder and the added file under about 60,000 words in total. Many models on a Mac take far less.

How it answers:

- How good an answer is depends on the model. Any model can be wrong or make things up, and small ones do it more. Check anything that matters.
- The model can use general knowledge. It is told to say when an answer does not come from the transcript, your notes or your files.
- It is told to keep each answer under about 400 words, and to say what it left out. Ask a narrower question for more detail.
- In a File or Me transcript, the model cannot tell which voice is yours. Say so in your question, such as "I am Speaker 1".
- Each question stands alone. The model does not see your earlier questions or its answers.
- If an answer fails, your question goes back in the box so you can send it again. If you have typed another by then, the first stays in its item in the panel.

The panel:

- It holds every answer, newest at the top, with the question, the time you asked and the files sent. You can ask another question before the last one is answered.
- `transcripts/NAME-model.md` keeps every answer, and they show again when you open the session. Each entry has the question, the answer, the names of the files sent, the model and what the call used.
- With Claude, it shows the estimated cost of the session so far, Tidy up included. The count starts again if you restart `live.py`. For an earlier session, it covers only the time since then.
- Press » beside "Questions" to fold the panel away, and « to open it again.

### Transcribe a file in the page

Pick File on the start page, choose an M4A, MP3 or WAV file, then press Transcribe. You can also drop a file on the page. Each paragraph gets its time.

Tick "Label speakers" to start each paragraph with "Speaker 1", "Speaker 2" and so on. It needs step 2 in [SETUP.md](SETUP.md). Until then the box does not show.

- A copy of the file is saved in `transcripts/` as `NAME-file.m4a` (or `.mp3`, `.wav`), beside the transcript.
- `live.py` runs `transcribe.py` for each file, so the model loads again. Starting takes about 20 seconds. Then a 16-minute recording takes about 10 seconds, or 25 with speakers.
- Nothing is downloaded while it runs, so the models must already be on your Mac.
- Notes and Tidy up work as they do after a live session.

### Tidy up your notes

After a session, press "Tidy up". The model you connected turns your notes and the transcript into tidied notes. They are a draft, so check them. It needs step 4 in [SETUP.md](SETUP.md). The page says which model is used and where the text goes.

How tidied notes work:

- They follow the order of your notes, then add anything else important. With no notes, the model picks the topics.
- Lines that start with `Context:` are background. They don't become topics.
- Click the time on a point to hear where it was said. "Check who" means someone else said it. "No source" means the model gave no valid line.
- Each point links to one sentence. The transcript saves times only for paragraphs, so a sentence's time is an estimate, usually within 2 seconds. It plays from a second early to make up for this.
- Any model can miss things or get them wrong. Small models do so more in long calls. Check the tidied notes before you share them.
- Tidied notes have a set layout, which a small model may not follow. If they come back empty or muddled, try another model.
- They are saved as `transcripts/NAME-tidy.md`, which says which model wrote them. Tidying again replaces them. Your own notes and the transcript don't change. Press "Show tidied notes" to see them again.
- If you use Claude and it declines a transcript, the API tries another Claude model in the same request. If that declines too, the page says so.

Press « beside "Your notes" to fold the notes away when you don't need them. Press » to open them again. Tidying still reads them while they are folded.

## Search past sessions from Claude

Connect Claude Desktop or Claude Code with step 5 in [SETUP.md](SETUP.md). Then ask in a chat, such as "What did Sam say about the fence?" or "List my calls from last week". Claude searches your saved sessions and reads the parts it needs.

- It can list sessions, search transcripts and notes, read a transcript or part of one, and read your notes and the tidied notes. It cannot change anything.
- The search matches words, not meaning. Claude can try other words, but if it misses something you know is there, tell it a word that was said.
- What Claude looks up goes to Anthropic, even if Verbatim uses a model on your Mac.
- A session that still records is left out until it ends.
- It is read from `transcripts/` each time, so your changes to the files count at once.
- What it reads counts towards your Claude plan's limits. `transcripts/mcp-usage.csv` has a row for each time Claude used a tool: the time, the tool, how many results, how many characters were sent, whether some was left out, and how long it took. It never holds words from a search or a session. The tokens used are not known here, because only Claude sees them.

## Transcribe a recording in the terminal

```bash
uv run transcribe.py recording.m4a
uv run transcribe.py recording.m4a > transcript.txt
```

WAV, MP3 and M4A work. Add any of these options:

- `--timestamps` puts each sentence on its own line, starting with its time in the recording, such as `[00:01:04]`. It takes about the same time as a plain transcript.
- `--speakers` starts each line with "Speaker 1", "Speaker 2" and so on. It needs step 2 in [SETUP.md](SETUP.md). With `--timestamps` as well, you get one time for each change of speaker.
- `--language fr` sets the language. Without it, the language is English.
- `--clean` drops filler words, such as "um" and "you know", and words said twice. On a 16-minute recording it cut about one word in seven.

With `--speakers`, the plain transcript appears first, then the labelled one. Only the labelled one is saved if you add `> transcript.txt`. A 17-minute recording took about 17 seconds with `--speakers`, and about 10 seconds without. It can tell up to 8 voices apart. Check the labels where people talk over each other or swap quickly. Words there can go to the wrong person.

## What a model costs

Each Tidy up and each question adds one row to `transcripts/model-usage.csv`. Open it in Numbers or Excel.

A row has the time, the session, the kind of call, the model, the four token counts and the estimated cost in US dollars. It never holds words from your transcript, notes, questions or answers.

- Verbatim knows prices for Claude only. For any other model the cost says "unknown". A model on your own Mac costs nothing to use. For an online one, look at your account with that service.
- The cost is an estimate. It uses Anthropic's prices on 16 December 2026, which are in `PRICES` in `models.py`. Your bill is in the [Anthropic Console](https://platform.claude.com).
- The four kinds of token (input, cache write, cache read and output) have different prices. If a price changes, use the token counts and [Anthropic's pricing page](https://platform.claude.com/docs/en/about-claude/pricing) to work out the cost again.
- "at least" means the call was cut short, by starting a new session, closing the page or a time limit. Anthropic still bills it, but the output tokens are unknown, so the cost leaves them out.
- "unknown" for a Claude call means the model has no price in `PRICES`, or the call was stopped before Claude started to reply.
- A sum in Numbers or Excel skips the rows that say "at least" or "unknown", because they are words. The true total is higher.
- If Claude declines and another model answers, the row covers the model that answered. Anthropic sometimes bills the first model as well.

## Change the settings

Put these in a file called `.env` in this folder, one to a line. Git ignores the file, so updates never overwrite your settings. Start `live.py` again after a change.

`.env.example` lists every setting, each switched off with a `#`. If you have no `.env` yet, run `cp -n .env.example .env`, then remove the `# ` from the lines you want. For a key, put your own in place of the example. The `-n` stops it replacing a `.env` you already have. If you have one, copy the lines you want into it instead.

- `TRANSCRIBE_LANGUAGE=fr` sets the language. Without it, the language is English (`en`). The model knows `ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `vi` and `zh`. With any other code, `live.py` and `transcribe.py` stop and list the codes that work.
- `TRANSCRIBE_MODEL_URL` and `TRANSCRIBE_MODEL` connect a model server, and `TRANSCRIBE_MODEL_KEY` is its key if it needs one. See step 4 in [SETUP.md](SETUP.md).
- `ANTHROPIC_API_KEY` connects Claude. `TRANSCRIBE_CLAUDE_MODEL=claude-sonnet-5-5` sets which Claude model. Without it, it is Claude Opus 5.5.

In the terminal, `transcribe.py` does not read `.env`. Add `--language fr` instead.

To see the language and the model in use, run `uv run live.py --check`. It also lists which set-up steps are done.

The rest are in the code:

- `TRANSCRIPT_MODE = "verbatim"`, at the top of `live.py`, keeps every word in live sessions. "Remove filler words" overrides it for one session.
- The live timings, such as how long a pause ends a sentence, are at the top of `live_session.py`.

## Change the code

You need nothing here to use Verbatim. It is for people who change the code.

Run `./check.sh` after changing the code. It runs the linter, type checker and tests. The tests use fake models, so they need no models downloaded.

Run `./check-page.sh` as well after changing `live.html`. It tests the page in a headless browser, with the same fake models. It needs a browser, which you download once (about 100 MB):

```bash
uvx --from playwright==1.66.0 playwright install chromium-headless-shell
```

## Licence

Verbatim is under the [Apache 2.0 licence](LICENSE). Copyright 2026 Ryan Curry. The models have their own licences, listed in [SETUP.md](SETUP.md#model-licences).

## Credit

The live method and microphone code are adapted from [simonw/cohere-transcribe-ui](https://github.com/simonw/cohere-transcribe-ui), under the Apache 2.0 licence in `LICENSE-cohere-transcribe-ui`.
