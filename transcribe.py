# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "transformers[torch,audio] @ git+https://github.com/huggingface/transformers@39bae62e69e3d9414f6bbe397c6c7feddd8efeb7",
#   "torchcodec",
#   "pyannote.audio==4.2.0",
# ]
# ///
"""Transcribe an audio file locally with Cohere Transcribe 2 Nano."""
import argparse
import gc
import json
import os
import sys

import torch
from jinja2 import TemplateError
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
from transformers.audio_utils import load_audio

import tidy

MODEL_ID = "CohereLabs/cohere-transcribe-2.0-nano"
SPEAKER_MODEL_ID = "pyannote/speaker-diarization-community-1"
LANGUAGE = os.environ.get("TRANSCRIBE_LANGUAGE") or "en"  # live.py passes on what .env sets
SAMPLE_RATE = 16000
SECONDS_BETWEEN_WINDOWS = 2.0
SPEAKERS_PER_WINDOW = 3


def share_window_passes(pipeline):
    """Make pyannote analyse each audio window once, not once per speaker slot.

    pyannote sends the same window SPEAKERS_PER_WINDOW times in a row, each with a different
    speaker mask. Its voiceprint model can take all the masks for a window together.
    This relies on pyannote internals, so recheck it before changing the pinned version.
    """
    model = pipeline._embedding.model_
    original_forward = model.forward

    def forward(waveforms, weights=None):
        if weights is None:
            return original_forward(waveforms)
        masks = weights.unflatten(0, (-1, SPEAKERS_PER_WINDOW))
        return original_forward(waveforms[::SPEAKERS_PER_WINDOW], weights=masks).flatten(0, 1)

    model.forward = forward
    pipeline.embedding_batch_size = 32 * SPEAKERS_PER_WINDOW


def find_speaker_turns(audio, device):
    """Return (start, end, speaker) for each stretch of speech, in seconds."""
    os.environ["PYANNOTE_METRICS_ENABLED"] = "false"
    from pyannote.audio import Pipeline

    pipeline = Pipeline.from_pretrained(SPEAKER_MODEL_ID).to(device)
    pipeline._segmentation.step = SECONDS_BETWEEN_WINDOWS
    share_window_passes(pipeline)
    waveform = torch.from_numpy(audio).unsqueeze(0)
    turns = pipeline({"waveform": waveform, "sample_rate": SAMPLE_RATE}).exclusive_speaker_diarization
    return [(turn.start, turn.end, speaker) for turn, _, speaker in turns.itertracks(yield_label=True)]


def name_speakers(words, turns):
    """Return a name such as "Speaker 1" for each word, from the turn nearest its midpoint."""
    names = {}
    found = []
    for word in words:
        middle = sum(word["timestamp"]) / 2
        speaker = min(turns, key=lambda turn: max(turn[0] - middle, middle - turn[1], 0))[2]
        found.append(names.setdefault(speaker, f"Speaker {len(names) + 1}"))
    return found


def label_speakers(words, turns):
    """Group words into (start, speaker, text) lines."""
    lines = []
    for word, name in zip(words, name_speakers(words, turns), strict=True):
        if not lines or lines[-1][1] != name:
            lines.append((word["timestamp"][0], name, []))
        lines[-1][2].append(word["text"].strip())
    return [(start, name, " ".join(texts)) for start, name, texts in lines]


def split_sentences(words):
    """Group words into (start, text) lines, ending a line at each full stop, question or exclamation mark."""
    lines = []
    sentence_ended = True
    for word in words:
        text = word["text"].strip()
        if sentence_ended:
            lines.append((word["timestamp"][0], []))
        lines[-1][1].append(text)
        sentence_ended = text.rstrip("\"')”’").endswith((".", "?", "!"))
    return [(start, " ".join(texts)) for start, texts in lines]


def format_time(seconds):
    """Return seconds as HH:MM:SS, rounded down."""
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("audio", help="audio file to transcribe")
parser.add_argument("--speakers", action="store_true", help="label who is speaking")
parser.add_argument("--timestamps", action="store_true", help="start each line with its time in the recording")
parser.add_argument("--json", action="store_true", help="print each word with its times and any speaker, as JSON")
parser.add_argument("--language", default=LANGUAGE, help=f'language code, such as "fr" (default: {LANGUAGE})')
parser.add_argument("--clean", action="store_true", help='drop filler words, such as "um" and "you know", and repeats')
args = parser.parse_args()

processor = AutoProcessor.from_pretrained(MODEL_ID)
audio = load_audio(args.audio, sampling_rate=SAMPLE_RATE)
try:
    # Before the model loads, so a wrong language code is reported in a second or two
    inputs = processor.apply_transcription_request(
        audio, language=args.language, transcript_mode="clean" if args.clean else "verbatim"
    )
except TemplateError as problem:
    sys.exit(tidy.language_error(args.language, problem, "Change --language, or TRANSCRIBE_LANGUAGE if you set it."))
model = AutoModelForSpeechSeq2Seq.from_pretrained(MODEL_ID, device_map="auto")
inputs = inputs.to(model.device, dtype=model.dtype)

if not (args.speakers or args.timestamps or args.json):
    outputs = model.generate(**inputs)
    print(processor.decode(outputs, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])[0])
    sys.exit()

outputs = model.generate(**inputs, return_alignment_logits=True)
timed = processor.align_word_timestamps(
    processor.decode(outputs.sequences, skip_special_tokens=True),
    outputs.alignment_logits,
    inputs["attention_mask"],
    language=args.language,
    audio_chunk_index=inputs["audio_chunk_index"],
)[0]
if args.speakers and not args.json:
    print(f"{timed['text']}\n\nFinding speakers...\n", file=sys.stderr, flush=True)
if timed["unaligned_words"]:
    print(f"Left out, no timing found: {timed['unaligned_words']}", file=sys.stderr)

# The speech model and its output are done with. On a long recording they hold most of the Mac's graphics memory,
# and the speaker model then runs so short of it that a 45-minute call did not finish in 30 minutes
device = torch.device(model.device)
del model, inputs, outputs
gc.collect()
if device.type == "mps":
    torch.mps.empty_cache()
turns = find_speaker_turns(audio, device) if args.speakers else []
if args.json:
    names = name_speakers(timed["chunks"], turns) if args.speakers else [""] * len(timed["chunks"])
    words = [
        {
            "text": word["text"].strip(),
            "start": float(word["timestamp"][0]),
            "end": float(word["timestamp"][1]),
            "speaker": name,
        }
        for word, name in zip(timed["chunks"], names, strict=True)
    ]
    print(json.dumps(words))
    sys.exit()

if args.speakers:
    lines = [(start, f"{name}: {text}") for start, name, text in label_speakers(timed["chunks"], turns)]
else:
    lines = split_sentences(timed["chunks"])

for start, text in lines:
    print(f"[{format_time(start)}] {text}" if args.timestamps else text)
