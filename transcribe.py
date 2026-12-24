# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "transformers[torch,audio] @ git+https://github.com/huggingface/transformers@39bae62e69e3d9414f6bbe397c6c7feddd8efeb7",
#   "torchcodec",
# ]
# ///
"""Transcribe an audio file locally with Cohere Transcribe 2 Nano."""
import argparse
import gc
import itertools
import json
import os
import sys

import torch
from jinja2 import TemplateError
from transformers import AutoModelForAudioFrameClassification, AutoModelForSpeechSeq2Seq, AutoProcessor
from transformers.audio_utils import load_audio

import tidy

MODEL_ID = "CohereLabs/cohere-transcribe-2.0-nano"
SPEAKER_MODEL_ID = "nvidia/Nemotron-3-Diarization"
LANGUAGE = os.environ.get("TRANSCRIBE_LANGUAGE") or "en"  # live.py passes on what .env sets
SAMPLE_RATE = 16000
SPEAKER_CHUNK = (340, 40)  # what the speaker model hears at a time and how far it looks ahead, in 80 ms steps
SPEAKER_FRAME = 0.01  # seconds of sound for each of its answers


def find_speaker_turns(audio, device):
    """Return (start, end, speaker) for each stretch of speech, in seconds. Finds up to 8 speakers."""
    processor = AutoProcessor.from_pretrained(SPEAKER_MODEL_ID)
    model = AutoModelForAudioFrameClassification.from_pretrained(SPEAKER_MODEL_ID).to(device)
    # A long recording in one go needs several times the memory, so it goes through in chunks, as live audio would
    processor.streaming_modes = {"long": SPEAKER_CHUNK}
    processor.set_streaming_mode("long")
    heard, cache = [], None  # the cache is how the model knows a voice from an earlier chunk
    start = frames = 0
    last = False
    while not last:
        first = not heard
        size = processor.num_samples_first_audio_chunk if first else processor.num_samples_per_audio_chunk
        last = start + size >= len(audio)
        inputs = processor(
            audio[start : start + size],
            sampling_rate=SAMPLE_RATE,
            is_streaming=True,
            is_first_audio_chunk=first,
            is_last_audio_chunk=last,
        ).to(device, dtype=model.dtype)
        with torch.inference_mode():
            outputs = model(**inputs, speaker_cache=cache)
        cache = outputs.speaker_cache
        heard.append(outputs.logits[0].sigmoid().cpu())
        frames += processor.num_mel_frames_per_step
        start = processor.audio_chunk_start(frames)

    # One speaker at a time: the likeliest in each frame, or -1 where the model hears nobody
    chance, speakers = torch.cat(heard).max(dim=1)
    speakers[chance <= 0.5] = -1
    turns, position = [], 0
    for speaker, stretch in itertools.groupby(speakers.tolist()):
        end = position + len(list(stretch))
        if speaker >= 0:
            turns.append((position * SPEAKER_FRAME, end * SPEAKER_FRAME, speaker))
        position = end
    return turns


def name_speakers(words, turns):
    """Return a name such as "Speaker 1" for each word, from the turn nearest its midpoint."""
    if not turns:  # the speaker model can hear nobody in faint speech that still has words
        return ["Speaker 1"] * len(words)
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
# which can leave the speaker model so short of it that it takes many times longer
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
