"""Replay sermon clips and sentence pairs through the caption pipeline.

Speech word error rate counts only when a real recognizer hears a local wav
and that clip has a reference transcript. Sentence pairs measure translation.
They use a known transcript, so they are not a speech score.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
import json
import logging
from pathlib import Path
import secrets
import time
import wave
import zlib

import numpy as np

from app.audio import SAMPLE_RATE, float_to_pcm16, pcm16_to_float
from app.captions import Transcript, Word
from app.glossary import Glossary
from app.paths import FIXTURE_DIR, SERMON_DIR
from app.pipeline import PipelineConfig, SessionPipeline
from app.store import MemoryRepository
from app.stt import GoogleRecognizer, SonioxRecognizer, WhisperRecognizer, speech_model_label
from app.translator import GeminiTranslator, VllmTranslator
from eval.scoring import chrf, mean, percentile, wer_micro

logger = logging.getLogger(__name__)

MANIFEST = FIXTURE_DIR / "manifest.json"
SENTENCES = FIXTURE_DIR / "sentences.json"
P50_TARGET_MS = 3000.0
P95_TARGET_MS = 5000.0
REAL_RECOGNIZERS = (WhisperRecognizer, GoogleRecognizer, SonioxRecognizer)
REAL_TRANSLATORS = (GeminiTranslator, VllmTranslator)


def speech_can_score(recognizer, score_speech: bool | None) -> bool:
    if score_speech is not None:
        return score_speech
    return isinstance(recognizer, REAL_RECOGNIZERS)


def translation_can_score(translator) -> bool:
    if getattr(translator, "development", False):
        return False
    if isinstance(translator, REAL_TRANSLATORS):
        return True
    return bool(getattr(translator, "score_translation", False))


def translator_label(translator) -> str:
    if isinstance(translator, GeminiTranslator):
        return f"Gemini {translator.model}"
    if isinstance(translator, VllmTranslator):
        return translator.model
    if getattr(translator, "development", False):
        return "Development translator"
    return type(translator).__name__


class KnownTranscriptRecognizer:
    """Returns the fixture words for audio this runner synthesized. It is not a speech model."""

    def __init__(self) -> None:
        self.segments: list[tuple[np.ndarray, np.ndarray, list[str], float]] = []
        self.calls = 0
        self.loaded = True

    def ensure_loaded(self) -> None:
        self.loaded = True

    def add(self, audio: np.ndarray, words: list[str], speech_seconds: float) -> None:
        del speech_seconds
        fed = pcm16_to_float(float_to_pcm16(np.asarray(audio, dtype=np.float32)))
        # accept_pcm quantizes again, so the buffer the recognizer sees is one step further.
        heard = pcm16_to_float(float_to_pcm16(fed))
        self.segments.append((heard, fed, list(words), len(heard) / SAMPLE_RATE))

    def transcribe(self, audio, language: str, hotwords: str | None = None) -> Transcript:
        del language, hotwords
        self.calls += 1
        piece = np.asarray(audio, dtype=np.float32)
        if piece.size < int(SAMPLE_RATE * 0.2):
            return Transcript([])
        for heard, _fed, words, speech_seconds in self.segments:
            shift = _shift(heard, piece)
            if shift is None or not words:
                continue
            return Transcript(_words_between(words, speech_seconds, shift, len(piece) / SAMPLE_RATE))
        return Transcript([])


def load_wav(path: Path) -> np.ndarray:
    """16 kHz mono float audio. A stereo file keeps the first channel."""
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        raw = handle.readframes(handle.getnframes())
    audio = _decode_pcm(raw, width)
    if channels > 1 and audio.size:
        usable = audio.size - (audio.size % channels)
        audio = audio[:usable].reshape(-1, channels)[:, 0]
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    if rate != SAMPLE_RATE and audio.size:
        target = max(1, int(round(audio.size / rate * SAMPLE_RATE)))
        audio = np.interp(np.linspace(0, audio.size - 1, target), np.arange(audio.size), audio).astype(np.float32)
    return audio


async def run_evaluation(
    *,
    recognizer,
    translator,
    glossary: Glossary,
    pace: bool = True,
    score_speech: bool | None = None,
    config: PipelineConfig | None = None,
    sermon_dir: Path | None = None,
    manifest_path: Path | None = None,
    sentences_path: Path | None = None,
    include_sentences: bool = True,
    include_behavior: bool = True,
    include_sermons: bool = True,
    progress=None,
) -> dict:
    base = config or PipelineConfig()
    pipeline_config = replace(base, capture_stall_seconds=max(base.capture_stall_seconds, 120.0))
    sermons = Path(sermon_dir) if sermon_dir is not None else SERMON_DIR
    manifest = json.loads(Path(manifest_path or MANIFEST).read_text(encoding="utf-8"))
    capable = speech_can_score(recognizer, score_speech)
    translate_scored = translation_can_score(translator)
    repository = MemoryRepository()
    speech_clips = []
    speed_samples: list[dict] = []
    translation_cases = []

    if include_sermons:
        for clip in manifest["clips"]:
            if clip.get("kind") != "sermon":
                continue
            _note(progress, f"Speech: {clip['id']}")
            loaded = _load_sermon(clip, sermons)
            if loaded["status"] != "ready":
                speech_clips.append(loaded)
                continue
            if not capable:
                speech_clips.append(
                    {
                        "id": clip["id"],
                        "status": "skipped",
                        "reason": "This recognizer cannot score speech.",
                        "language": loaded["language"],
                        "tags": loaded["tags"],
                    }
                )
                continue
            try:
                played = await _play(
                    recognizer,
                    translator,
                    glossary,
                    pipeline_config,
                    repository,
                    loaded["language"],
                    load_wav(loaded["wav"]),
                    pace,
                )
            except Exception:
                logger.exception("eval clip %s failed", clip["id"])
                speech_clips.append(
                    {
                        "id": clip["id"],
                        "status": "error",
                        "reason": "The recognizer failed on this clip.",
                        "language": loaded["language"],
                        "tags": loaded["tags"],
                    }
                )
                continue
            row = _speech_row(clip["id"], loaded, played)
            speech_clips.append(row)
            for sample in row["caption_ms"]:
                speed_samples.append({"id": clip["id"], "caption_ms": sample})
            if loaded["reference_translation"]:
                translation_cases.append(
                    _translation_row(
                        clip["id"],
                        loaded["reference_translation"],
                        played["translation"],
                        translate_scored,
                        tags=loaded["tags"],
                        source="sermon",
                    )
                )

    if include_sentences:
        payload = json.loads(Path(sentences_path or SENTENCES).read_text(encoding="utf-8"))
        for case in payload["cases"]:
            _note(progress, f"Translation: {case['id']}")
            try:
                played = await _play_case(case, translator, glossary, pipeline_config, repository, pace)
            except Exception:
                logger.exception("eval sentence %s failed", case["id"])
                translation_cases.append(
                    {
                        "id": case["id"],
                        "status": "error",
                        "reason": "The sentence could not be translated.",
                        "chrf": None,
                        "source": "sentences",
                        "tags": case.get("tags") or [],
                    }
                )
                continue
            if case.get("expect") == "suppressed":
                translation_cases.append(
                    {
                        "id": case["id"],
                        "status": "suppressed" if played["suppressed"] else "missed",
                        "hypothesis": played["listener"],
                        "chrf": None,
                        "source": "sentences",
                        "tags": case.get("tags") or [],
                    }
                )
                continue
            for index, turn in enumerate(played["turns"], start=1):
                row = _translation_row(
                    case["id"] if len(played["turns"]) == 1 else f"{case['id']}-{index}",
                    turn["reference"],
                    turn["hypothesis"],
                    translate_scored,
                    tags=case.get("tags") or [],
                    source="sentences",
                )
                row["original"] = turn.get("original") or ""
                translation_cases.append(row)

    behavior = []
    if include_behavior:
        for clip in manifest["clips"]:
            if clip.get("kind") != "behavior":
                continue
            _note(progress, f"Check: {clip['id']}")
            behavior.append(
                await _behavior_clip(clip, recognizer, translator, glossary, pipeline_config, repository, pace)
            )

    ran = [row for row in speech_clips if row.get("status") == "ran"]
    speech_scored = capable and bool(ran)
    pairs = [(row["reference"], row["hypothesis"]) for row in ran] if speech_scored else []
    by_language = {}
    for language in ("en", "id"):
        chosen = [row for row in ran if row.get("language") == language] if speech_scored else []
        by_language[language] = _round(wer_micro([(row["reference"], row["hypothesis"]) for row in chosen]))
    switched = [row for row in ran if "code-switch" in (row.get("tags") or [])] if speech_scored else []
    scored_translations = [row["chrf"] for row in translation_cases if translate_scored and row.get("chrf") is not None]
    samples = [row["caption_ms"] for row in speed_samples]
    speed_scored = speech_scored and bool(samples)
    p50 = percentile(samples, 0.50) if speed_scored else None
    p95 = percentile(samples, 0.95) if speed_scored else None
    passed = bool(
        pace and speed_scored and p50 is not None and p95 is not None and p50 <= P50_TARGET_MS and p95 <= P95_TARGET_MS
    )
    return {
        "speech": {
            "scored": speech_scored,
            "engine": speech_model_label(recognizer),
            "wer": _round(wer_micro(pairs)) if speech_scored else None,
            "by_language": by_language,
            "code_switch": _round(wer_micro([(row["reference"], row["hypothesis"]) for row in switched])) if speech_scored else None,
            "clips": [_public_speech(row, speech_scored) for row in speech_clips],
        },
        "speed": {
            "scored": speed_scored,
            "p50_ms": _round(p50, 1),
            "p95_ms": _round(p95, 1),
            "samples": len(samples) if speed_scored else 0,
            "clip_ids": [row["id"] for row in speed_samples] if speed_scored else [],
            "pass": passed,
            "paced": pace,
            "target_p50_ms": P50_TARGET_MS,
            "target_p95_ms": P95_TARGET_MS,
        },
        "translation": {
            "scored": translate_scored and bool(scored_translations),
            "engine": translator_label(translator),
            "chrf": _round(mean(scored_translations)) if translate_scored else None,
            "cases": translation_cases,
        },
        "behavior": behavior,
        "glossary_check": _glossary_check(glossary),
    }


def _public_speech(row: dict, speech_scored: bool) -> dict:
    published = {
        "id": row["id"],
        "status": row["status"],
        "language": row.get("language"),
        "tags": row.get("tags") or [],
    }
    if row.get("reason"):
        published["reason"] = row["reason"]
    if row["status"] == "ran" and speech_scored:
        published["wer"] = row.get("wer")
        published["hypothesis"] = row.get("hypothesis") or ""
        published["reference"] = row.get("reference") or ""
        published["caption_ms"] = row.get("caption_ms") or []
    return published


def _speech_row(clip_id: str, loaded: dict, played: dict) -> dict:
    hypothesis = played["original"]
    reference = loaded["reference"]
    value = wer_micro([(reference, hypothesis)])
    return {
        "id": clip_id,
        "status": "ran",
        "language": loaded["language"],
        "tags": loaded["tags"],
        "wer": _round(value),
        "hypothesis": hypothesis,
        "reference": reference,
        "caption_ms": [round(sample, 1) for sample in played["caption_ms"]],
    }


def _translation_row(case_id: str, reference: str, hypothesis: str, scored: bool, *, tags: list, source: str) -> dict:
    value = chrf(reference, hypothesis) if scored and reference else None
    return {
        "id": case_id,
        "status": "ran",
        "source": source,
        "tags": tags,
        "chrf": _round(value),
        "hypothesis": hypothesis,
        "reference": reference if scored else "",
    }


def _load_sermon(clip: dict, sermon_dir: Path) -> dict:
    language = clip.get("language") or "en"
    tags = list(clip.get("tags") or [])
    base = {"id": clip["id"], "language": language, "tags": tags}
    wav = sermon_dir / f"{clip['id']}.sermon.wav"
    meta_path = sermon_dir / f"{clip['id']}.json"
    if not wav.is_file():
        return {**base, "status": "blocked", "reason": "Sermon audio has not been added."}
    if not meta_path.is_file():
        return {**base, "status": "blocked", "reason": "Reference transcript has not been added."}
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {**base, "status": "blocked", "reason": "Reference transcript could not be read."}
    reference = str(meta.get("reference_transcript") or "").strip()
    if not reference:
        return {**base, "status": "blocked", "reason": "Reference transcript is empty."}
    return {
        **base,
        "status": "ready",
        "wav": wav,
        "language": meta.get("language") or language,
        "tags": list(meta.get("tags") or tags),
        "reference": reference,
        "reference_translation": str(meta.get("reference_translation") or "").strip(),
    }


async def _play_case(case: dict, translator, glossary: Glossary, config: PipelineConfig, repository, pace: bool) -> dict:
    recognizer = KnownTranscriptRecognizer()
    pieces = []
    gap = np.zeros(int(SAMPLE_RATE * (config.hangover_seconds + max(config.reading_gap_seconds, config.carry_quiet_seconds) + 0.4)), dtype=np.float32)
    for turn in case["turns"]:
        words = str(turn["text"]).split()
        speech = _speech_noise(float(turn.get("speech_seconds") or 3), zlib.crc32(str(turn["text"]).encode("utf-8")))
        recognizer.add(speech, words, len(speech) / SAMPLE_RATE)
        pieces.append(recognizer.segments[-1][1])
        pieces.append(gap)
    audio = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
    names = list(case.get("do_not_translate") or [])
    played = await _play(
        recognizer,
        translator,
        glossary.merged(names),
        config,
        repository,
        case.get("language") or "en",
        audio,
        pace,
    )
    turns = []
    originals = [line["original"] for line in played["lines"]]
    translations = [line["listener"] for line in played["lines"]]
    if len(case["turns"]) == 1:
        turns.append(
            {
                "reference": str(case["turns"][0].get("reference_translation") or ""),
                "hypothesis": played["translation"],
                "original": played["original"],
            }
        )
    else:
        for index, turn in enumerate(case["turns"]):
            turns.append(
                {
                    "reference": str(turn.get("reference_translation") or ""),
                    "hypothesis": translations[index] if index < len(translations) else "",
                    "original": originals[index] if index < len(originals) else "",
                }
            )
    return {
        "turns": turns,
        "suppressed": bool(played["suppressed"]),
        "listener": played["translation"],
    }


async def _behavior_clip(clip, recognizer, translator, glossary, config, repository, pace: bool) -> dict:
    if "silence" in (clip.get("tags") or []):
        audio = np.zeros(SAMPLE_RATE * 5, dtype=np.float32)
    else:
        count = SAMPLE_RATE * 4
        audio = (0.2 * np.sin(2 * np.pi * 440 * np.arange(count) / SAMPLE_RATE)).astype(np.float32)
    calls_before = getattr(recognizer, "calls", None)
    played = await _play(recognizer, translator, glossary, config, repository, clip.get("language") or "en", audio, pace)
    calls_after = getattr(recognizer, "calls", None)
    calls = None if calls_before is None or calls_after is None else calls_after - calls_before
    return {
        "id": clip["id"],
        "status": "ran",
        "tags": clip.get("tags") or [],
        "empty": played["original"] == "",
        "banner": played["banner"],
        "recognizer_calls": calls,
    }


async def _play(recognizer, translator, glossary, config, repository, language: str, audio: np.ndarray, pace: bool) -> dict:
    document = {
        "id": f"eval-{language}-{secrets.token_hex(4)}",
        "speaker_language": language,
        "status": "ready",
        "banner": "",
        "seq": 0,
        "lines": [],
        "provisional": None,
        "line_counter": 0,
        "metrics": {},
        "development_translator": bool(getattr(translator, "development", False)),
        "voice": False,
    }
    pipeline = SessionPipeline(document, repository, recognizer, translator, glossary, config)
    marks: list[tuple[float, float]] = []
    caption_ms: dict[str, float] = {}
    banners: list[str] = []
    original_finish = pipeline._finish_final
    original_status = pipeline._set_status

    async def finish(line, endpoint_at, stt_ms, epoch):
        await original_finish(line, endpoint_at, stt_ms, epoch)
        end = _wall_at(marks, line.t1)
        if end is None:
            return
        caption_ms[line.id] = max(0.0, (time.monotonic() - end) * 1000)

    async def status(name: str, banner: str):
        banners.append(banner or "")
        await original_status(name, banner)

    pipeline._finish_final = finish
    pipeline._set_status = status
    await pipeline.start()
    try:
        await _feed(pipeline, audio, pace, marks)
        await pipeline.idle()
        if pipeline._carry:
            await pipeline._flush_held_sentence()
            await pipeline.idle()
        lines = [dict(line) for line in pipeline.doc["lines"] if line.get("state") == "final" and not line.get("hidden")]
    finally:
        await pipeline.stop()
    originals = [str(line.get("original") or "").strip() for line in lines if str(line.get("original") or "").strip()]
    listeners = [str(line.get("listener_translation") or "").strip() for line in lines if str(line.get("listener_translation") or "").strip()]
    useful_banner = next((banner for banner in reversed(banners) if banner and banner != "No audio from the operator microphone"), "")
    return {
        "lines": [
            {
                "id": line.get("id"),
                "original": line.get("original") or "",
                "listener": line.get("listener_translation") or "",
                "suppressed": bool(line.get("suppressed")),
            }
            for line in lines
        ],
        "original": " ".join(originals),
        "translation": " ".join(listeners),
        "suppressed": any(line.get("suppressed") for line in lines),
        "caption_ms": [caption_ms[line["id"]] for line in lines if line.get("id") in caption_ms],
        "banner": useful_banner or (pipeline.doc.get("banner") or ""),
    }


async def _feed(pipeline, audio: np.ndarray, pace: bool, marks: list[tuple[float, float]]) -> None:
    started = time.monotonic()
    cursor = 0.0
    view = np.asarray(audio, dtype=np.float32)
    chunk = 1600
    for start in range(0, len(view), chunk):
        piece = view[start : start + chunk]
        await pipeline.accept_pcm(float_to_pcm16(piece))
        cursor += len(piece) / SAMPLE_RATE
        marks.append((pipeline.session_time, time.monotonic()))
        if pace:
            delay = started + cursor - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)


def _glossary_check(glossary: Glossary) -> dict:
    text = "Grace Church is full of grace"
    book = glossary.merged(["Grace Church"])
    protected = book.protect(text, "en")
    restored, missing = book.restore(protected.text, protected)
    return {"input": text, "output": restored, "missing": missing}


def _speech_noise(seconds: float, seed: int) -> np.ndarray:
    count = max(1, int(SAMPLE_RATE * seconds))
    rng = np.random.default_rng(seed)
    return rng.uniform(-0.25, 0.25, count).astype(np.float32)


def _pcm16(audio: np.ndarray) -> np.ndarray:
    return np.clip(np.round(np.asarray(audio, dtype=np.float32) * 32767), -32768, 32767).astype("<i2")


def _shift(master: np.ndarray, piece: np.ndarray) -> float | None:
    """Seconds to add to a word's master time so it lines up with this buffer."""
    if piece.size < 80 or master.size < 80:
        return None
    window = min(480, int(master.size), int(piece.size))
    master_in_piece = _find_pcm(_pcm16(piece), _pcm16(master[:window]))
    if master_in_piece is not None:
        return master_in_piece / SAMPLE_RATE
    piece_in_master = _find_pcm(_pcm16(master), _pcm16(piece[:window]))
    if piece_in_master is not None:
        return -piece_in_master / SAMPLE_RATE
    return None


def _find_pcm(hay: np.ndarray, needle: np.ndarray) -> int | None:
    raw_hay = hay.tobytes()
    raw_needle = needle.tobytes()
    start = 0
    while start < len(raw_hay):
        found = raw_hay.find(raw_needle, start)
        if found < 0:
            return None
        if found % 2 == 0:
            return found // 2
        start = found + 1
    return None


def _words_between(words: list[str], speech_seconds: float, shift: float, duration: float) -> list[Word]:
    if not words:
        return []
    chosen = []
    for index, word in enumerate(words):
        word_start = speech_seconds * index / len(words) + shift
        word_end = speech_seconds * (index + 1) / len(words) + shift
        if word_end <= 0.02 or word_start >= duration - 0.02:
            continue
        chosen.append(Word(word, start=max(0.0, word_start), end=max(0.01, word_end)))
    return chosen


def _decode_pcm(raw: bytes, width: int) -> np.ndarray:
    if width == 2:
        return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if width == 1:
        return (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    if width == 4:
        return np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    if width == 3:
        buffer = np.frombuffer(raw, dtype=np.uint8)
        usable = buffer.size - (buffer.size % 3)
        rows = buffer[:usable].reshape(-1, 3).astype(np.int32)
        values = rows[:, 0] | (rows[:, 1] << 8) | (rows[:, 2] << 16)
        values = np.where(values >= 0x800000, values - 0x1000000, values)
        return values.astype(np.float32) / 8388608.0
    raise ValueError("This wav uses a sample width the eval harness cannot read.")


def _wall_at(marks: list[tuple[float, float]], audio_time: float) -> float | None:
    if not marks:
        return None
    for session_time, wall in marks:
        if session_time + 1e-3 >= audio_time:
            return wall
    return marks[-1][1]


def _note(progress, message: str) -> None:
    if progress is not None:
        progress(message)


def _round(value, digits: int = 4):
    if value is None:
        return None
    return round(float(value), digits)
