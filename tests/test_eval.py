from __future__ import annotations

import json
from pathlib import Path
import wave

import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient

from app.captions import Transcript, Word
from app.glossary import Glossary
from app.paths import FIXTURE_DIR, GLOSSARY_PATH
from app.pipeline import PipelineConfig
from app.stt import ScriptedRecognizer
from app.translator import GlossaryTranslator
from eval.runner import load_wav, run_evaluation
from eval.scoring import mean, percentile, wer, wer_normalized
from tests.church import make_app, sign_in

SHORT = PipelineConfig(
    hangover_seconds=0.25,
    decode_interval_seconds=0.2,
    reading_gap_seconds=0.4,
    carry_quiet_seconds=0.4,
    provisional_debounce_seconds=0.01,
    worship_seconds=1.2,
    capture_stall_seconds=30,
    min_decode_seconds=0.15,
    max_hold_seconds=8.0,
)


def test_normalized_word_error_ignores_case_and_punctuation():
    assert wer("Hello,", "hello") == 1
    assert wer_normalized("Hello,", "hello") == 0
    assert wer_normalized("hello world", "hello word") == 0.5
    assert mean([1.0, 3.0]) == 2
    assert percentile([10, 20, 30, 40], 0.5) == 20
    assert percentile([10, 20], 0.95) == 20
    assert percentile([], 0.95) is None


def test_load_wav_keeps_the_first_channel_and_resamples(tmp_path):
    target = tmp_path / "stereo-probe.wav"
    left = (np.linspace(-0.2, 0.2, 8000)).astype(np.float32)
    right = np.zeros(8000, dtype=np.float32)
    stereo = np.column_stack([left, right]).reshape(-1)
    ints = np.clip(stereo * 32767, -32768, 32767).astype("<i2")
    with wave.open(str(target), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(8000)
        handle.writeframes(ints.tobytes())
    audio = load_wav(target)
    assert audio.shape == (16000,)
    assert audio[0] < 0
    assert audio[-1] > 0


class FixedRecognizer:
    def __init__(self, words: list[str]):
        self.words = words
        self.calls = 0
        self.loaded = True

    def ensure_loaded(self) -> None:
        return None

    def transcribe(self, audio, language: str, hotwords: str | None = None) -> Transcript:
        del language, hotwords
        self.calls += 1
        duration = len(audio) / 16000
        if duration < 0.2 or not self.words:
            return Transcript([])
        step = duration / len(self.words)
        return Transcript([Word(word, start=index * step, end=(index + 1) * step) for index, word in enumerate(self.words)])


def _wav(path: Path, seconds: float, amplitude: float) -> None:
    count = int(16000 * seconds)
    if amplitude == 0:
        audio = np.zeros(count, dtype=np.float32)
    else:
        audio = np.random.default_rng(3).uniform(-amplitude, amplitude, count).astype(np.float32)
    ints = np.clip(audio * 32767, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(ints.tobytes())


def _manifest(ids: list[str]) -> dict:
    return {"clips": [{"id": item, "kind": "sermon", "language": "en", "tags": ["speech", "english"]} for item in ids]}


@pytest.mark.asyncio
async def test_a_sermon_clip_stays_blocked_until_audio_and_reference_exist(tmp_path):
    sermons = tmp_path / "sermons"
    sermons.mkdir()
    _wav(sermons / "missing-ref.sermon.wav", 0.4, 0.2)
    _wav(sermons / "empty-ref.sermon.wav", 0.4, 0.2)
    (sermons / "empty-ref.json").write_text(json.dumps({"reference_transcript": "  ", "language": "en"}), encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(_manifest(["missing-wav", "missing-ref", "empty-ref"])), encoding="utf-8")
    report = await run_evaluation(
        recognizer=FixedRecognizer(["hello"]),
        translator=GlossaryTranslator(),
        glossary=Glossary.load(GLOSSARY_PATH),
        pace=False,
        score_speech=True,
        config=SHORT,
        sermon_dir=sermons,
        manifest_path=manifest,
        include_sentences=False,
        include_behavior=False,
    )
    reasons = {clip["id"]: clip["reason"] for clip in report["speech"]["clips"]}
    assert reasons["missing-wav"] == "Sermon audio has not been added."
    assert reasons["missing-ref"] == "Reference transcript has not been added."
    assert reasons["empty-ref"] == "Reference transcript is empty."
    assert report["speech"]["scored"] is False
    assert report["speech"]["wer"] is None


@pytest.mark.asyncio
async def test_speech_is_scored_only_when_the_run_opts_in(tmp_path):
    sermons = tmp_path / "sermons"
    sermons.mkdir()
    speech = np.random.default_rng(5).uniform(-0.25, 0.25, 16000).astype(np.float32)
    silence = np.zeros(16000, dtype=np.float32)
    audio = np.concatenate([speech, silence])
    ints = np.clip(audio * 32767, -32768, 32767).astype("<i2")
    with wave.open(str(sermons / "heard.sermon.wav"), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(ints.tobytes())
    (sermons / "heard.json").write_text(
        json.dumps({"language": "en", "tags": ["speech", "english"], "reference_transcript": "hello world"}),
        encoding="utf-8",
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(_manifest(["heard"])), encoding="utf-8")
    glossary = Glossary.load(GLOSSARY_PATH)
    withheld = await run_evaluation(
        recognizer=FixedRecognizer(["hello", "word"]),
        translator=GlossaryTranslator(),
        glossary=glossary,
        pace=False,
        config=SHORT,
        sermon_dir=sermons,
        manifest_path=manifest,
        include_sentences=False,
        include_behavior=False,
    )
    assert withheld["speech"]["scored"] is False
    assert withheld["speech"]["wer"] is None
    assert withheld["speech"]["clips"][0]["status"] == "skipped"
    assert "wer" not in withheld["speech"]["clips"][0]

    scored = await run_evaluation(
        recognizer=FixedRecognizer(["hello", "word"]),
        translator=GlossaryTranslator(),
        glossary=glossary,
        pace=False,
        score_speech=True,
        config=SHORT,
        sermon_dir=sermons,
        manifest_path=manifest,
        include_sentences=False,
        include_behavior=False,
    )
    assert scored["speech"]["scored"] is True
    assert scored["speech"]["wer"] == pytest.approx(0.5)
    assert scored["speech"]["by_language"]["en"] == pytest.approx(0.5)
    assert scored["speech"]["clips"][0]["hypothesis"].casefold() == "hello word"
    assert scored["speed"]["clip_ids"] == ["heard"]


@pytest.mark.asyncio
async def test_silence_is_not_part_of_the_speed_sample(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "clips": [
                    {"id": "silence-5s", "kind": "behavior", "language": "en", "tags": ["silence"], "expect": "empty"},
                    {"id": "tone-music", "kind": "behavior", "language": "en", "tags": ["music", "singing"], "expect": "empty-or-worship"},
                ]
            }
        ),
        encoding="utf-8",
    )
    report = await run_evaluation(
        recognizer=ScriptedRecognizer([]),
        translator=GlossaryTranslator(),
        glossary=Glossary.load(GLOSSARY_PATH),
        pace=False,
        config=SHORT,
        manifest_path=manifest,
        sermon_dir=tmp_path / "sermons",
        include_sentences=False,
        include_sermons=False,
    )
    assert report["speed"]["samples"] == 0
    assert report["speed"]["clip_ids"] == []
    assert report["speed"]["scored"] is False
    silence = next(clip for clip in report["behavior"] if clip["id"] == "silence-5s")
    tone = next(clip for clip in report["behavior"] if clip["id"] == "tone-music")
    assert silence["empty"] is True
    assert silence["recognizer_calls"] == 0
    assert tone["empty"] is True
    assert tone["banner"] == "Worship"


class ReferenceTranslator:
    development = False
    score_translation = True

    async def translate(self, request):
        del request
        return "Selamat pagi.", []


@pytest.mark.asyncio
async def test_translation_score_follows_the_translator(tmp_path):
    sentences = tmp_path / "sentences.json"
    sentences.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "id": "morning",
                        "language": "en",
                        "tags": ["fast"],
                        "turns": [
                            {
                                "text": "Good morning church.",
                                "speech_seconds": 1.2,
                                "reference_translation": "Selamat pagi.",
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    glossary = Glossary.load(GLOSSARY_PATH)
    withheld = await run_evaluation(
        recognizer=ScriptedRecognizer([]),
        translator=GlossaryTranslator(),
        glossary=glossary,
        pace=False,
        config=SHORT,
        sentences_path=sentences,
        include_sermons=False,
        include_behavior=False,
    )
    assert withheld["translation"]["scored"] is False
    assert withheld["translation"]["chrf"] is None
    assert "Good" in withheld["translation"]["cases"][0]["original"]

    scored = await run_evaluation(
        recognizer=ScriptedRecognizer([]),
        translator=ReferenceTranslator(),
        glossary=glossary,
        pace=False,
        config=SHORT,
        sentences_path=sentences,
        include_sermons=False,
        include_behavior=False,
    )
    assert scored["translation"]["scored"] is True
    assert scored["translation"]["chrf"] == pytest.approx(1)
    assert scored["translation"]["cases"][0]["hypothesis"] == "Selamat pagi."


@pytest.mark.asyncio
async def test_a_long_reading_is_suppressed_and_known_words_survive(tmp_path):
    report = await run_evaluation(
        recognizer=ScriptedRecognizer([]),
        translator=GlossaryTranslator(),
        glossary=Glossary.load(GLOSSARY_PATH),
        pace=False,
        config=SHORT,
        sentences_path=FIXTURE_DIR / "sentences.json",
        sermon_dir=tmp_path / "empty",
        include_sermons=False,
        include_behavior=False,
    )
    cases = {item["id"]: item for item in report["translation"]["cases"]}
    assert cases["en-reading"]["status"] == "suppressed"
    assert "Firman sedang dibacakan" in cases["en-reading"]["hypothesis"]
    assert "Holy" in cases["en-glossary"]["original"]
    assert "congregation." in cases["en-glossary"]["original"]
    assert "stop." in cases["en-runon"]["original"]
    assert "works." in cases["en-correction-1"]["original"]
    assert "faith." in cases["en-correction-2"]["original"]
    assert report["translation"]["scored"] is False


@pytest.mark.asyncio
async def test_only_an_admin_can_read_the_evaluation():
    app = await make_app([])
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as admin:
        anon = await admin.get("/api/admin/eval")
        assert anon.status_code == 401
        await sign_in(admin, onboard=False)
        created = await admin.post("/api/admin/users", json={"username": "pulpit", "password": "pulpit-pass"})
        assert created.status_code == 200
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as operator:
            await sign_in(operator, "pulpit", "pulpit-pass", onboard=False)
            refused = await operator.get("/api/admin/eval")
            assert refused.status_code == 403
            refused_page = await operator.get("/eval", follow_redirects=False)
            assert refused_page.status_code == 303
        idle = await admin.get("/api/admin/eval")
        assert idle.status_code == 200
        assert idle.json()["status"] == "idle"
        assert idle.json()["report"] is None
        page = await admin.get("/eval")
        assert page.status_code == 200
        assert "Evaluation" in page.text
        app.state.eval_job["status"] = "running"
        conflict = await admin.post("/api/admin/eval")
        assert conflict.status_code == 409


@pytest.mark.asyncio
async def test_an_evaluation_waits_until_no_service_is_live():
    app = await make_app(["Hello"])
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as admin:
        await sign_in(admin)
        created = await admin.post("/api/sessions", json={"speaker_language": "en", "name": "Sunday"})
        assert created.status_code == 200, created.text
        started = await admin.post(f"/api/sessions/{created.json()['id']}/start")
        assert started.status_code == 200, started.text
        refused = await admin.post("/api/admin/eval")
        assert refused.status_code == 409
        assert "live" in refused.json()["detail"]
        assert app.state.eval_job["status"] != "running"
        await app.state.director.shutdown()
