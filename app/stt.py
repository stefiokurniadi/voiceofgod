from __future__ import annotations

from dataclasses import dataclass
import base64
import inspect
import json
import logging
import queue
import threading
import time

import httpx
import numpy as np

from app.audio import SAMPLE_RATE, float_to_pcm16
from app.captions import Transcript, Word

logger = logging.getLogger(__name__)

HALLUCINATIONS = {
    "thanks for watching",
    "thank you for watching",
    "thanks for listening",
    "please subscribe",
    "please subscribe to my channel",
    "subtitles by the amara.org community",
    "amara.org",
    "www.amara.org",
    "mbc 뉴스",
    "ご視聴ありがとうございました",
    "music",
    "applause",
    "[music]",
    "[applause]",
    "(music)",
    "(applause)",
}


def reject_hallucination(text: str) -> bool:
    cleaned = " ".join(text.replace("♪", " ").split()).casefold().strip(" .!?,")
    if not cleaned:
        return True
    return cleaned in HALLUCINATIONS


class ScriptedRecognizer:
    """Test and development recognizer. It does not load a model."""

    def __init__(self, words: list[str] | None = None, empty: bool = False):
        self.words = [] if empty else list(words or [])
        self.calls = 0
        self.loaded = True

    def ensure_loaded(self) -> None:
        self.loaded = True

    def transcribe(self, audio, language: str, hotwords: str | None = None) -> Transcript:
        del language, hotwords
        self.calls += 1
        duration = len(audio) / 16000
        if duration < 0.2 or not self.words:
            return Transcript([])
        if duration >= 0.8:
            count = len(self.words)
        else:
            count = max(1, int(len(self.words) * duration / 0.8))
        step = duration / count
        return Transcript(
            [Word(self.words[index], start=index * step, end=min(duration, (index + 1) * step)) for index in range(count)]
        )


class GrowingRecognizer(ScriptedRecognizer):
    """Reveals more of a fixed sentence as the buffer gets longer."""

    def transcribe(self, audio, language: str, hotwords: str | None = None) -> Transcript:
        del language, hotwords
        self.calls += 1
        duration = len(audio) / 16000
        if duration <= 0 or not self.words:
            return Transcript([])
        count = min(len(self.words), max(1, int(duration / 0.35)))
        step = duration / count
        return Transcript(
            [Word(self.words[index], start=index * step, end=(index + 1) * step) for index in range(count)]
        )


class WhisperRecognizer:
    def __init__(self, model_name: str, device: str, compute_type: str, download_root: str = ""):
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.download_root = download_root or None
        self.model = None
        self._supports_hotwords = False
        self._lock = threading.Lock()

    def ensure_loaded(self) -> None:
        if self.model is not None:
            return
        from faster_whisper import WhisperModel

        logger.info("loading whisper model %s on %s", self.model_name, self.device)
        kwargs = {
            "device": self.device,
            "compute_type": self.compute_type,
        }
        if self.download_root:
            kwargs["download_root"] = self.download_root
        self.model = WhisperModel(self.model_name, **kwargs)
        self._supports_hotwords = "hotwords" in inspect.signature(self.model.transcribe).parameters
        logger.info("whisper model ready")

    def transcribe(self, audio, language: str, hotwords: str | None = None) -> Transcript:
        self.ensure_loaded()
        with self._lock:
            return self._transcribe_locked(audio, language, hotwords)

    def _transcribe_locked(self, audio, language: str, hotwords: str | None) -> Transcript:
        from faster_whisper.vad import VadOptions

        options = {
            "task": "transcribe",
            "beam_size": 1,
            "temperature": 0.0,
            "vad_filter": True,
            "vad_parameters": VadOptions(min_silence_duration_ms=300),
            "word_timestamps": True,
            "condition_on_previous_text": False,
            "no_speech_threshold": 0.6,
            "hallucination_silence_threshold": 0.5,
        }
        if language and language != "mix":
            options["language"] = language
        if hotwords and self._supports_hotwords:
            options["hotwords"] = hotwords
        segments, _info = self.model.transcribe(audio, **options)
        words: list[Word] = []
        for segment in segments:
            if reject_hallucination(segment.text or ""):
                continue
            segment_words = list(segment.words or [])
            if segment_words:
                for word in segment_words:
                    text = (word.word or "").strip()
                    if text:
                        words.append(Word(text, float(word.start), float(word.end)))
            else:
                text = (segment.text or "").strip()
                if text:
                    words.append(Word(text, float(segment.start), float(segment.end)))
        if words and reject_hallucination(" ".join(word.text for word in words)):
            return Transcript([])
        return Transcript(words)


def _duration_seconds(value) -> float:
    text = str(value or "").strip()
    if text.endswith("s"):
        text = text[:-1]
    try:
        return max(0.0, float(text))
    except ValueError:
        return 0.0


SERMON_PHRASES_EN = (
    "grace of God",
    "with you today",
    "is with you",
    "is preaching",
    "preaching from",
    "Holy Spirit",
    "let us pray",
    "after the service",
    "quiet hearts",
    "this Sunday morning",
    "next Sunday",
    "open the word",
    "Brothers and sisters",
    "salvation is a gift",
    "own strength",
    "heavy heart",
    "verse sixteen",
    "blessing of the cross",
    "for the first time",
    "the congregation is listening",
)
SERMON_PHRASES_ID = (
    "Roh Kudus",
    "firman Tuhan",
    "Tuhan Yesus",
    "Bapa",
    "Alkitab",
    "penghiburan",
    "pengharapan",
    "saudara-saudara",
    "jemaat",
    "syiar",
    "walaupun",
    "mungkin kalian",
    "puji Tuhan",
    "haleluya",
)


def sermon_hints(language: str) -> tuple[str, ...]:
    """Hints in the preacher's language. Mixed sermons hear both."""
    if language == "id":
        return SERMON_PHRASES_ID
    if language == "mix":
        return SERMON_PHRASES_ID + SERMON_PHRASES_EN
    return SERMON_PHRASES_EN


def speech_phrases(hotwords: str | None, limit: int = 40, language: str = "en") -> list[str]:
    """Church names first, then the sermon phrases, and never past the recognizer's limit."""
    custom = []
    for phrase in (hotwords or "").split(","):
        text = phrase.strip()
        if text and text not in custom:
            custom.append(text)
    reserved = [hint for hint in sermon_hints(language) if hint not in custom]
    room = max(0, limit - len(reserved))
    chosen = custom[:room]
    for hint in reserved:
        if hint not in chosen:
            chosen.append(hint)
    return chosen[:limit]


def _words_from_google(body: dict, duration: float) -> list[Word]:
    words: list[Word] = []
    for result in body.get("results") or []:
        alternatives = result.get("alternatives") or []
        if not alternatives:
            continue
        alternative = alternatives[0]
        for info in alternative.get("words") or []:
            text = (info.get("word") or "").strip()
            if text:
                start = info.get("startTime", info.get("startOffset"))
                end = info.get("endTime", info.get("endOffset"))
                words.append(Word(text, _duration_seconds(start), _duration_seconds(end)))
        if words:
            continue
        transcript = (alternative.get("transcript") or "").strip()
        if not transcript or reject_hallucination(transcript):
            continue
        pieces = transcript.split()
        if not pieces:
            continue
        step = duration / len(pieces) if duration else 0.0
        for index, piece in enumerate(pieces):
            words.append(Word(piece, index * step, (index + 1) * step))
    if words and reject_hallucination(" ".join(word.text for word in words)):
        return []
    return words


CHIRP_RETRY_SECONDS = 600.0
_SPEECH_SCOPE = "https://www.googleapis.com/auth/cloud-platform"


class _HttpxAuthResponse:
    def __init__(self, response: httpx.Response):
        self.status = response.status_code
        self.headers = response.headers
        self.data = response.content


class _HttpxAuthRequest:
    """Token refresh transport. google-auth's own transport needs the requests package."""

    def __call__(self, url, method="GET", body=None, headers=None, timeout=None, **kwargs):
        del kwargs
        response = httpx.request(method, url, content=body, headers=headers, timeout=timeout or 30)
        return _HttpxAuthResponse(response)


def _load_google_credentials(path: str, project: str):
    """A service-account file or a gcloud user login. Both are JSON."""
    import json
    from pathlib import Path

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    kind = raw.get("type")
    if kind == "service_account":
        from google.oauth2 import service_account

        creds = service_account.Credentials.from_service_account_info(raw, scopes=[_SPEECH_SCOPE])
    elif kind == "authorized_user":
        from google.oauth2.credentials import Credentials

        creds = Credentials.from_authorized_user_info(raw, scopes=[_SPEECH_SCOPE])
    else:
        raise RuntimeError("The Google credential file is neither a service account nor a user login.")
    if project and hasattr(creds, "with_quota_project"):
        creds = creds.with_quota_project(project)
    return creds


def speech_language_codes(language: str) -> list[str]:
    """Chirp picks the dominant language of a clip. Mixed stays inside Indonesian and English."""
    if language == "id":
        return ["id-ID"]
    if language == "mix":
        return ["id-ID", "en-US"]
    return ["en-US"]


def chirp_request(pcm: bytes, language: str, hotwords: str | None, word_times: bool = False, hints: bool = True) -> dict:
    """Speech-to-Text V2 body for one Chirp 3 clip.

    Word timestamps and phrase hints together make Chirp return "not found".
    With word_times the hints are left out; without it, hints are sent and the
    pipeline estimates timing.
    """
    features: dict = {"enableAutomaticPunctuation": True}
    if word_times:
        features["enableWordTimeOffsets"] = True
    config: dict = {
        "explicitDecodingConfig": {
            "encoding": "LINEAR16",
            "sampleRateHertz": SAMPLE_RATE,
            "audioChannelCount": 1,
        },
        "languageCodes": speech_language_codes(language),
        "model": "chirp_3",
        "features": features,
    }
    phrases = [] if (word_times or not hints) else speech_phrases(hotwords, limit=200, language=language)
    if phrases:
        config["adaptation"] = {
            "phraseSets": [{
                "inlinePhraseSet": {"phrases": [{"value": phrase} for phrase in phrases]},
            }]
        }
    return {"config": config, "content": base64.b64encode(pcm).decode("ascii")}


class GoogleRecognizer:
    """Speech-to-Text. Chirp 3 uses V2 and a service account. An API key stays on v1."""

    def __init__(
        self,
        api_key: str,
        project: str,
        region: str = "us",
        model: str = "chirp_3",
        timeout: float = 30.0,
        client: httpx.Client | None = None,
        credentials_path: str = "",
        token_provider=None,
    ):
        self.api_key = api_key
        self.project = project
        self.region = region or "us"
        self.model = model or "chirp_3"
        self.timeout = timeout
        self.credentials_path = credentials_path or ""
        self.token_provider = token_provider
        self.loaded = True
        self._client = client or httpx.Client(
            timeout=timeout,
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
        )
        self._owns_client = client is None
        self._lock = threading.Lock()
        self._credentials = None
        self.billed_once = True
        # Chirp 3 is never sent phrase hints. With hints it reads the hint list
        # back as a caption on quiet audio ("Holy Spirit Roh Kudus grace
        # anugerah ...", seen in real services) and replaced a correctly heard
        # word in a finished line. Without hints every call also gets real word
        # times. Speech-to-Text v1 still receives hints.
        self.chirp_hints = False
        self.timed_partials = True
        self._chirp_off_until = 0.0

    def ensure_loaded(self) -> None:
        self.loaded = True

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _bearer(self) -> str | None:
        if self.token_provider is not None:
            token = self.token_provider()
            return token or None
        path = self.credentials_path
        if not path:
            return None
        try:
            from google.oauth2 import service_account  # noqa: F401
        except ImportError:
            logger.warning("google-auth is not installed, so Chirp 3 is unavailable")
            return None
        with self._lock:
            if self._credentials is None:
                self._credentials = _load_google_credentials(path, self.project)
            if not self._credentials.valid:
                self._credentials.refresh(_HttpxAuthRequest())
            return self._credentials.token

    def _chirp_ready(self) -> bool:
        return bool(self.model.startswith("chirp") and self.project and (self.token_provider or self.credentials_path))

    def transcribe(self, audio, language: str, hotwords: str | None = None, timed: bool = False) -> Transcript:
        samples = np.asarray(audio if audio is not None else [], dtype=np.float32)
        pcm = float_to_pcm16(samples)
        if not pcm:
            return Transcript([])
        if self._chirp_ready() and time.monotonic() >= self._chirp_off_until:
            try:
                return self._transcribe_chirp(samples, pcm, language, hotwords, timed)
            except httpx.HTTPStatusError as error:
                if error.response.status_code in {401, 403}:
                    # A refused login will not fix itself clip by clip. Each retry
                    # would add a wasted round trip before the fallback.
                    self._chirp_off_until = time.monotonic() + CHIRP_RETRY_SECONDS
                    logger.warning("Chirp 3 refused access (%s); using Speech-to-Text v1 for 10 minutes", error.response.status_code)
                else:
                    logger.exception("Chirp 3 failed for this clip; using the previous recognizer")
            except Exception:
                logger.exception("Chirp 3 failed for this clip; using the previous recognizer")
        return self._transcribe_v1(samples, pcm, language, hotwords)

    def _transcribe_chirp(self, samples, pcm: bytes, language: str, hotwords: str | None, timed: bool = False) -> Transcript:
        token = self._bearer()
        if not token:
            raise RuntimeError("Chirp 3 has no Google login")
        region = self.region
        url = (
            f"https://{region}-speech.googleapis.com/v2/projects/{self.project}"
            f"/locations/{region}/recognizers/_:recognize"
        )
        headers = {"Authorization": f"Bearer {token}", "x-goog-user-project": self.project}
        # No lock here: httpx.Client is thread-safe, and one lock made every
        # session's call wait behind every other session's call.
        hints = self.chirp_hints and not timed
        response = self._client.post(
            url, headers=headers, json=chirp_request(pcm, language, hotwords, word_times=not hints, hints=hints), timeout=self.timeout
        )
        if response.status_code == 400 and "WordTimeOffsets" in response.text:
            response = self._client.post(
                url, headers=headers, json=chirp_request(pcm, language, hotwords, word_times=False, hints=hints), timeout=self.timeout
            )
        response.raise_for_status()
        duration = len(samples) / SAMPLE_RATE
        return Transcript(_words_from_google(response.json(), duration))

    def _transcribe_v1(self, samples, pcm: bytes, language: str, hotwords: str | None) -> Transcript:
        codes = speech_language_codes(language)
        model = self.model if self.model and not self.model.startswith("chirp") else "latest_long"
        phrases = speech_phrases(hotwords, language=language)
        payload = {
            "config": {
                "encoding": "LINEAR16",
                "sampleRateHertz": SAMPLE_RATE,
                "languageCode": codes[0],
                "model": model,
                "enableWordTimeOffsets": True,
                "enableAutomaticPunctuation": True,
            },
            "audio": {"content": base64.b64encode(pcm).decode("ascii")},
        }
        if len(codes) > 1:
            payload["config"]["alternativeLanguageCodes"] = codes[1:]
        if phrases:
            payload["config"]["speechContexts"] = [{"phrases": phrases[:40], "boost": 12}]
        response = self._client.post(
            "https://speech.googleapis.com/v1/speech:recognize",
            headers={"x-goog-api-key": self.api_key},
            json=payload,
        )
        response.raise_for_status()
        duration = len(samples) / SAMPLE_RATE
        return Transcript(_words_from_google(response.json(), duration))


SONIOX_STT_URL = "wss://stt-rt.soniox.com/transcribe-websocket"


def soniox_language_hints(language: str) -> list[str]:
    """Soniox takes short language codes. Mixed stays inside Indonesian and English."""
    if language == "id":
        return ["id"]
    if language == "mix":
        return ["id", "en"]
    return ["en"]


def soniox_request(model: str, language: str, hotwords: str | None) -> dict:
    """One real-time Soniox config for a raw 16 kHz clip."""
    config = {
        "model": model or "stt-rt-v5",
        "audio_format": "pcm_s16le",
        "sample_rate": SAMPLE_RATE,
        "num_channels": 1,
        "language_hints": soniox_language_hints(language),
    }
    phrases = speech_phrases(hotwords, language=language)
    if phrases:
        config["context"] = {"terms": phrases}
    return config


def _millis(value) -> float:
    try:
        return max(0.0, float(value)) / 1000.0
    except (TypeError, ValueError):
        return 0.0


def words_from_soniox(tokens: list[dict]) -> list[Word]:
    """Join sub-word tokens. A token that starts with a space begins a new word."""
    words: list[Word] = []
    text = ""
    start: float | None = None
    end = 0.0

    def flush() -> None:
        nonlocal text, start, end
        cleaned = text.strip()
        if cleaned and start is not None:
            words.append(Word(cleaned, start, max(end, start)))
        text = ""
        start = None

    for token in tokens:
        piece = token.get("text") or ""
        if not piece:
            continue
        if piece[:1].isspace():
            flush()
            piece = piece.lstrip()
            if not piece:
                continue
        token_start = _millis(token.get("start_ms"))
        token_end = _millis(token.get("end_ms"))
        if start is None:
            start = token_start
        if token_end:
            end = token_end
        text += piece
    flush()
    if words and reject_hallucination(" ".join(word.text for word in words)):
        return []
    return words


class SonioxRecognizer:
    """One Soniox real-time session per clip. Final tokens become the transcript."""

    def __init__(self, api_key: str, model: str = "stt-rt-v5", timeout: float = 30.0, connect=None):
        self.api_key = api_key
        self.model = model or "stt-rt-v5"
        self.timeout = timeout
        self.connect = connect
        self.loaded = True
        self.billed_once = True
        self._lock = threading.Lock()

    def ensure_loaded(self) -> None:
        self.loaded = True

    def close(self) -> None:
        return None

    def open_stream(self, language: str, hotwords: str | None, origin: float, on_update=None) -> SonioxStream:
        """A live connection for one session, starting at that session's time."""
        return SonioxStream(
            self.api_key, soniox_request(self.model, language, hotwords), origin,
            connect=self.connect, timeout=self.timeout, on_update=on_update,
        )

    def transcribe(self, audio, language: str, hotwords: str | None = None) -> Transcript:
        samples = np.asarray(audio if audio is not None else [], dtype=np.float32)
        pcm = float_to_pcm16(samples)
        if not pcm:
            return Transcript([])
        config = soniox_request(self.model, language, hotwords)
        # Each call has its own connection, so sessions do not wait on each other.
        tokens = self._transcribe_locked(pcm, config)
        return Transcript(words_from_soniox(tokens))

    def _transcribe_locked(self, pcm: bytes, config: dict) -> list[dict]:
        connect = self.connect
        if connect is None:
            from websockets.sync.client import connect as default_connect

            connect = default_connect
        tokens: list[dict] = []
        with connect(
            SONIOX_STT_URL,
            additional_headers={"Authorization": f"Bearer {self.api_key}"},
            open_timeout=self.timeout,
            close_timeout=5,
        ) as ws:
            ws.send(json.dumps(config))
            # Soniox reads raw PCM as a stream of binary frames. An empty text
            # frame, not an empty binary frame, tells it the clip has ended.
            for start in range(0, len(pcm), 3840):
                ws.send(pcm[start:start + 3840])
            ws.send("")
            while True:
                message = ws.recv(timeout=self.timeout)
                body = json.loads(message)
                if body.get("error_code") is not None:
                    raise RuntimeError(f"Soniox {body.get('error_code')}: {body.get('error_message')}")
                for token in body.get("tokens") or []:
                    if token.get("is_final") and token.get("text"):
                        tokens.append(token)
                if body.get("finished"):
                    break
        return tokens


_SONIOX_MARKERS = {"<fin>", "<end>"}


class SonioxStream:
    """One open Soniox connection for one live session.

    Audio is sent as it arrives. Words are read back by session time, so a grey
    line costs no network round trip and audio is sent to Soniox only once.
    """

    def __init__(self, api_key: str, config: dict, origin: float, connect=None, timeout: float = 10.0, on_update=None):
        self.origin = float(origin)
        # Called from the reader thread each time new words arrive.
        self.on_update = on_update
        self.failed = False
        self.closed = False
        self._api_key = api_key
        self._config = config
        self._connect = connect
        self._timeout = timeout
        self._outbox: queue.Queue = queue.Queue(maxsize=3000)
        self._lock = threading.Lock()
        self._final: list[dict] = []
        self._partial: list[dict] = []
        self._fin = threading.Event()
        # Session time up to which words were already given to a final line.
        self.taken_until: float | None = None
        # How much audio Soniox has processed, from its own replies.
        self.processed_ms = 0.0
        self._thread = threading.Thread(target=self._run, name="soniox-stream", daemon=True)
        self._thread.start()

    def feed(self, pcm: bytes) -> bool:
        if self.failed or self.closed or not pcm:
            return False
        try:
            self._outbox.put_nowait(pcm)
        except queue.Full:
            logger.warning("Soniox stream fell behind; using one request per clip")
            self.failed = True
            return False
        return True

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            self._outbox.put_nowait(None)
        except queue.Full:
            pass

    def usable_for(self, start: float) -> bool:
        return not self.failed and not self.closed and start + 1e-3 >= self.origin

    def mark_taken(self, until: float) -> None:
        if self.taken_until is None or until > self.taken_until:
            self.taken_until = until

    def words(self, start: float, end: float, final_only: bool = False) -> list[Word]:
        """Words whose middle falls in [start, end), timed from start.

        A word Soniox timed just before start, and that no earlier line took,
        belongs here too, so a phrase boundary does not drop it.
        """
        lower = start
        if self.taken_until is not None and self.taken_until < start:
            lower = max(self.taken_until, start - 1.0)
        with self._lock:
            keep_after = (start - self.origin - 30.0) * 1000
            if keep_after > 0 and self._final and float(self._final[0].get("end_ms") or 0) < keep_after:
                self._final = [token for token in self._final if float(token.get("end_ms") or 0) >= keep_after]
            tokens = list(self._final) + ([] if final_only else list(self._partial))
        chosen = []
        for word in words_from_soniox(tokens):
            middle = self.origin + (word.start + word.end) / 2
            if lower <= middle < end:
                chosen.append(Word(word.text, max(0.0, self.origin + word.start - start), self.origin + word.end - start))
        return chosen

    def heard_until(self) -> float:
        """Session time up to which Soniox has processed the audio."""
        return self.origin + self.processed_ms / 1000.0

    def finalize(self, start: float, end: float, wait: float = 1.5, settled_by: float | None = None) -> list[Word]:
        """Words for a finished phrase.

        When Soniox has already processed the audio past the end of the speech
        (settled_by), its words are used at once. Otherwise it is asked to
        settle what it heard, for at most `wait` seconds.
        """
        ready = settled_by is not None and self.heard_until() >= settled_by
        if not ready and not self.failed and not self.closed:
            self._fin.clear()
            try:
                self._outbox.put_nowait({"type": "finalize"})
                self._fin.wait(wait)
            except queue.Full:
                pass
        words = self.words(start, end)
        self.mark_taken(start + words[-1].end if words else end)
        return words

    def _run(self) -> None:
        connect = self._connect
        if connect is None:
            from websockets.sync.client import connect as default_connect

            connect = default_connect
        try:
            with connect(
                SONIOX_STT_URL,
                additional_headers={"Authorization": f"Bearer {self._api_key}"},
                open_timeout=self._timeout,
                close_timeout=5,
            ) as ws:
                ws.send(json.dumps(self._config))
                reader = threading.Thread(target=self._read, args=(ws,), name="soniox-read", daemon=True)
                reader.start()
                while True:
                    item = self._outbox.get()
                    if item is None:
                        ws.send("")
                        break
                    if self.failed:
                        break
                    if isinstance(item, dict):
                        ws.send(json.dumps(item))
                    else:
                        ws.send(item)
                reader.join(timeout=5)
        except Exception:
            if not self.closed:
                logger.exception("Soniox stream stopped; using one request per clip")
            self.failed = True
        finally:
            self._fin.set()

    def _read(self, ws) -> None:
        try:
            while True:
                body = json.loads(ws.recv())
                if body.get("error_code") is not None:
                    logger.warning("Soniox stream error %s: %s", body.get("error_code"), body.get("error_message"))
                    self.failed = True
                    break
                finals = []
                partial = []
                fin = False
                for token in body.get("tokens") or []:
                    text = token.get("text") or ""
                    if text in _SONIOX_MARKERS:
                        fin = fin or text == "<fin>"
                        continue
                    if not text:
                        continue
                    (finals if token.get("is_final") else partial).append(token)
                with self._lock:
                    self._final.extend(finals)
                    self._partial = partial
                    processed = body.get("total_audio_proc_ms")
                    if isinstance(processed, (int, float)) and processed > self.processed_ms:
                        self.processed_ms = float(processed)
                if fin:
                    self._fin.set()
                if (finals or partial) and self.on_update is not None:
                    try:
                        self.on_update()
                    except Exception:
                        logger.debug("Soniox update callback failed", exc_info=True)
                if body.get("finished"):
                    if not self.closed:
                        logger.warning("Soniox ended the stream; opening a new one")
                        self.failed = True
                    break
        except Exception as error:
            if not self.closed:
                logger.warning("Soniox stream dropped (%s); opening a new one", type(error).__name__)
            self.failed = True
        finally:
            self._fin.set()


def speech_model_label(recognizer) -> str:
    """The model that hears the service, named the way the operator page shows it."""
    if isinstance(recognizer, GoogleRecognizer):
        if recognizer._chirp_ready():
            return "Google Chirp 3"
        name = recognizer.model if recognizer.model and not recognizer.model.startswith("chirp") else "latest_long"
        return f"Google {name}"
    if isinstance(recognizer, SonioxRecognizer):
        return f"Soniox {recognizer.model}"
    if isinstance(recognizer, WhisperRecognizer):
        return f"Whisper {recognizer.model_name}"
    return "Development"
