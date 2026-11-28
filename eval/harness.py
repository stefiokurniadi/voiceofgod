"""Run the internal evaluation from the command line.

Speech word error rate uses the selected recognizer. `--engine fake` checks
silence and tone only and does not publish a speech score.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import date
import json
from pathlib import Path

from app.config import Settings
from app.glossary import Glossary
from app.main import build_recognizer, build_translator
from app.paths import GLOSSARY_PATH, ROOT
from app.stt import GoogleRecognizer, ScriptedRecognizer, SonioxRecognizer, WhisperRecognizer
from eval.runner import run_evaluation

EVAL_LOG = ROOT / "EVAL_LOG.md"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=["configured", "fake", "whisper", "google", "soniox"], default="configured")
    parser.add_argument("--out", default=str(ROOT / "eval" / "results" / "latest.json"))
    parser.add_argument("--log", action="store_true")
    parser.add_argument("--no-pace", action="store_true", help="Feed audio as fast as possible. The speed number is then not the live target.")
    args = parser.parse_args()
    settings = Settings()
    recognizer = _recognizer(args.engine, settings)
    translator = build_translator(settings)
    glossary = Glossary.load(GLOSSARY_PATH)
    payload = asyncio.run(
        run_evaluation(
            recognizer=recognizer,
            translator=translator,
            glossary=glossary,
            pace=not args.no_pace,
            score_speech=False if args.engine == "fake" else None,
        )
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.log:
        _append_log(payload, args.engine)
    print(json.dumps(payload, indent=2))


def _recognizer(engine: str, settings: Settings):
    if engine == "fake":
        return ScriptedRecognizer([])
    if engine == "configured":
        return build_recognizer(settings)
    if engine == "whisper":
        recognizer = WhisperRecognizer(
            settings.whisper_model,
            settings.whisper_device,
            settings.whisper_compute_type,
            settings.model_dir,
        )
        recognizer.ensure_loaded()
        return recognizer
    if engine == "google":
        if not settings.google_api_key or not settings.google_cloud_project:
            raise SystemExit("Google Speech-to-Text needs GOOGLE_API_KEY and GOOGLE_CLOUD_PROJECT.")
        return GoogleRecognizer(
            settings.google_api_key,
            settings.google_cloud_project,
            settings.google_speech_region,
            settings.google_speech_model,
            credentials_path=settings.google_application_credentials,
        )
    if engine == "soniox":
        if not (settings.soniox_api_key or "").strip():
            raise SystemExit("Soniox needs SONIOX_API_KEY.")
        return SonioxRecognizer(settings.soniox_api_key.strip(), settings.soniox_stt_model)
    raise SystemExit(f"Unknown engine {engine}")


def _append_log(report: dict, engine: str) -> None:
    entry = _summary(report, engine)
    existing = EVAL_LOG.read_text(encoding="utf-8") if EVAL_LOG.is_file() else "# Eval log\n"
    if not existing.endswith("\n"):
        existing += "\n"
    EVAL_LOG.write_text(existing + "\n" + entry, encoding="utf-8")


def _summary(report: dict, engine: str) -> str:
    speech = report["speech"]
    speed = report["speed"]
    translation = report["translation"]
    lines = [
        f"## {date.today().isoformat()} — evaluation",
        "",
        f"Command: `python -m eval.harness --engine {engine}`",
        "",
        f"Recognizer: {speech['engine']}.",
    ]
    if speech["scored"] and speech.get("wer") is not None:
        lines.append(
            "Speech word error rate "
            f"{speech['wer']:.3f}. "
            f"English {_fmt(speech['by_language'].get('en'))}. "
            f"Indonesian {_fmt(speech['by_language'].get('id'))}. "
            f"Code-switch {_fmt(speech.get('code_switch'))}."
        )
    else:
        blocked = [clip for clip in speech["clips"] if clip.get("status") == "blocked"]
        lines.append(f"Speech was not scored. {len(blocked)} sermon clips are blocked.")
    lines.append("")
    lines.append("| Clip | Result |")
    lines.append("| --- | --- |")
    for clip in speech["clips"]:
        lines.append(f"| {clip['id']} | {_clip_result(clip, speech['scored'])} |")
    for clip in report.get("behavior") or []:
        lines.append(f"| {clip['id']} | {_behavior_result(clip)} |")
    lines.append("")
    if speed["scored"] and speed.get("paced") is False:
        lines.append(
            f"Caption speed was not compared with the live targets because audio was not played in real time. "
            f"p50 {_seconds(speed['p50_ms'])}, p95 {_seconds(speed['p95_ms'])}."
        )
    elif speed["scored"]:
        verdict = "passed" if speed["pass"] else "missed"
        lines.append(
            f"Caption speed {verdict} the 3 second / 5 second targets. "
            f"p50 {_seconds(speed['p50_ms'])}, p95 {_seconds(speed['p95_ms'])}."
        )
    else:
        lines.append("Caption speed was not scored. That number comes from sermon clips after speech is scored.")
    if translation["scored"] and translation.get("chrf") is not None:
        lines.append(f"Translation chrF {translation['chrf']:.3f} with {translation['engine']}.")
    else:
        lines.append(f"Translation was not scored ({translation['engine']}).")
    lines.append("")
    return "\n".join(lines)


def _clip_result(clip: dict, speech_scored: bool) -> str:
    if clip.get("status") == "blocked":
        return f"blocked. {clip.get('reason') or 'Missing audio or reference.'}"
    if clip.get("status") == "skipped":
        return f"not scored. {clip.get('reason') or 'This recognizer cannot score speech.'}"
    if clip.get("status") == "error":
        return f"error. {clip.get('reason') or 'The clip failed.'}"
    if speech_scored and clip.get("wer") is not None:
        return f"ran. WER {clip['wer']:.3f}."
    return "ran. Word error rate was not published."


def _behavior_result(clip: dict) -> str:
    if clip.get("empty") and clip.get("banner") == "Worship":
        return "ran. No caption. Banner Worship."
    if clip.get("empty"):
        return "ran. No caption."
    return "ran. The clip produced words."


def _fmt(value) -> str:
    if value is None:
        return "not scored"
    return f"{value:.3f}"


def _seconds(value) -> str:
    if value is None:
        return "not scored"
    return f"{value / 1000:.2f} seconds"


if __name__ == "__main__":
    main()
