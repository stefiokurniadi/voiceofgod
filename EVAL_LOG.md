# Eval log

Speech word error rate is the headline. A sermon clip is scored only when both `eval/sermons/<id>.sermon.wav` and `eval/sermons/<id>.json` are on disk. Copy the shape from `eval/fixtures/sermon.example.json`. That sermons folder is gitignored, and so is `*.sermon.wav`. A missing wav, a missing reference, or an empty reference is blocked. Do not treat a blocked clip as a score.

The fake recognizer does not publish a word error rate. chrF is the translation score, and it is withheld when the translator is the development stand-in. Caption speed is the wall-clock time from the last voiced sample to the finalized translation on sermon clips that were actually scored. The targets are 3 seconds at p50 and 5 seconds at p95. Silence and music are not part of that sample.

`python -m eval.harness --log` appends a summary here. The summary includes a word error rate only when speech was scored. It does not copy the transcript.

## 2026-10-18 — harness, synthetic clips, fake recognizer

Command: `python -m eval.harness --engine fake`

The fake recognizer returns no words. It checks the voice-activity gate, not Whisper and not Qwen. No sermon WER or translation score is claimed.

| Clip | Result |
| --- | --- |
| silence-5s | ran. WER 0. Recognizer calls 0. No caption. chrF not applicable. |
| tone-music | ran. WER 0. Recognizer calls 1. No caption. Banner `Worship`. chrF not applicable. |
| pending-en-fast | blocked. No audio. |
| pending-en-runon | blocked. No audio. |
| pending-en-correction | blocked. No audio. |
| pending-en-verse | blocked. No audio. |
| pending-id-glossary | blocked. No audio. |
| pending-name-grace | blocked. No audio. |
| pending-codeswitch | blocked. No audio. |

Glossary check, not a speech score: `Grace Church is full of grace` with Grace Church on the do-not-translate list became `Grace Church is full of anugerah`. No glossary token was dropped.

Latency against the 3 second / 5 second targets was not measured. That number has to come from a GPU run with real speech.
