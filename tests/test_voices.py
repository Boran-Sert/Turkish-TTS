"""Tests for how a reference voice is turned into model arguments."""

from pathlib import Path

from turkish_tts import engine
from turkish_tts.voices import Voice

AUDIO = Path("ornek.wav")


def test_transcribed_voice_is_cloned_in_continuation_mode():
    """A voice with a transcript sends both the recording and the transcript."""
    arguments = engine.prompt_arguments(Voice(name="ornek", audio=AUDIO, text="Merhaba."))

    assert arguments == {
        "reference_wav_path": str(AUDIO),
        "prompt_wav_path": str(AUDIO),
        "prompt_text": "Merhaba.",
    }


def test_voice_without_transcript_warns(monkeypatch):
    """A voice without a transcript falls back to the recording alone and warns."""
    warnings = []
    monkeypatch.setattr(engine.logger, "warning", warnings.append)

    arguments = engine.prompt_arguments(Voice(name="ornek", audio=AUDIO))

    assert arguments == {"reference_wav_path": str(AUDIO)}
    assert len(warnings) == 1
