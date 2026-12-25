"""Speaks Turkish text from the command line, optionally in a cloned voice."""

import argparse

from turkish_tts import TurkishTTS


def play(audio, sample_rate):
    """Plays PCM16 audio through the speakers."""
    import pyaudio

    player = pyaudio.PyAudio()
    speaker = player.open(format=pyaudio.paInt16, channels=1, rate=sample_rate, output=True)
    speaker.write(audio)
    speaker.stop_stream()
    speaker.close()
    player.terminate()


def main():
    """Parses the arguments, then plays the speech or saves it to a file."""
    parser = argparse.ArgumentParser()
    parser.add_argument("text", help="Okunacak metin")
    parser.add_argument("--voice", help="Klonlanacak ses: voices/ içindeki ad veya ses dosyası yolu")
    parser.add_argument("--out", help="Çalmak yerine bu WAV dosyasına kaydet")
    args = parser.parse_args()

    tts = TurkishTTS(voice=args.voice)
    if args.out:
        tts.save(args.text, args.out)
    else:
        play(tts.synthesize(args.text), tts.sample_rate)


if __name__ == "__main__":
    main()
