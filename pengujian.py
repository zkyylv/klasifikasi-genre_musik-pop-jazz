from pathlib import Path
import soundfile as sf

for genre in ["Pop", "Jazz"]:
    folder = Path("Processed") / genre

    print(f"\n=== Verifikasi {genre} ===")

    for file in sorted(folder.glob("*.wav")):
        info = sf.info(file)

        print(f"Nama       : {file.name}")
        print(f"Sample rate: {info.samplerate}")
        print(f"Channel    : {info.channels}")
        print(f"Durasi     : {info.duration:.2f} detik")
        print(f"Sampel     : {info.frames}")