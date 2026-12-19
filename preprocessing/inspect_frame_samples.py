from pathlib import Path
import cv2

ROOT = Path("datasets/raw/ISL_CSLRT_Corpus")
FRAME_ROOT = ROOT / "Frames_Sentence_Level"

sentences_to_check = [
    "are you free today",
    "can i help you",
    "he would be coming today",
    "i am (age)",
]

for sentence in sentences_to_check:

    print("\n" + "=" * 65)
    print("SENTENCE:", sentence)
    print("=" * 65)

    sentence_folder = FRAME_ROOT / sentence

    if not sentence_folder.exists():
        print("Frame folder not found.")
        continue

    for variant in sorted(sentence_folder.iterdir()):

        if not variant.is_dir():
            continue

        images = sorted([
            f for f in variant.iterdir()
            if f.suffix.lower() in [".jpg", ".jpeg", ".png"]
        ])

        print(f"\nVariant {variant.name}: {len(images)} frames")

        if images:
            sample = images[0]
            image = cv2.imread(str(sample))

            if image is not None:
                height, width = image.shape[:2]
                print("Sample:", sample.name)
                print("Resolution:", width, "x", height)
            else:
                print("Could not read sample image.")