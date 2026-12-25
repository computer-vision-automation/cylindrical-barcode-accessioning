
import cv2
import zxingcpp
from pathlib import Path

root = Path(r"D:\tech\New folder\bridge_outputs_new")

for sample in ["111", "222"]:
    folder = root / sample

    print("\n========== SAMPLE", sample, "==========")

    for view in ["left", "right"]:
        for suffix in ["profile", "decoder_strip", "crop"]:
            path = folder / f"{view}_candidate_0_{suffix}.png"

            if not path.exists():
                continue

            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

            if image is None:
                continue

            # Enlarge narrow profile images for barcode readers.
            if suffix == "profile":
                image = cv2.resize(
                    image,
                    None,
                    fx=2,
                    fy=8,
                    interpolation=cv2.INTER_NEAREST
                )

            results = zxingcpp.read_barcodes(image)

            print(f"\n{view.upper()} - {suffix}")

            if not results:
                print("No decode")
                continue

            for result in results:
                print("Format:", result.format)
                print("Text:", result.text)
