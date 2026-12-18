from PIL import Image
import argparse

parser = argparse.ArgumentParser(description="Crop a 128x128 image region.")
parser.add_argument("input", help="Path to full image")
parser.add_argument("x", type=int, help="Left coordinate")
parser.add_argument("y", type=int, help="Top coordinate")
parser.add_argument("output", help="Output image path")
args = parser.parse_args()

with Image.open(args.input) as img:
    if args.x < 0 or args.y < 0:
        parser.error("Coordinates must be non-negative.")

    if args.x + 128 > img.width or args.y + 128 > img.height:
        parser.error("Crop exceeds image boundaries.")

    crop = img.crop((args.x, args.y, args.x + 128, args.y + 128))
    crop.save(args.output)

print(f"Saved: {args.output}")