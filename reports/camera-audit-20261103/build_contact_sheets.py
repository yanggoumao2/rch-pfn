"""Per-episode camera contact sheets for sg-0001; reads HDF5 only."""
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw

OUT = Path("reports/camera-audit-20261103")
EPISODES = {"N01": "official-recorder-close-candidate05-45"}
for name in "N02 N03 N04 L01 T01 F05 F04 C01 R01".split():
    EPISODES[name] = f"official-recorder-smoke-sg-0001-{name}-720p"
FRAMES = [0, 68, 136, 204, 272, 340]
W, H = 426, 240


def label(image, text):
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 8 * len(text), 14), fill=(0, 0, 0))
    draw.text((3, 1), text, fill=(255, 255, 0))
    return image


summary = Image.new("RGB", (W * len(FRAMES), H * len(EPISODES)))
for row_index, (name, directory) in enumerate(EPISODES.items()):
    sheet = Image.new("RGB", (W * len(FRAMES), H * 2))
    with h5py.File(f"data/{directory}/dataset/episode_0000.h5") as handle:
        for column, frame in enumerate(FRAMES):
            for row, camera in enumerate(("third_person", "wrist")):
                tile = Image.fromarray(np.asarray(handle[f"{camera}_rgb"][frame])).resize((W, H))
                label(tile, f"{name} {camera} f{frame}")
                sheet.paste(tile, (column * W, row * H))
                if row == 0:
                    summary.paste(tile, (column * W, row_index * H))
    sheet.save(OUT / f"{name}.jpg", quality=88)
summary.save(OUT / "third_person_summary.jpg", quality=85)
