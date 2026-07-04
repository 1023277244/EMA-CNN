"""
生成小样本训练集: 20% 和 50%
Train 减少，Val/Test 保持原样不变
"""
import os, shutil, random
from pathlib import Path

SEED = 42
RAW_DIR = Path("data/raw")
BASE_SPLIT = Path("data/split")
PERCENTS = {"20": 0.20, "40": 0.40}

CLASS_NAMES = [
    'Moon_jellyfish', 'barrel_jellyfish', 'blue_jellyfish',
    'compass_jellyfish', 'lions_mane_jellyfish', 'mauve_stinger_jellyfish'
]


def main():
    random.seed(SEED)
    print("Creating small-sample training sets")
    print(f"Base: {BASE_SPLIT} (720 train, 90 val, 90 test)")

    for name, pct in PERCENTS.items():
        out_dir = Path(f"data/split_{name}")
        if out_dir.exists():
            shutil.rmtree(out_dir)

        # 从原 Train 每类抽取 pct
        for cls in CLASS_NAMES:
            src_dir = BASE_SPLIT / "Train" / cls
            images = sorted(
                p for p in src_dir.iterdir()
                if p.suffix.lower() in ('.jpg', '.jpeg', '.png')
            )
            random.shuffle(images)
            n = max(1, int(len(images) * pct))

            (out_dir / "Train" / cls).mkdir(parents=True, exist_ok=True)
            for img in images[:n]:
                shutil.copy2(img, out_dir / "Train" / cls / img.name)

        # Val/Test 原样复制
        for split in ["Valid", "Test"]:
            src = BASE_SPLIT / split
            dst = out_dir / split
            shutil.copytree(src, dst)

        n_train = sum(1 for _ in (out_dir / "Train").rglob("*"))
        print(f"  split_{name}: Train={n_train}, Val=90, Test=90")

    print("Done.")


if __name__ == "__main__":
    main()
