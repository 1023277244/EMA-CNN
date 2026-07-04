"""
重新划分数据集: 80% Train / 10% Val / 10% Test
从 data/raw 类别目录读取，输出到 data/split/
"""
import os
import shutil
import random
from pathlib import Path

SEED = 42
RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/split")
RATIOS = (0.6, 0.2, 0.2)  # train / val / test

# 类别目录名（排除 Train_Test_Valid）
CLASS_NAMES = [
    'Moon_jellyfish', 'barrel_jellyfish', 'blue_jellyfish',
    'compass_jellyfish', 'lions_mane_jellyfish', 'mauve_stinger_jellyfish'
]


def collect_images():
    """收集每个类别的所有图片路径"""
    class_images = {}
    for cls in CLASS_NAMES:
        cls_dir = RAW_DIR / cls
        if not cls_dir.exists():
            print(f"  [WARN] missing: {cls_dir}")
            continue
        images = sorted(
            p for p in cls_dir.iterdir()
            if p.suffix.lower() in ('.jpg', '.jpeg', '.png')
        )
        class_images[cls] = images
    return class_images


def split_and_copy(class_images):
    """按 80/10/10 划分并复制到 data/split/"""
    random.seed(SEED)

    # 清理旧的
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)

    for cls, images in class_images.items():
        random.shuffle(images)
        n = len(images)
        n_train = int(n * RATIOS[0])
        n_val = int(n * RATIOS[1])

        train_imgs = images[:n_train]
        val_imgs = images[n_train:n_train + n_val]
        test_imgs = images[n_train + n_val:]

        for split, imgs in [("Train", train_imgs), ("Valid", val_imgs), ("Test", test_imgs)]:
            dst_dir = OUT_DIR / split / cls
            dst_dir.mkdir(parents=True, exist_ok=True)
            for src in imgs:
                shutil.copy2(src, dst_dir / src.name)

        print(f"  {cls:<25}  Train:{len(train_imgs):>3}  Val:{len(val_imgs):>2}  Test:{len(test_imgs):>2}")


def main():
    print("=" * 60)
    print("  Dataset Re-split: 80% Train / 10% Val / 10% Test")
    print("=" * 60)

    class_images = collect_images()
    if not class_images:
        print("No images found!")
        return

    total = sum(len(v) for v in class_images.values())
    print(f"Total images: {total} across {len(class_images)} classes\n")

    split_and_copy(class_images)

    print(f"\nDone. Output: {OUT_DIR}")
    for split in ["Train", "Valid", "Test"]:
        n = sum(1 for _ in (OUT_DIR / split).rglob("*.jpg"))
        n += sum(1 for _ in (OUT_DIR / split).rglob("*.png"))
        print(f"  {split}: {n} images")


if __name__ == "__main__":
    main()
