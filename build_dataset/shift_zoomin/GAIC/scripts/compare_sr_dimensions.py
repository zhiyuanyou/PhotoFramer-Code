import glob
import os
from PIL import Image

if __name__ == "__main__":
    lr_dir = "your_absolute_dataset_path/GAIC/images"
    hr_dir = "your_absolute_dataset_path/GAIC/results_x4"
    lr_imgs = sorted(glob.glob(os.path.join(lr_dir, "*/*.jpg")))
    hr_imgs = sorted(glob.glob(os.path.join(hr_dir, "*/*.jpg")))
    assert len(lr_imgs) == len(hr_imgs)

    scales = set([])
    for idx, (lr_img, hr_img) in enumerate(zip(lr_imgs, hr_imgs)):
        assert os.path.splitext(os.path.basename(lr_img))[0] == os.path.splitext(os.path.basename(hr_img))[0]
        lr = Image.open(lr_img)
        hr = Image.open(hr_img)
        size_lr = lr.size
        size_hr = hr.size
        print(f"{idx} / {len(lr_imgs)}")
        print(f"{lr_img} -> {hr_img}")
        print(f"{size_lr} -> {size_hr}")
        assert size_hr[0] / size_lr[0] == size_hr[1] / size_lr[1]
        scale = size_hr[0] / size_lr[0]
        scales.add(scale)

    print("=" * 100)
    print(scales)
