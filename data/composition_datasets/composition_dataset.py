# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

import os
from PIL import Image, ImageFile, PngImagePlugin

from .interleave_t2i_dataset import InterleavedBaseIterableDataset, ParquetStandardIterableDataset
from .utils import get_resolution, parse_filename, cal_largest_box_sameratio
from ..data_utils import pil_img2rgb


Image.MAX_IMAGE_PIXELS = 200000000
ImageFile.LOAD_TRUNCATED_IMAGES = True
MaximumDecompressedSize = 1024
MegaByte = 2 ** 20
PngImagePlugin.MAX_TEXT_CHUNK = MaximumDecompressedSize * MegaByte


class CompositionDataset(InterleavedBaseIterableDataset, ParquetStandardIterableDataset):

    def parse_row(self, row):
        input_path = row["input_path"]
        tgt_path = row["tgt_path"]
        prompt = row["prompt"]
        reason_text = row["reason_text"]
        ratio = row["ratio"]

        img_tgt = Image.open(tgt_path).convert("RGB")
        img_input = Image.open(input_path).convert("RGB")

        if self.dataset_type == 'zoomin':
            _, _, box, _ = parse_filename(os.path.basename(tgt_path))
            box_sr = [ self.sr_scale * _ for _ in box ]
            box_crop = cal_largest_box_sameratio(box_sr, img_input.width, img_input.height)
            img_input = img_input.crop(box_crop)

        h_resize, w_resize = get_resolution(self.resolution, ratio)
        img_tgt = img_tgt.resize((w_resize, h_resize), resample=Image.Resampling.LANCZOS)
        img_input = img_input.resize((w_resize, h_resize), resample=Image.Resampling.LANCZOS)

        data = self._init_data()

        # original image + instruction prompt -> reasoning texts + cropped image
        # input original image
        data = self._add_image(
            data, 
            pil_img2rgb(img_input), 
            need_loss=False, 
            need_vae=True, 
            need_vit=True, 
            enable_cfg=False,
        )
        # input instruction prompt
        data = self._add_text(data, prompt, need_loss=False, enable_cfg=False)
        # output reasoning texts
        if self.predict_reason:
            data = self._add_text(data, reason_text, need_loss=True)
        # output cropped image
        data = self._add_image(
            data, 
            pil_img2rgb(img_tgt), 
            need_loss=True, 
            need_vae=False, 
            need_vit=False, 
        )

        return data
