# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
import json
import os
import random

from .prompts import get_prompt
from ..distributed_iterable_dataset import DistributedIterableDataset


class InterleavedBaseIterableDataset(DistributedIterableDataset):

    def _init_data(self):
        data = {
            'sequence_plan': [],
            'text_ids_list': [],
            'image_tensor_list': [],
            'num_tokens': 0,
        }
        return data

    def _add_text(self, data, text, need_loss, enable_cfg=True):
        text_ids = self.tokenizer.encode(text)
        data['num_tokens'] += len(text_ids)
        data['text_ids_list'].append(text_ids)
        if need_loss:
            data['sequence_plan'].append(
                {
                    'type': 'text',
                    'enable_cfg': 0,
                    'loss': 1,
                    'special_token_loss': 0,
                    'special_token_label': None,
                }
            )
        else:
            data['sequence_plan'].append(
                {
                    'type': 'text',
                    'enable_cfg': int(enable_cfg),
                    'loss': 0,
                    'special_token_loss': 0,
                    'special_token_label': None,
                }
            )
        return data

    def _add_image(self, data, image, need_loss, need_vae, need_vit, enable_cfg=True):
        assert need_loss or need_vae or need_vit

        if need_loss:
            data['sequence_plan'].append(
                {
                    'type': 'vae_image', 
                    'enable_cfg': 0, 
                    'loss': 1, 
                    'special_token_loss': 0,
                    'special_token_label': None,
                }
            )

            image_tensor = self.transform(image)
            height, width = image_tensor.shape[1:]
            data['num_tokens'] += width * height // self.transform.stride ** 2
            data['image_tensor_list'].append(image_tensor)

        if need_vae:
            data['sequence_plan'].append(
                {
                    'type': 'vae_image', 
                    'enable_cfg': int(enable_cfg), 
                    'loss': 0, 
                    'special_token_loss': 0,
                    'special_token_label': None,
                }
            )

            image_tensor = self.transform(image)
            height, width = image_tensor.shape[1:]
            data['num_tokens'] += width * height // self.transform.stride ** 2
            data['image_tensor_list'].append(image_tensor.clone())

        if need_vit:
            data['sequence_plan'].append(
                {
                    'type': 'vit_image',
                    'enable_cfg': int(enable_cfg), 
                    'loss': 0,
                    'special_token_loss': 0,
                    'special_token_label': None,
                },
            )
            vit_image_tensor = self.vit_transform(image)
            height, width = vit_image_tensor.shape[1:]
            data['num_tokens'] += width * height // self.vit_transform.stride ** 2
            data['image_tensor_list'].append(vit_image_tensor)

        return data

    def _add_video(self, data, frames, frame_indexes, need_loss, need_vae, enable_cfg=True):
        assert int(need_loss) + int(need_vae) == 1

        if need_loss:
            for idx, (image, frame_idx) in enumerate(zip(frames, frame_indexes)):
                current_sequence_plan = {
                    'type': 'vae_image', 
                    'enable_cfg': 0, 
                    'loss': 1, 
                    'special_token_loss': 0,
                    'special_token_label': None,
                    'split_start': idx == 0,
                    'split_end': idx == len(frames) - 1,
                }
                if idx < len(frame_indexes) - 1:
                    current_sequence_plan['frame_delta'] = frame_indexes[idx + 1] - frame_idx
                data['sequence_plan'].append(current_sequence_plan)
                image_tensor = self.transform(image)
                height, width = image_tensor.shape[1:]
                data['image_tensor_list'].append(image_tensor)
                data['num_tokens'] += width * height // self.transform.stride ** 2

        elif need_vae:
            for idx, (image, frame_idx) in enumerate(zip(frames, frame_indexes)):
                current_sequence_plan = {
                    'type': 'vae_image', 
                    'enable_cfg': int(enable_cfg), 
                    'loss': 0, 
                    'special_token_loss': 0,
                    'special_token_label': None,
                    'split_start': idx == 0,
                    'split_end': idx == len(frames) - 1,
                }
                if idx < len(frame_indexes) - 1:
                    current_sequence_plan['frame_delta'] = frame_indexes[idx + 1] - frame_idx
                data['sequence_plan'].append(current_sequence_plan)
                image_tensor = self.transform(image)
                height, width = image_tensor.shape[1:]
                data['image_tensor_list'].append(image_tensor)
                data['num_tokens'] += width * height // self.transform.stride ** 2

        return data


class ParquetStandardIterableDataset(DistributedIterableDataset):

    def __init__(
        self, dataset_name, dataset_type, transform, tokenizer, vit_transform, img_dir_1, 
        json_path, resolution, img_dir_2=None, sr_scale=None, 
        task_prompt=None, predict_reason=True, 
        local_rank=0, world_size=1, num_workers=8, data_status=None, **kwargs
    ):
        """
        img_dir_1: zoom in / viewchange: original images; shift: cropped images
        img_dir_2: zoom in: zoom-in images; shift: cropped images; viewchange: refined images / None
        json_path: path of the json file
        resolution: resize resolution of the image
        sr_scale: scale of the super-resolution of the original images
        task_prompt: task prompt type, "word" or "sentence"
        predict_reason: If True, text + image => text + image; if False, text + image => image
        """
        super().__init__(dataset_name, local_rank, world_size, num_workers)
        assert dataset_type in ['shift', 'zoomin', 'viewchange', 'viewchange_reverse']
        self.dataset_type = dataset_type
        self.transform = transform
        self.tokenizer = tokenizer
        self.vit_transform = vit_transform
        self.data_status = data_status
        self.sr_scale = sr_scale
        self.resolution = resolution
        self.task_prompt = task_prompt
        self.predict_reason = predict_reason
        if self.dataset_type == 'zoomin':
            input_dir, tgt_dir = img_dir_1, img_dir_2
        if self.dataset_type == 'shift':
            assert img_dir_2 is None and sr_scale is None
            input_dir, tgt_dir = img_dir_1, img_dir_1
        if self.dataset_type == 'viewchange' or self.dataset_type == 'viewchange_reverse':
            assert sr_scale is None
            input_dir = img_dir_1
            if img_dir_2 is None:
                print("Viewchange dataset: img_dir_2 is None, use img_dir_1 as tgt_dir")
                tgt_dir = img_dir_1
            else:
                print("Viewchange dataset: img_dir_2 is not None, use img_dir_2 as tgt_dir")
                tgt_dir = img_dir_2

        self.data_paths = self.get_data_paths(json_path, input_dir, tgt_dir)
        self.set_epoch()
        print(f"Created dataset from {json_path}")
        print(f"Data type: {dataset_type}, Data length: {len(self.data_paths)}")

    def get_data_paths(self, json_paths, input_dirs, tgt_dirs):
        json_paths = [json_paths] if isinstance(json_paths, str) else json_paths
        input_dirs = [input_dirs] if isinstance(input_dirs, str) else input_dirs
        tgt_dirs = [tgt_dirs] if isinstance(tgt_dirs, str) else tgt_dirs
        assert len(json_paths) == len(input_dirs) == len(tgt_dirs)

        row_groups = []
        for json_path, input_dir, tgt_dir in zip(json_paths, input_dirs, tgt_dirs):
            with open(json_path, 'r') as f:
                data = json.load(f)
        
            for img_name in data.keys():
                for ratio in data[img_name].keys():
                    pair_list = data[img_name][ratio]
                    for pair in pair_list:
                        input_path = os.path.join(input_dir, pair["pair"][0])
                        tgt_path = os.path.join(tgt_dir, pair["pair"][1])
                        prompt = get_prompt(self.dataset_type, self.task_prompt)
                        reason_text = pair["text"]
                        if self.dataset_type in ["shift", "zoomin"]:
                            # 1/3: auto_static, 1/3: auto_dynamic, 1/3: dataset_type
                            random_num = random.random()
                            if random_num < 0.33:
                                prompt = get_prompt("auto_static", self.task_prompt)
                            elif random_num < 0.66:
                                prompt = get_prompt("auto_dynamic", self.task_prompt)
                            else:
                                prompt = get_prompt(self.dataset_type, self.task_prompt)
                        elif self.dataset_type == "viewchange":
                            # 1/2: auto_dynamic, 1/2: dataset_type
                            if random.random() < 0.5:
                                prompt = get_prompt("auto_dynamic", self.task_prompt)
                            else:
                                prompt = get_prompt(self.dataset_type, self.task_prompt)
                        elif self.dataset_type == "viewchange_reverse":
                            # 100%: dataset_type
                            prompt = get_prompt(self.dataset_type, self.task_prompt)
                        row_groups.append((input_path, tgt_path, prompt, reason_text, ratio))

        return row_groups

    def parse_row(self, row):
        raise NotImplementedError

    def __iter__(self):
        file_paths_per_worker, worker_id = self.get_data_paths_per_worker()
        if self.data_status is not None:
            global_row_group_start_id = self.data_status[worker_id][0]
            row_start_id = self.data_status[worker_id][1] + 1
        else:
            global_row_group_start_id = 0
            row_start_id = 0

        print(
            f"rank-{self.local_rank} worker-{worker_id} dataset-{self.dataset_name}: "
            f"resuming data at global_rg#{global_row_group_start_id}, row#{row_start_id}"
        )

        while True:
            file_paths_per_worker_ = file_paths_per_worker[global_row_group_start_id:]
            for global_row_group_idx, (input_path, tgt_path, prompt, reason_text, ratio) in enumerate(
                file_paths_per_worker_, start=global_row_group_start_id
            ):
                row = {
                    "input_path": input_path, 
                    "tgt_path": tgt_path, 
                    "prompt": prompt, 
                    "reason_text": reason_text, 
                    "ratio": ratio, 
                }
                data = self.parse_row(row)
                if len(data) == 0:
                    continue
                data['data_indexes'] = {
                    "data_indexes": global_row_group_idx,
                    "worker_id": worker_id,
                    "dataset_name": self.dataset_name,
                }
                yield data

            global_row_group_start_id = 0
            print(f"{self.dataset_name} repeat in rank-{self.local_rank} worker-{worker_id}")
