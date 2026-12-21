# Copyright (c) 2021 Hongji Wang (jijijiang77@gmail.com)
#               2022 Chengdong Liang (liangchengdong@mail.nwpu.edu.cn)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy
import math
import os

import fire
import kaldiio
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from wespeaker.dataset.dataset import Dataset
from wespeaker.dataset.dataset_utils import apply_cmvn, spec_aug
from wespeaker.frontend import *
from wespeaker.models.speaker_model import get_speaker_model
from wespeaker.utils.checkpoint import load_checkpoint
from wespeaker.utils.utils import parse_config_or_kwargs, validate_path


def _forward_wav_chunk(model, wav_chunk, test_conf, device):
    """Run frontend + optional CMVN/SpecAug + speaker model on one wav chunk."""
    chunk_len = torch.LongTensor([wav_chunk.shape[1]]).repeat(
        wav_chunk.shape[0]).to(device)
    features, _ = model.frontend(wav_chunk, chunk_len)
    if test_conf.get('cmvn', True):
        features = apply_cmvn(features, **test_conf.get('cmvn_args', {}))
    if test_conf.get('spec_aug', False):
        features = spec_aug(features, **test_conf['spec_aug_args'])
    outputs = model(features)
    return outputs[-1] if isinstance(outputs, tuple) else outputs


def _forward_wav_embedding(model, wavs, max_wav_samples, test_conf, device):
    """Run frontend + speaker model, balancing wav chunks if overly long."""
    total_samples = wavs.shape[1]
    if max_wav_samples is not None and total_samples > max_wav_samples:
        num_wav_chunks = math.ceil(total_samples / max_wav_samples)
    else:
        num_wav_chunks = 1

    wav_embeds, wav_weights = [], []
    for i in range(num_wav_chunks):
        start = (i * total_samples) // num_wav_chunks
        end = ((i + 1) * total_samples) // num_wav_chunks
        c_embed = _forward_wav_chunk(model, wavs[:, start:end], test_conf,
                                     device)
        if num_wav_chunks == 1:
            return c_embed
        wav_embeds.append(c_embed)
        wav_weights.append((end - start) / total_samples)

    weights = torch.tensor(wav_weights, dtype=torch.float32, device=device)
    return (weights[:, None, None] * torch.stack(wav_embeds, dim=0)).sum(dim=0)


def extract(config='conf/config.yaml', **kwargs):
    # parse configs first
    configs = parse_config_or_kwargs(config, **kwargs)

    model_path = configs['model_path']
    embed_ark = configs['embed_ark']
    wav_chunk_sec = configs.get('wav_chunk_sec', 30.0)
    batch_size = configs.get('batch_size', 1)
    num_workers = configs.get('num_workers', 1)

    # Since the input length is not fixed, we set the built-in cudnn
    # auto-tuner to False
    torch.backends.cudnn.benchmark = False

    test_conf = copy.deepcopy(configs['dataset_args'])
    frontend_type = test_conf.get('frontend', 'fbank')

    if frontend_type == 'tfmel':
        print('Loading checkpoint for tfmel model ...')
        ckpt = torch.load(model_path, map_location='cpu', weights_only=False)
        if 'model_config' in ckpt:
            model_config = ckpt['model_config'].copy()
            model_config['spec'] = None
        else:
            model_config = configs['model_args']
        model = get_speaker_model(configs['model'])(**model_config)
        print(f'Initializing {frontend_type} frontend ...')
        frontend_args_dict = test_conf.get(frontend_type + "_args", {}).copy()
        frontend_args_dict.setdefault('sample_rate',
                                      test_conf['resample_rate'])
        frontend = frontend_class_dict[frontend_type](**frontend_args_dict)
        model.add_module("frontend", frontend)
        if hasattr(model, 'prepare_for_frontend'):
            model.prepare_for_frontend(frontend_type)
        load_checkpoint(model, model_path)
    else:
        model = get_speaker_model(configs['model'])(**configs['model_args'])
        if frontend_type != 'fbank':
            frontend_args = frontend_type + "_args"
            print('Initializing frontend model (this could take some time) ...')
            frontend = frontend_class_dict[frontend_type](
                **test_conf[frontend_args], sample_rate=test_conf['resample_rate'])
            model.add_module("frontend", frontend)
        print('Loading checkpoint ...')
        load_checkpoint(model, model_path)
    print('Finished !!! Start extracting ...')
    device = torch.device("cuda")
    model.to(device).eval()

    # test_configs
    # test_conf = copy.deepcopy(configs['dataset_args'])
    test_conf['speed_perturb'] = False
    if 'fbank_args' in test_conf:
        test_conf['fbank_args']['dither'] = 0.0
    test_conf['spec_aug'] = False
    test_conf['shuffle'] = False
    test_conf['aug_prob'] = configs.get('aug_prob', 0.0)
    test_conf['filter'] = False

    dataset = Dataset(configs['data_type'],
                      configs['data_list'],
                      test_conf,
                      spk2id_dict={},
                      whole_utt=(batch_size == 1),
                      reverb_lmdb_file=configs.get('reverb_data', None),
                      noise_lmdb_file=configs.get('noise_data', None),
                      repeat_dataset=False)
    dataloader = DataLoader(dataset,
                            shuffle=False,
                            batch_size=batch_size,
                            num_workers=num_workers,
                            prefetch_factor=4)

    validate_path(embed_ark)
    embed_ark = os.path.abspath(embed_ark)
    embed_scp = embed_ark[:-3] + "scp"

    sample_rate = test_conf.get('resample_rate', 16000)
    max_wav_samples = (int(wav_chunk_sec * sample_rate)
                       if wav_chunk_sec and wav_chunk_sec > 0 else None)

    with torch.no_grad():
        with kaldiio.WriteHelper('ark,scp:' + embed_ark + "," +
                                 embed_scp) as writer:
            for _, batch in tqdm(enumerate(dataloader)):
                utts = batch['key']
                if frontend_type == 'fbank':
                    features = batch['feat']
                    features = features.float().to(device)  # (B,T,F)
                    if test_conf.get('cmvn', True):
                        features = apply_cmvn(
                            features, **test_conf.get('cmvn_args', {}))
                    if test_conf.get('spec_aug', False):
                        features = spec_aug(
                            features, **test_conf['spec_aug_args'])
                    outputs = model(features)  # embed or (embed_a, embed_b)
                    embeds = (outputs[-1]
                              if isinstance(outputs, tuple) else outputs)
                else:  # 'w2vbert', 's3prl', 'tfmel', etc.
                    wavs = batch['wav'].squeeze(1).float().to(device)  # (B,W)
                    embeds = _forward_wav_embedding(
                        model, wavs, max_wav_samples, test_conf, device)

                embeds = embeds.cpu().detach().numpy()  # (B,F)

                for i, utt in enumerate(utts):
                    embed = embeds[i]
                    writer(utt, embed)


if __name__ == '__main__':
    fire.Fire(extract)
