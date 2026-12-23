# Copyright (c) 2022 Zhengyang Chen (chenzhengyang117@gmail.com)
#               2026 Junjie LI (mrjunjieli@gmail.com)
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
'''Uncertainty-aware cosine scoring.

Same as :mod:`wespeaker.bin.score`, but the embedding covariance dumped by
:mod:`wespeaker.bin.extract_uncertainty` (``xvector_variance.scp``) is used
to rescale the cosine similarity:

    u = (alpha_1 * alpha_2)**gamma
    s = (u * cos(e1, e2)) / (1 + (u - 1) * |cos(e1, e2)|)
    alpha = sqrt( (e.e) / sum(e / (var + rho * c_d) * e) )

Here c_d is the per-dimension median of the training/cohort variances.
The defaults rho=1.0 and gamma=0.5 match the Gaussian-diagonal recipe.
Equivalently, ``|s| / (1 - |s|) = u * |c| / (1 - |c|)`` applies the
uncertainty weighting in similarity-odds space: it preserves the full boost
for moderate similarities while damping the effective weight toward 1 as
``|c| -> 1`` and keeping ``s`` strictly in ``[-1, 1]``.

Reference:
    U^3-xi: Pushing the Boundaries of Speaker Recognition by
    Incorporating Uncertainty. https://arxiv.org/abs/2601.15719
'''

import os
from pathlib import Path

import fire
import kaldiio
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm


def calculate_mean_from_kaldi_vec(scp_path):
    vec_num = 0
    mean_vec = None

    for _, vec in kaldiio.load_scp_sequential(scp_path):
        if mean_vec is None:
            mean_vec = np.zeros_like(vec)
        mean_vec += vec
        vec_num += 1

    return mean_vec / vec_num


def calculate_var_scale_from_scp(var_scp_path,
                                 cache_path=None,
                                 max_samples=200000):
    """Calculate the per-dimension median of training/cohort variances."""
    if cache_path is not None and os.path.exists(cache_path):
        return np.load(cache_path)
    chunks = []
    for _, var in kaldiio.load_scp_sequential(var_scp_path):
        chunks.append(np.asarray(var, dtype=np.float32))
    if not chunks:
        return 1.0
    variances = np.stack(chunks)
    if len(variances) > max_samples:
        selection = np.linspace(0, len(variances) - 1,
                                max_samples).astype(np.int64)
        variances = variances[selection]
    var_c = np.median(variances, axis=0)
    if cache_path is not None:
        np.save(cache_path, var_c)
    return var_c


def uncertainty_scale(emb, var, var_c=1.0, rho=1.0):
    """alpha = sqrt( (e.e) / sum(e / (var + rho * c_d) * e) )."""
    numerator = np.dot(emb, emb)
    denominator = np.sum(emb / (var + rho * var_c) * emb)
    return (numerator / denominator) ** 0.5


def trials_cosine_score(eval_scp_path='',
                        store_dir='',
                        mean_vec=None,
                        trials=(),
                        var_c=1.0,
                        rho=1.0,
                        gamma=0.5):
    if mean_vec is None or not os.path.exists(mean_vec):
        mean_vec = 0.0
    else:
        mean_vec = np.load(mean_vec)

    # each embedding may be accessed multiple times, here we pre-load them
    # into the memory
    emb_dict = {}
    for utt, emb in kaldiio.load_scp_sequential(eval_scp_path):
        emb = emb - mean_vec
        emb_dict[utt] = emb

    # the diagonal covariance lives next to the embeddings
    var_scp_path = os.path.join(os.path.dirname(eval_scp_path),
                                'xvector_variance.scp')
    if not os.path.exists(var_scp_path):
        raise FileNotFoundError(
            '{} not found, run wespeaker/bin/extract_uncertainty.py '
            'first'.format(var_scp_path))
    var_dict = {}
    for utt, var in kaldiio.load_scp_sequential(var_scp_path):
        var_dict[utt] = var

    for trial in trials:
        store_path = os.path.join(store_dir,
                                  os.path.basename(trial) + '.score')
        with open(trial, 'r') as trial_r, open(store_path, 'w') as w_f:
            lines = trial_r.readlines()
            for line in tqdm(lines,
                             desc='scoring trial {}'.format(
                                 os.path.basename(trial))):
                segs = line.strip().split()
                emb1, emb2 = emb_dict[segs[0]], emb_dict[segs[1]]
                var1, var2 = var_dict[segs[0]], var_dict[segs[1]]

                alpha_1 = uncertainty_scale(emb1, var1, var_c, rho)
                alpha_2 = uncertainty_scale(emb2, var2, var_c, rho)
                cos_score = cosine_similarity(emb1.reshape(1, -1),
                                              emb2.reshape(1, -1))[0][0]
                cos_score = float(np.clip(cos_score, -1.0, 1.0))
                u = (alpha_1 * alpha_2)**gamma
                cos_score = (u * cos_score) / (
                    1.0 + (u - 1.0) * abs(cos_score))

                if len(segs) == 3:  # enroll_name test_name target/nontarget
                    w_f.write('{} {} {:.5f} {}\n'.format(
                        segs[0], segs[1], cos_score, segs[2]))
                else:  # enroll_name test_name
                    w_f.write('{} {} {:.5f}\n'.format(segs[0], segs[1],
                                                      cos_score))


def main(exp_dir, eval_scp_path, cal_mean, cal_mean_dir, *trials,
         rho=1.0, gamma=0.5):

    print(cal_mean)
    if not cal_mean:
        print("Do not do mean normalization for evaluation embeddings.")
        mean_vec_path = None
    else:
        scp_path = os.path.join(cal_mean_dir, 'xvector.scp')
        print("Calculate mean statistics from {}.".format(scp_path))
        mean_vec = calculate_mean_from_kaldi_vec(scp_path)
        mean_vec_path = os.path.join(cal_mean_dir, 'mean_vec.npy')
        np.save(mean_vec_path, mean_vec)

    # scoring trials
    var_c = 1.0
    if cal_mean_dir:
        var_scp = os.path.join(cal_mean_dir, 'xvector_variance.scp')
        if os.path.exists(var_scp):
            var_c = calculate_var_scale_from_scp(
                var_scp, cache_path=os.path.join(cal_mean_dir,
                                                'var_scale_perdim.npy'))
            print("Uncertainty scale c_d = rho({}) * per-dim median of "
                  "train variance, range [{:.6f}, {:.6f}]".format(
                      rho, np.min(var_c), np.max(var_c)))
    store_score_dir = os.path.join(exp_dir, 'scores_uncertainty')
    Path(store_score_dir).mkdir(parents=True, exist_ok=True)
    trials_cosine_score(eval_scp_path, store_score_dir, mean_vec_path,
                        trials, var_c=var_c, rho=rho, gamma=gamma)


if __name__ == "__main__":
    fire.Fire(main)
