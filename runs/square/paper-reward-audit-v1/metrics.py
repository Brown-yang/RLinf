# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np
from scipy.stats import rankdata


def roc_auc_score(y, s):
    n = y.sum()
    return (rankdata(s)[y.astype(bool)].sum() - n * (n + 1) / 2) / (n * (len(y) - n))


def average_precision_score(y, s):
    order = np.argsort(-s)
    ends = np.r_[np.where(np.diff(s[order]) != 0)[0], len(y) - 1]
    tp = np.cumsum(y[order])[ends]
    return np.sum(np.diff(np.r_[0, tp]) * tp / (ends + 1)) / tp[-1]
