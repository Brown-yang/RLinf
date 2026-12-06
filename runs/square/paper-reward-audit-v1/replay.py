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

from pathlib import Path

import h5py
import numpy as np

from examples.embodiment.square_object_credit import square_env, square_frame

base = Path(__file__).resolve().parent
path = base.parent / "square_d0.hdf5"
env = square_env(str(path))


def execute(xml, state, commands):
    np.random.seed(42)
    env.reset()
    env.reset_to({"model": xml, "states": state})
    results = []
    for cmd in commands:
        env.step(cmd)
        results.append(env.get_state()["states"].copy())
    return np.stack(results), square_frame(env), env.is_success()["task"]


with h5py.File(path) as f:
    for demo in ("demo_137", "demo_684"):
        d = f["data"][demo]
        t = len(d["actions"]) - 30
        xml = d.attrs["model_file"]
        state = d["states"][t]
        actions = d["actions"][t : t + 16]
        # Replay the prefix to reconstruct controller state at the branch boundary.
        states, rgb, y = execute(xml, state, actions)
        other, img, z = execute(xml, state, actions)
        err = float(np.abs(states - other).max())
        print(
            demo,
            t,
            "boundary",
            t + 8,
            "state_max_abs",
            err,
            "pixel_max_abs",
            np.abs(rgb.astype(float) - img).max(),
            "same_success",
            y == z,
            flush=True,
        )
        assert (
            np.allclose(states, other, atol=1e-8, rtol=0)
            and np.array_equal(rgb, img)
            and y == z
        )
        np.savez_compressed(
            base / (demo + "-boundary.npz"),
            initial=state,
            xml=xml,
            prefix=actions[:8],
            boundary_state=states[7],
            validation_suffix=actions[8:],
        )
env.env.close()
