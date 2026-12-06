# Paired bench trials

The server has the 64-demo SFT checkpoint and its Square action normalization. The current actor consumes RGB from one main camera, a zero wrist image and a zero eight-channel state. The adapter emits eight normalized seven-channel simulator commands per image. The seventh channel controls the gripper. The bench controller needs the site's verified camera orientation, action frame, action scaling, gripper polarity, workspace and sequence timing before physical replay.

From the repository root, export one inference block for an actual recorded frame:

```bash
B=runs/square/paper-reward-audit-v1
P=/home/wy2025030152/RLinf/.venv/bin/python
export PYTHONPATH="$PWD" OMP_NUM_THREADS=4
"$P" "$B/bench_policy.py" --image "$CAMERA_FRAME" --checkpoint "$B/sft64.pt" --stats "$B/norm_stats.json" --seed 42 --output "$BLOCK_JSON"
```

Follow the within-layout order in real-layouts.csv. Before the first run for each layout, save its measured nut, peg and gripper poses, units, coordinate frame, reset tolerances and reference camera image in the site's layout file. Restore and verify that layout for the second policy. The paired database records the measured pose and observed outcome for each execution. The full-policy checkpoint is pending the simulation comparison. A simulated frame tests the inference entry point only.

```bash
"$P" "$B/real_trials.py" record --db "$B/real-layouts.sqlite" --layout "$LAYOUT" --policy "$ARM" --success "$SUCCESS" --pose-json "$(cat "$MEASURED_POSE_FILE")" --checkpoint "$CHECKPOINT" --log "$EPISODE_LOG"
"$P" "$B/real_trials.py" summary --db "$B/real-layouts.sqlite"
"$P" "$B/tables.py"
```

The on-site operator supplies SUCCESS as 1 or 0 after observing the episode, records controller and camera logs, and retains failed trials. The SQLite database is already initialized on this server.
