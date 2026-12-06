# Physical assembly handoff

The exported simulator SFT is `runs/square/paper-reward-audit-v1/sft64-epoch4.pt`; use the adjacent `norm_stats.json`. For a recorded main-camera frame, run the following from the repository root. This command writes a block of eight normalized simulator commands to a new JSON file.

```bash
source runs/square/paper/9195a9e8/environment.sh
"$P" "$B/bench_policy.py" --checkpoint "$B/sft64-epoch4.pt" --stats "$B/norm_stats.json" --image "$CAMERA_FRAME" --output "$BLOCK_JSON"
```

Before physical execution, the operator registers the robot and controller version, seven command channels and units, axis signs and gripper polarity, camera placement and timing, control rate, workspace, stop/reset procedure, measured layout poses and reference photographs. Replay a site demonstration, then verify the direction and latency of a single command. Record the physical task instruction, site adaptation dataset, budget and policy version. Register fixture-specific limits on coverage and hole alignment and evidence for insertion; specify the deadline and final acceptance authority before collecting outcomes.

The file `manifests/real-layouts.csv` assigns three policies to 30 common layouts in balanced order. The terminal and full policy choices require the simulation comparison and site approval. The operator records the fields accepted by bench_trials.py in one JSON file per execution, preserving the initial photo and full episode video. Recovery requires a deviation followed by unassisted final completion.

```bash
"$P" "$F/bench_trials.py" record --db "$F/real.sqlite" --record "$EPISODE_JSON"
"$P" "$F/bench_trials.py" summary --db "$F/real.sqlite" --output "$F/tables/table_IV.csv"
```
