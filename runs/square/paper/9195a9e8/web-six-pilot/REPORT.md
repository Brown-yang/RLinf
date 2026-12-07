# Assembly101 relative-motion pilot

Six independent recording sessions use one fixed RGB view each (C10095, 1920 × 1080 at 60 Hz). The five new sessions were selected from the official fine-grained action annotations before retrieving video. The reused first session was identified visually in the earlier single-view pilot. Official 30 Hz annotation endpoints were multiplied by two to seek the original footage. Media sizes were checked before transfer and SHA-256 after transfer. The original recording was hard-linked into its own ID directory.

| Recording ID | Split | Raw bytes | Accepted / reviewed clips | Windows | Accepted operations |
|---|---|---:|---:|---:|---|
| nusar-2021_action_both_9011-a01_9011_user_id_2021-02-01_153724 | train | 824653792 | 2 / 3 | 78 | position tread, fasten tread |
| nusar-2021_action_both_9033-b04d_9033_user_id_2021-02-04_135802 | train | 383040990 | 2 / 2 | 40 | position cabin, position roller arm |
| nusar-2021_action_both_9036-b02a_9036_user_id_2021-02-17_162715 | train | 439094976 | 2 / 3 | 45 | position cabin, position dump bed |
| nusar-2021_action_both_9013-a28_9013_user_id_2021-02-02_134134 | train | 535333340 | 2 / 3 | 34 | position rear roof, position engine cover |
| nusar-2021_action_both_9016-b06a_9016_user_id_2021-02-17_141229 | validation | 504006311 | 2 / 3 | 51 | position tilter, position dump bed |
| nusar-2021_action_both_9083-a26_9083_user_id_2021-02-16_112714 | validation | 769003259 | 2 / 3 | 19 | position front bumper, position interior |

Full raw files are stored at `recordings/<recording ID>/C10095_rgb.mp4` on the server. Accepted overlays are indexed under `overlays/<recording ID>/<first frame>.mp4`. The exact paths for accepted and rejected clips, annotation boundaries, reviewed intervals and exclusion reasons are in `clip_manifest.csv`. Each interval is inclusive and uses zero-based indices into its sampled clip.

CoTracker3 offline followed a manually identified hand, workpiece and receiving assembly. Target markers may move with the receiving assembly. Review removed ambiguous object identity, background drift, and gaps caused by occlusion. Model scores were computed after segment review. Re-queries on the same action interval counted as the same clip. Label quality remains limited by visibility and tracker accuracy.

## Held-out displacement errors

| Recording | Method | Windows | Workpiece relative to hand MAE | Workpiece relative to target MAE |
|---|---|---:|---:|---:|
| nusar-2021_action_both_9016-b06a_9016_user_id_2021-02-17_141229 | hold | 51 | 0.001346 | 0.001004 |
| nusar-2021_action_both_9083-a26_9083_user_id_2021-02-16_112714 | hold | 19 | 0.001092 | 0.003069 |
| recording_macro | hold | 70 | 0.001219 | 0.002037 |
| nusar-2021_action_both_9016-b06a_9016_user_id_2021-02-17_141229 | random | 51 | 0.106385 | 0.063404 |
| nusar-2021_action_both_9083-a26_9083_user_id_2021-02-16_112714 | random | 19 | 0.103341 | 0.067668 |
| recording_macro | random | 70 | 0.104863 | 0.065536 |
| nusar-2021_action_both_9016-b06a_9016_user_id_2021-02-17_141229 | ordered | 51 | 0.001739 | 0.002151 |
| nusar-2021_action_both_9083-a26_9083_user_id_2021-02-16_112714 | ordered | 19 | 0.001381 | 0.004357 |
| recording_macro | ordered | 70 | 0.001560 | 0.003254 |
| nusar-2021_action_both_9016-b06a_9016_user_id_2021-02-17_141229 | shuffled | 51 | 0.001735 | 0.002146 |
| nusar-2021_action_both_9083-a26_9083_user_id_2021-02-16_112714 | shuffled | 19 | 0.001373 | 0.004367 |
| recording_macro | shuffled | 70 | 0.001554 | 0.003256 |

Each window contains five observations at 30 Hz and predicts the next observation. The score averages absolute x and y errors in relative displacement. Crop coordinates are mapped back to the original full-frame axes normalized to [−1, 1]. Hold predicts zero displacement. The macro row weights each independent recording equally. Neighboring six-sample windows overlap; the two held-out recordings limit generalization.

The ordered model has 0.000341 higher macro MAE than hold for workpiece-to-hand displacement.

The ordered model has 0.001218 higher macro MAE than hold for workpiece-to-target displacement.

## Training and reproduction

The existing `web` stage trained the relation GRU and shared motion readout from seed 42 on CPU for three epochs with AdamW and learning rate 0.001. The shuffled control used the same seed, windows and step count. Permutations affected only the first four history samples. The random control used the same untrained initialization. CoTracker3 inference ran on NVIDIA A100.

From the repository root with the prepared tracker traces, run `bash runs/square/paper/9195a9e8/web-six-pilot/train.sh`. It reconstructs the reviewed windows, trains both models and recomputes per-window errors. Checkpoints are stored locally at `web-six-pilot/checkpoints/ordered.pt` and `web-six-pilot/checkpoints/shuffled.pt` under the run directory. `checkpoint-sha256.txt` records their hashes.

These measurements concern short-horizon Web motion forecasting. They do not evaluate robot adaptation, action credit, or PPO success.

The six raw MP4s used 3,455,132,668 bytes including 824,653,792 reused bytes. FFmpeg decoded all six files through their final frames with error checking, and independently decoded the 17 reviewed overlays. Of those 17 clips, 12 supplied windows. Eight training clips supplied 197 windows, four validation clips supplied 70. The CoTracker3 checkpoint SHA-256 is `2670d4562ed69326dda775a26e54883925cd11b6fc9b24cb7aa9f8078bce7834`. The training entry and tracking functions were used from repository commit `ffe5999c` (experiment code was unchanged across the intervening progress commits).
