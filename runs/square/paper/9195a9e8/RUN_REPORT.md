# Checklist reconciliation at 9195a9e8

## Final simulation verification (items 08 and 15)

The [case readouts](figures/mechanism-cases.csv) compare the same recorded endpoint, raw Wan prediction and calibrated Wan prediction for both branches of each perturbation pair. We used the 100-demonstration, seed-11 response-calibrated model and all 64 held-out pairs. The selection rule was set before rendering and after the numerical evaluation: take the most negative, most positive and closest-to-zero change in absolute response magnitude error relative to raw Wan. These illustrative cases do not estimate the frequency of improvement.

| Case | Pair and figure | Change in error |
|---|---|---:|
| Largest improvement | [demo_524_32](figures/mechanism-demo_524_32.png) | −0.118323 |
| Largest deterioration | [demo_482_20](figures/mechanism-demo_482_20.png) | +0.100782 |
| Smallest absolute change | [demo_467_32](figures/mechanism-demo_467_32.png) | +0.000006 |

Rows denote the two branches, sorted by realized offset along the perturbation axis. Columns share each branch's observation history and eight executed commands. Displacement is the change in part-minus-hand and part-minus-target coordinates from the last history frame, measured by the same frozen image reader. Policy xyz is the mean of the next eight predicted translation commands in controller units. Recomputing the between-branch policy response reproduced the archived vectors to absolute tolerance 0.00001. Each figure has a corresponding server clip at `video/mechanism-<pair>.mp4`. Both final RGB images in each replay matched the cached simulator endpoints exactly before video encoding. All three 13-frame clips decoded successfully. [Video paths and SHA-256](figures/mechanism-video-sha256.txt)

An independent calculation checked 1,301 published simulation rows, including the 100 uncertain boundary intervals for each credit estimator, per-policy exact binomial intervals, paired and crossed-bootstrap outcomes, and 948 component rows with demonstration-clustered intervals. All seven simulation LaTeX tables agreed cell by cell with their CSVs. The single-policy 0/100 success interval is the two-sided exact binomial interval, approximately [0, 0.03622]. Paired bootstrap differences are identically zero on these observed layouts. [Verification inventory](independent-audit/final/verified-table-rows.csv)

Reproduce from the repository root with the server assets and a fresh audit output directory:

```bash
source runs/square/paper/9195a9e8/environment.sh
"$P" "$F/mechanism_panels.py"
"$P" "$F/replay_panel_clips.py"
"$P" "$F/verify_final_tables.py" "$(mktemp -d)"
```

The scoped simulation deliverables for items 08 and 15 are complete. Physical outcomes remain unmeasured.

## Status on December 9

The locked simulation training and evaluation queue finished on December 8 at 23:13 China Standard Time. All nine Web PPO policies timed out on all 100 shared evaluation starts. Table I has no direction-evaluable boundaries. The [independent recalculation](independent-audit/recomputed.csv) checked 200 boundary estimates, the episode counts for six equal-budget policies, and 384 response records. Remaining simulation deliverables include the matched-frame examples for item 08 and the remaining final table checks for item 15. Physical trials are deferred. The entries below record the experiment history.

Fast-forwarded from c785705d to 9195a9e8ddde3ee2e1c7f60948c33adb7e831900. Prior outputs remain under paper-reward-audit-v1. Commands, times and exit codes are recorded per stage under logs. All new measurements use a separate run directory.

| Item | Evidence and remaining acceptance work |
|---|---|
| 01 | A100 80 GB, environment and input digests recorded. CPU smoke passed. One new 13-frame window was exported. Wan generated the same endpoint twice with maximum difference zero. Visual inspection of projections.png located hand, nut and target on their respective rendered objects. Prior PPO checkpoint readback and parameter-change records are reusable. |
| 02 | Locked nested 20/100 training sets, 32 development and 32 untouched reward test trajectories, 100 credit and 100 evaluation starts. Prior inspection IDs excluded from new holdouts. Inventory includes all 1,000 demonstrations; recorded rewards in the inventory refer to transitions, image labels use a separate simulator-state query. |
| 03 | Reuse the four-epoch SFT64, its training-only statistics and Wan64. Prior 0/12 gives no positive baseline performance evidence. Formal 100-layout SFT evaluation started. Development stratified Wan image/object comparisons and expert trajectory assessment pending. |
| 04 | Frozen scorer and operating point reused. New natural-frequency expert audit and policy trajectories use the preregistered geometric near-negative definition. Expert test: 136/164 positives detected, 0/4,745 false positives. The 32-demo clustered within-scene AUROC is 1.000. Past generated-frame transfer remains weak and is reported separately from scorer validation. |
| 05 | Prior public Assembly101 montage provides five pilot windows only. Gated video downloads returned HTTP 401 from both mirror and origin. Additional independent recordings or authenticated access needed for the intended Web contrast. |
| 06 | Previous motion numbers used internal model outputs. Formal comparisons require a shared position readout on generated images, absolute-position control, and per-demo intervals. The locked high/low datasets are being assembled. |
| 07 | Prior +/-x pairs and response-loss code reusable. Need multiple boundaries/directions/amplitudes, realized offset and clipping statistics, geometry-only calibration. |
| 08 | Previous 16-pair response ablation retained as pilot. Formal component table, controls and example panels pending. |
| 09 | Existing simulator prefix replay passed on historical examples. Previous manual perturbations are diagnostic. New natural train-mode episode collection schedules one random observed block per credit trajectory; 32 independent continuations per side planned. |
| 10 | Old imagined after-boundary histories were generated. New audit must restore both observed histories, separate random streams, classify intervals touching zero as uncertain, and include terminal-minus-frozen-critic. Prior sign fractions cannot fill the formal table. |
| 11 | The raw arms have a durable launch queue following the empirical reward check and 100-demo export. Common initial layouts and evaluator checks implemented. A full arm requires the matched calibrated world and policy. |
| 12 | Existing actual Wan counters verified on pilot. Locked H=50, K=1, four diffusion steps, two matched outer updates and 2,650 matched Wan calls. Raw terminal group needs 53 outer updates at equal calls. Evaluation and wall time are separate. |
| 13 | Baseline inference entry and weights reused. BENCH.md covers inference, mapping, timing, site demonstration, photos and acceptance ownership. Site calibration pending. |
| 14 | Registered 30 layouts and 90 assignments across SFT, terminal PPO and full PPO. Recorder and summary created. Zero physical episodes observed. |
| 15 | Immutable input manifests, source and per-frame metrics are stored here. Release tables and reconstruction checks remain incomplete while jobs run. |

Both expert and policy audits finished in the two independent splits. On the expert reward test, specificity was 1.000, recall was 0.8293, average precision was 0.99794, and Brier score was 0.001257. All 1,262 aligned unsuccessful frames were below threshold. On the policy reward test there were no positives in eight episodes (408 sampled frames); all 408 were correctly scored below threshold. Policy recall is therefore unidentifiable. The development gate uses the within-trajectory ranking of success versus geometric alignment, not threshold accuracy on easy frames.

Seed 11 of terminal-only raw-Wan PPO completed two full-length outer updates (400 imagined steps per trajectory), with exactly 50 then 100 cumulative generator calls. Its checkpoint is checkpoints/raw-terminal-n2-s11/policy.pt. Run completion and training loss do not establish simulator success. Rollouts share the frozen four-epoch SFT64, Wan64, and augmented scorer. The natural-episode sampler stores exact pre- and post-action histories and states; the first paired reset/continuation smoke test and raw-Wan readout completed. The official gated Assembly101 recording returned 401 from both endpoints. Searching upstream open PRs/issues found no matching Square action-credit work.

Live jobs are named sq9195_raw, sq9195_eval, sq9195_eval_queue, sq9195_boundaries, sq9195_ref and sq9195_wancredit. Low/high component controls, calibration pairs, fixed landmark measurement and expert replays have separate sq9195_ sessions. For current counts see progress/runs.csv, progress/ppo-updates.jsonl and progress/policy-episodes.jsonl. Use tmux attach -t SESSION to inspect an active job. Simulation and imagined branch samplers resume by demo, side and repetition. Each policy layout has an atomic completion file. Wall-time GPU hours are shared-device allocation times. The bench plan contains zero observed physical trials.

The Table III evaluator uses a frozen image landmark reader. For each held-out trajectory, the image comparison includes one moving, one near-target and one static window. The primary displacement metric averages eight frames. The endpoint is reported separately. Paired response measurements use common policy noise for the two real and two imagined endpoints. The direction metric counts positive dot products among pairs above the tenth percentile of real development response magnitudes. Held-out amplitude 0.25 is reported separately. Means and bootstrap intervals use the demonstration as the independent unit. The summary requires complete method-specific coverage for the corresponding endpoint. The raw response and calibrated scratch controls run independently of access to the Web recordings.

The six-recording Assembly101 Web pilot trained on four complete recording IDs and evaluated two held out by ID. The ordered model exceeded the hold baseline in both displacement error measures. The recording inventory, per-window scores, exclusion decisions and reconstruction command are in [the pilot report](web-six-pilot/REPORT.md).

The [paired Square timeout diagnosis](timeout-diagnosis/REPORT.zh-CN.md) documents six expert completions and zero frozen-policy completions on eight development starts. The policy picked up no nuts. The nine raw-Wan PPO checkpoints and SFT each timed out on all 100 common evaluation starts, including the 2,650-call matched comparison. Exact per-seed budgets and checkpoint locations are in [the evaluated policy inventory](timeout-diagnosis/ppo_status.csv).

Across 32 held-out demonstrations (64 paired perturbations; 54 above the preregistered near-zero threshold), raw Wan agreed with the recorded policy response on 38/54 evaluable pairs. With equal demonstration and training-seed weights, direction agreement was 71.9% for raw Wan. With 20 training demonstrations, geometry-only and response-calibrated models each reached 65.6%. With 100 demonstrations the corresponding rates were 68.2% and 66.7%. Adding response calibration changed mean magnitude error by +0.00025 and −0.00063, respectively. The demonstration-clustered paired 95% intervals for all four response-versus-geometry contrasts included zero. These are controls with robot-trained relation models. The [paired comparisons](timeout-diagnosis/response_intervals.csv) and [per-seed counts](timeout-diagnosis/response_summary.csv) retain both aggregation schemes.

Table I contains all 6,400 independent simulator continuations. Both sides of every one of the 100 action boundaries had zero successes in 32 trials. All 100 reference intervals included zero, leaving zero direction-evaluable boundaries and an undefined sign accuracy.

## Follow-up nonphysical PPO comparison

After the raw-Wan runs, a three-seed calibrated-relation PPO comparison is now running with the same 20-demo high training starts, SFT64 initialization, scorer, H=50, K=1, four Wan denoising steps, two outer updates, and 100 paired evaluation starts. It uses the retained `robot-64-calibrated.pt` relation checkpoint and records actual Wan calls and GPU hours per seed. This is an additional calibrated-control comparison and does not include Web-initialized weights. Run script: `run_full_credit_seeds.sh`; tmux session: `sq9195_full_credit`. Each seed evaluates immediately after training, and completed checkpoints and per-episode records are retained.

The robot-calibrated (non-Web-initialized) PPO comparison finished for seeds 11, 23, and 37. Each used two updates and 2,650 Wan calls, then evaluated all 100 common starts. All three had 0/100 successes, 0 ever-success episodes, and 100/100 timeouts. Follow-up work now uses the retained six-recording Assembly101 ordered checkpoint, adapts it on the locked low/high Square training windows, adds policy-response calibration, and then runs the three Web-initialized PPO seeds. This sequential queue is `sq9195_web_credit`, launched from `run_web_calibrated_ppo.sh`.

## Web-initialized PPO outcome and Square image evaluation

The six-recording Assembly101 ordered checkpoint was adapted on the locked 20-demo and 100-demo Square windows, then response-calibrated. The high-data calibrated checkpoint trained three PPO seeds. All seeds used 2,650 Wan calls and were evaluated on the same 100 starts. Each produced 0/100 successes, 0 ever-success episodes, and 100/100 timeouts. The corresponding policy checkpoints and per-episode records remain on the server. The job exited successfully.

A follow-up table III image-readout job is running for the Web-initialized low/high robot adapters and high-data response-calibrated model on the existing development and untouched reward-test windows. It reuses all raw Wan generations and the fixed landmark reader. Session: `sq9195_web_image`; entry: `run_web_image_eval.sh`.

The first Web image-readout attempt stopped before producing measurements because the three local control symlinks used paths relative to the repository root instead of `checkpoints/controls/`. The symlinks were corrected, and the retry is active under `image-web-development-retry1`; the initial failure and retry are both retained in logs.

The locked 20/100 demonstration queue finished on December 8 at 23:13 CST. All nine locked Web PPO runs evaluated 100 layouts each with zero successes and 100 timeouts. The terminal arms consumed 100 Wan calls for two updates or 2,650 calls for 53 updates per seed. The credit arm used 2,650 calls for two updates per seed. In Table I all 100 boundaries have full-model predictions, and all reference intervals include zero. In Table III, averaging the per-demonstration direction rates over seeds, policy-response calibration changed the geometry-only rates from 56.25% to 58.33% at 20 training demonstrations and from 71.35% to 67.71% at 100. Magnitude errors changed from 0.05911 to 0.05470 and from 0.05152 to 0.05258, respectively. These descriptive comparisons use the locked splits. The earlier Web robot-adapter runs used 4/64 demonstrations.
