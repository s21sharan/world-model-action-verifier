# World Model Action Verifier for Robot Policies

**Imagine before you act.** A robot policy proposes several candidate action chunks. An action-conditioned world model imagines what each one will do, a VLM scores the imagined futures against the current subgoal, and only the best chunk runs on the robot. If none look good, the robot resamples or asks for a new plan.

## Where a world model fits in the robot policy stack

```
 instruction ──► [LLM planner] ──► subgoals (skill, object, target)
                                          │
 camera image ─► [diffusion policy] ──► K candidate action chunks
                                          │
                        ┌─────────────────▼─────────────────┐
                        │  WORLD MODEL  (this repo)          │
                        │  (frames, actions) ─► imagined     │
                        │  future frames per candidate       │
                        └─────────────────┬─────────────────┘
                                          │
                        [VLM verifier] scores each imagined future vs. the subgoal
                                          │
                        best chunk ─► robot          none pass ─► resample / replan
```

World models show up in four places in recent robot-learning work:

| Role | What the world model replaces | Examples |
|---|---|---|
| 1. Data engine (training) | Collecting more real demos | DreamGen, Cosmos, GR-1/GR-2 |
| 2. Planner / policy (inference) | The policy itself | UniPi, SuSIE, Video Language Planning, DINO-WM, V-JEPA 2-AC |
| **3. Verifier / action selector (inference)** | **Trial and error on the real robot** | **This repo** |
| 4. Policy evaluator (offline) | Real-robot evaluation | WorldGym, Ctrl-World |

This repo is role 3. The policy still decides what to try; the world model is a learned simulator it checks before acting.

## Components

| Piece | File | What it is |
|---|---|---|
| Environment | `wmav/envs/tabletop.py` | MuJoCo tabletop, floating parallel gripper, 3 blocks, 2 plates. 7-DoF delta action space matching BridgeData V2. |
| Task suite | `wmav/envs/tasks.py` | 50 instances from 21 templates: pick-place, stack, lift, and two-step "tidy up" tasks. |
| Scripted expert | `wmav/envs/scripted.py` | Privileged-state controller for demos (50/50 tasks clean, 39/50 with action noise 0.3). |
| VAE | `wmav/models/vae.py` | Frozen `stabilityai/sd-vae-ft-mse`: 128×128 frames ⇄ 4×16×16 latents. |
| World model | `wmav/models/world_model.py` | 8.0M-param latent transformer (256-d, 8 layers; a 28.7M config is included for larger GPUs), block-causal over frames, actions + data source injected with AdaLN-Zero, residual next-latent prediction. |
| Policy | `wmav/models/diffusion_policy.py` | Subgoal-conditioned diffusion policy (CNN image encoder + transformer denoiser) over 16-step chunks, DDIM sampling. |
| Planner | `wmav/verify/planner.py` | Claude turns an instruction into `(skill, object, target)` subgoals, constrained by a JSON schema. |
| Verifier | `wmav/verify/scorers.py`, `selector.py` | Claude scores each candidate's imagined frames 0–10; the selector executes the argmax or resamples. |
| Agent + eval | `wmav/verify/agent.py`, `scripts/run_eval.py` | Closed loop: run 8 of each 16-step chunk, then decide again. Baseline = the policy's first sample. |

## Training data

- **BridgeData V2:** a random 2,000-episode subset of the public LeRobot conversion (`IPEC-COMMUNITY/bridge_orig_lerobot`), primary camera resized to 128×128.
- **MuJoCo:** 5,000 rollouts on layouts separate from the evaluation layouts. Mix: 40% clean expert, 30% noisy expert, 30% expert with random action bursts. The noisy and perturbed rollouts show the world model what failures look like.

The world model is pretrained on Bridge, then fine-tuned on 80% MuJoCo / 20% Bridge replay. A learned source embedding tells it which domain it is in.

## Metrics

- **Rollout quality:** SSIM/PSNR of decoded imagined frames against the real ones over 8 steps on held-out episodes. Reported alongside a copy-last-frame baseline (the floor) and VAE reconstruction (the ceiling).
- **Task success:** over 50 tasks × N seeds, baseline vs. verified.
- **Failing actions blocked:** at every decision, each candidate is also executed in a cloned simulator to label it. A chunk is *failing* if it loses at least half a progress stage (drops or knocks a block). We count how often the chunk the baseline would have run is failing, and how often the verifier swapped it for a non-failing one. This labelling never affects the episode.
- **Inference cost:** wall-clock time per decision, verified ÷ baseline.

An **oracle scorer** (`--scorer oracle`) judges candidates by their true simulated outcome. It is an upper bound for analysis, not part of the method.

## Results

See [RESULTS.md](RESULTS.md). It only contains numbers produced by the scripts in this repo.

## Reproduce

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[dev]"
pytest -q

python scripts/download_bridge.py --episodes 2000            # ~10 min, public, no token
python scripts/generate_sim_data.py --episodes 5000
python scripts/encode_latents.py --src data/bridge --out data/bridge_latents.pt --fp16
python scripts/encode_latents.py --src data/sim --out data/sim_latents.pt --fp16

python scripts/train_policy.py
python scripts/train_world_model.py --stage pretrain
python scripts/train_world_model.py --stage finetune --init checkpoints/wm/pretrain_best.pt
python scripts/eval_world_model.py --ckpt checkpoints/wm/finetune_best.pt --source sim

# Closed loop. The VLM/LLM runs call the Claude API: copy .env.example to .env and set ANTHROPIC_API_KEY.
python scripts/run_eval.py --modes baseline --planner oracle --out outputs/eval_baseline
python scripts/run_eval.py --modes verify --planner oracle --scorer oracle --out outputs/eval_oracle
python scripts/run_eval.py --modes baseline verify --planner llm --scorer vlm --out outputs/eval_vlm
```

Any config value can be overridden from the command line, e.g. `stages.pretrain.steps=5000` or `eval.seeds=[0,1]`.

## Simplifications

- Subgoal advancement uses the simulator's success check in both baseline and verified runs. This isolates action selection; a full system would also ask the VLM whether a subgoal is done.
- The gripper is kept top-down: roll and pitch in the action are accepted (for Bridge compatibility) but ignored.
- The policy is trained in simulation only, at 64×64 input.
- Trained on a laptop (Apple M3 Pro, MPS), so model sizes and the Bridge subset are small.

## License

MIT
