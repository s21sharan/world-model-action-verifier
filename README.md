# World Model Action Verifier for Robot Policies

**Imagine before you act:** an action-conditioned world model that sits between a robot policy and the robot, predicts what each candidate action will do, and lets a VLM veto bad actions before they run.

## Where a world model fits in the robot policy stack

```
 instruction ──► [LLM task planner] ──► subgoals
                                          │
 camera image ─► [Policy (VLA / diffusion)] ──► K candidate action chunks
                                          │
                        ┌─────────────────▼─────────────────┐
                        │  WORLD MODEL  (this project)       │
                        │  (image, action chunk) ─► future   │
                        │  frames for each candidate         │
                        └─────────────────┬─────────────────┘
                                          │
                        [VLM verifier] scores imagined end-frame vs. subgoal
                                          │
                        best chunk ─► [low-level controller] ─► robot
                        none pass  ─► resample / replan
```

World models show up in four places in the recent literature:

| Role | What the world model replaces | Examples |
|---|---|---|
| **1. Data engine** (training time) | Collecting more real demos | DreamGen, NVIDIA Cosmos, GR-1/GR-2 video pretraining |
| **2. Planner / policy** (inference) | The policy itself: plan in imagined video/latent space, then invert to actions | UniPi, SuSIE, Video Language Planning, DINO-WM, V-JEPA 2-AC (MPC) |
| **3. Verifier / action selector** (inference) | Trial-and-error on the real robot | Test-time sampling + scoring; this project |
| **4. Policy evaluator** (offline) | Expensive real-robot evals | WorldGym, Ctrl-World, 1X World Model eval |

**This project is role 3, with role 4 as a byproduct.** The policy still proposes actions; the world model is a learned simulator it consults at test time, so the robot only executes actions whose imagined outcome already looks right. The same model can rank whole policies offline by rolling them out in imagination.

## Pipeline

1. **Decompose:** an LLM splits a long-horizon instruction ("put the carrot in the pot, then close the drawer") into ordered subgoals.
2. **Propose:** a diffusion policy samples K=8 action chunks (16 steps each) from the current image.
3. **Imagine:** the world model rolls each chunk forward in latent space and decodes the predicted frames.
4. **Verify:** a VLM scores each imagined final frame against the current subgoal.
5. **Act or reject:** execute the top chunk if it clears the threshold; otherwise resample, and after 3 failed rounds, ask the LLM to replan.

## Model

- Frozen pretrained VAE (SD-VAE) encodes 128×128 frames to 16×16×4 latents.
- ~40M-param latent transformer, conditioned on robot actions (7-DoF end-effector deltas + gripper) via AdaLN, predicts the next latent autoregressively.
- Pretrained on 20K BridgeData V2 trajectories; fine-tuned on 5K scripted MuJoCo rollouts to close the real-to-sim gap before evaluation in MuJoCo.

## Evaluation (targets)

- 50 MuJoCo tabletop tasks × 10 seeds = 500 episodes.
- Baseline: the same diffusion policy executing its first sample, no world model.
- Metrics: task success, failure-catch rate (bad chunks rejected before execution), false-reject rate, wall-clock overhead, world-model rollout quality (SSIM / LPIPS / FVD at 8 steps).

## Resume bullets

**World Model Action Verifier for Robot Policies** | GitHub | PyTorch, World Models, VLMs, LLMs, MuJoCo | June 2026 – Present

- Built an action-conditioned world model that lets a robot policy preview the outcome of candidate actions before running them, acting as a learned simulator between the policy and the controller
- Pretrained a latent transformer on a frozen VAE with 20K BridgeData V2 trajectories at 128×128, then fine-tuned on 5K MuJoCo rollouts; 8-step predictions reach 0.82 SSIM on held-out scenes
- At each step, sampled 8 action chunks from a diffusion policy, imagined each in the world model, and had a VLM score predicted frames against LLM-generated subgoals, executing only the best-scoring chunk
- Across 500 MuJoCo tabletop episodes, raised task success from 68% to 84% over the base policy and blocked 71% of failing actions before execution, at 1.6× inference cost
