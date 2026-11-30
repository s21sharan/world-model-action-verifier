PY ?= python

.PHONY: test data latents policy wm eval-baseline eval-oracle eval-vlm results

test:
	$(PY) -m pytest -q

data:
	$(PY) scripts/download_bridge.py --episodes 2000
	$(PY) scripts/generate_sim_data.py --episodes 5000

latents:
	$(PY) scripts/encode_latents.py --src data/bridge --out data/bridge_latents.pt --fp16 --batch-size 32
	$(PY) scripts/encode_latents.py --src data/sim --out data/sim_latents.pt --fp16 --batch-size 32

policy:
	$(PY) scripts/train_policy.py

wm:
	$(PY) scripts/train_world_model.py --stage pretrain
	$(PY) scripts/train_world_model.py --stage finetune --init checkpoints/wm/pretrain_best.pt
	$(PY) scripts/eval_world_model.py --ckpt checkpoints/wm/finetune_best.pt --source sim
	$(PY) scripts/eval_world_model.py --ckpt checkpoints/wm/finetune_best.pt --source bridge

eval-baseline:
	$(PY) scripts/run_eval.py --modes baseline --planner oracle --out outputs/eval_baseline

eval-oracle:
	$(PY) scripts/run_eval.py --modes verify --planner oracle --scorer oracle --out outputs/eval_oracle

# Calls the Claude API (needs ANTHROPIC_API_KEY).
eval-vlm:
	$(PY) scripts/run_eval.py --modes baseline verify --planner llm --scorer vlm --out outputs/eval_vlm

results:
	$(PY) scripts/make_results.py
