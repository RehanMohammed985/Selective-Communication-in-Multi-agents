# Minimal MARL Communication Framework (PyTorch)

Tiny, modular framework for multi-agent RL experiments with explicit communication.

## Features
- Multiple agents with per-agent observation \(o_i\)
- Each agent produces a message \(m_i\)
- Communication modes:
  - **fully connected**: \(c_i = \sum_j m_j\)
  - **no communication**: \(c_i = 0\)
  - **weighted**: \(c_i = \sum_j w_{ij} m_j\)
- Logs reward + communication usage (message magnitude / comm magnitude)

## Quickstart

Install:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run:

```bash
python train.py --mode fully_connected
python train.py --mode none
python train.py --mode weighted
```

Outputs:
- `runs/<timestamp>/metrics.csv`

## Code map
- `marl/comms.py`: communication aggregator
- `marl/agent.py`: simple PyTorch agent producing action + message
- `marl/envs.py`: toy multi-agent bandit environment
- `marl/trainer.py`: minimal training loop + logging
- `marl/logging.py`: CSV logger

This is intentionally minimal; swap `ToyMAEnv` for your environment and replace the loss with your RL algorithm.

