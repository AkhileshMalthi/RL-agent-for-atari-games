# Atari DQN for Pong

A Deep Q-Network (DQN) written in PyTorch that learns to play `ALE/Pong-v5` from screen pixels. The repository holds the training code, a trained checkpoint, an evaluation script and a FastAPI service that returns an action for a game state.

<img src="assets/demo.gif" alt="Recorded game of Pong: the agent's green paddle on the right leads the built-in opponent 20 to 11 near the end" width="320">

## What it does

- Trains a DQN agent on stacked 84x84 grayscale frames.
- Logs training metrics to MLflow and saves checkpoints that training can resume from.
- Evaluates a saved model with no random actions, and can record videos.
- Serves a model over HTTP with `/predict` and `/health`.
- Includes notebooks for training on [Kaggle](notebooks/train_on_kaggle.ipynb) and [Colab](notebooks/train_on_colab.ipynb).

This is the basic DQN with a replay buffer and a target network. It does not include Double DQN, dueling networks, prioritized replay or n-step returns.

## How it works

One training step:

1. The agent picks a random action with probability epsilon, otherwise the action with the highest predicted value.
2. The environment wrapper repeats that action for 4 environment steps and adds up the rewards.
3. It takes the pixel-wise maximum of the last two observations, converts it to grayscale and resizes it to 84x84.
4. The last 4 processed frames are stacked into a `(4, 84, 84)` state.
5. The transition goes into the replay buffer.
6. The agent samples 32 transitions and updates the network once.
7. Every 10,000 steps, the weights are copied to the target network.

The network has three convolution layers (32, 64 and 64 filters) with ReLU, then a 512-unit layer and one output per action.

| Setting | Value in `src/` |
| --- | --- |
| Replay buffer | 100,000 transitions, uniform sampling |
| Optimizer | Adam, learning rate 1e-4 |
| Discount (gamma) | 0.99 |
| Epsilon | 1.0 to 0.01, linear over about 1,000,000 steps |
| Loss | Huber (smooth L1) |
| Step limit | 10,000,000 |
| Early stop | 100-episode average reward of 18 |

[METHODOLOGY.md](METHODOLOGY.md) explains these choices in more detail.

## Design decisions

- **Frames are stored as `uint8` in preallocated arrays.** The network scales them to 0–1 on input. This keeps the buffer's memory use fixed.
- **A separate target network computes the training targets.** The targets then change only every 10,000 steps.
- **Rewards are clipped to [-1, 1], gradients are clipped to norm 1.0, and the loss is Huber.** Each one limits the size of a single update.
- **Training and inference have separate Docker images.** The inference image installs CPU-only PyTorch and copies only `model.py` and `app.py` from the source.

## Results

The saved output of the [Kaggle notebook](notebooks/train_on_kaggle.ipynb) shows a run that resumed from a 5,000,000-step checkpoint and stopped at 8,000,000 steps. Pong rewards range from -21 to +21.

| Measure | Value |
| --- | --- |
| 100-episode average reward at the end | 11.1 |
| Highest logged average in that run | 11.6 |
| Time for steps 5M to 8M (Tesla T4) | 7.7 hours |

- These are training scores, with epsilon at 0.01. The repository has no saved output from `evaluate.py`.
- The run did not reach the early-stop target of 18.
- The notebook output does not cover the first 5,000,000 steps.

The committed `final_model.pth` records step 8,000,000, which matches the end of that run.

More recorded games: [11](assets/episode_11.gif), [24](assets/episode_24.gif), [33](assets/episode_33.gif), [34](assets/episode_34.gif), [68](assets/episode_68.gif), [84](assets/episode_84.gif), [88](assets/episode_88.gif), [95](assets/episode_95.gif). In the last frame of each, the agent leads with 20 points and the opponent has 4 to 6. The scores are similar across files, so the numbers in the names do not show training progress.

## Run it locally

You need [Git LFS](https://git-lfs.com/) to download the model file.

```bash
git clone https://github.com/AkhileshMalthi/Atari-DQN.git
cd Atari-DQN
git lfs pull
```

### Inference API with Docker

```bash
docker compose up --build api
```

The API listens on `http://localhost:8000`. Check it at `/health`, or open `/docs` for the request schema.

`POST /predict` takes `{"state": ...}`, a nested list of shape `(4, 84, 84)` with values from 0 to 255. It returns `{"action": <number>}`. This script sends a blank state:

```python
import json
import urllib.request

state = [[[0] * 84 for _ in range(84)] for _ in range(4)]
request = urllib.request.Request(
    "http://localhost:8000/predict",
    data=json.dumps({"state": state}).encode(),
    headers={"Content-Type": "application/json"},
)
print(urllib.request.urlopen(request).read().decode())
```

The service reads two optional environment variables: `MODEL_PATH` (default `final_model.pth`) and `ACTION_DIM` (default `6`).

### Evaluate and train without Docker

You need Python 3.10 or newer and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python src/evaluate.py --episodes 100
uv run python src/evaluate.py --episodes 1 --record True
uv run python src/train.py
```

- Evaluation writes the average to `eval_results.txt`. Recorded videos go to `videos/`.
- Training uses a GPU if PyTorch finds one. The full replay buffer needs about 5.6 GB of RAM.
- Checkpoints go to `checkpoints/` every 50,000 steps. To continue from one, add `--resume checkpoints/checkpoint_<step>.pth`.
- If a local training run reaches the early-stop target, it overwrites `final_model.pth`.

### Evaluate and train with Docker

```bash
docker compose up --build evaluate
docker compose up --build train
```

The `train` service requires an NVIDIA GPU that Docker can access.

With Docker, `evaluate` prints the score, but `eval_results.txt` stays inside the container. `train` saves to `./checkpoints` on your machine. A `final_model.pth` written to the container's working folder is not copied out.

### Tests

```bash
uv run pytest tests/ -v
uv run ruff check src/
```

GitHub Actions runs both, and builds the two Docker images.

## Project structure

```text
src/          environment wrapper, model, agent, replay buffer, training, evaluation, API
tests/        pytest tests
notebooks/    Kaggle and Colab training notebooks
assets/       recorded games
.github/      CI workflow
```

## Limits

- `ALE/Pong-v5` already skips 4 frames per step, and the wrapper repeats each action for 4 steps. One agent action therefore lasts 16 game frames.
- The notebooks contain their own copy of the code and resize frames with a different method than `src/`. The committed model appears to come from the Kaggle run, so `evaluate.py` may give it slightly different frames than it trained on.
- Checkpoints do not include the replay buffer, so a resumed run starts with an empty one.
- `evaluate.py` reads only `final_model.pth`. To evaluate a checkpoint, copy it to that name.
- The inference image does not contain the model. Start it with `docker compose`, which mounts the file. Without it, `/predict` answers from untrained weights.
- The API has no authentication.

## License

[MIT](LICENSE)
