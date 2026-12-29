# volleyball-analysis-engine

The AI worker of [volleyball-monitoring-ai](https://github.com/henry753951/volleyball-monitoring-ai).

```text
clip of a rally
→ perception   people, poses, actions, ball and court, from every picture
→ players      one track for each, six a side
→ touches      when the ball is touched, by whom and how
→ ball         its way in three dimensions, its speed, where it lands
→ result       analysis data for the server, evidence for player identity
```

Beside that it finds the rallies in a film that is still coming in, and tells whether two tracks are the
same player. [AGENTS.md](AGENTS.md) says where everything is.

## What the host has to bring

Two models are private and are never downloaded or packaged:

| Setting                       | Folder                                                            |
| ----------------------------- | ----------------------------------------------------------------- |
| `VOLLYAI_PERFRAME_ROOT`       | the per-frame model with `infer.py` and `weights/`                |
| `VOLLYAI_MONO_ROOT`           | the 3D ball model                                                 |
| `VOLLYAI_PERFRAME_ACCELERATOR`| optional: a module that makes the per-frame model faster on this card |
| `VOLLYAI_FIXED_COURT_ROOT`    | optional: measured courts, `scripts/add_fixed_court.py` makes one |

Everything else in `src/volleyball_analysis_engine/config.py` has a default. Films may have any rate; of 50
or 60 pictures a second every other one is looked at.

## Run

```bash
uv sync --extra cu130 --extra models
uv run volleyball-analysis doctor --load-models
uv run volleyball-analysis-worker
```

On another computer with Docker and an NVIDIA card use the command that the site shows under AI Workers
(`scripts/join.sh`), or [docs/UBUNTU_DEPLOY.md](docs/UBUNTU_DEPLOY.md).
