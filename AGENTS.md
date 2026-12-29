# Working on the analysis engine

Turns the clip of a rally into who did what, where and how fast. It is a worker of
`volleyball-monitoring-ai`: jobs come in and results go out through that project's SDK.

The code is the documentation: folders and names say where things are, the first lines of a file say why
it exists. Do not write new guides.

## Where things are

`pipeline.py` is the table of contents of an analysis; `worker.py` takes the jobs.

| Folder       | Answers                                                                 |
| ------------ | ----------------------------------------------------------------------- |
| `perception` | what does the per-frame model see (`runner`), as observations (`provider`) |
| `court`      | where is the court, how does the camera look at it                      |
| `players`    | who is on court: tracks, six a side, steady bodies, shirt numbers       |
| `ball`       | which ball, its way in 3D, its speed                                    |
| `touches`    | when is the ball touched (`marks`), by whom and how (`events`)          |
| `scan`       | where are the rallies in a whole film                                   |
| `identity`   | is it the same player as in another rally                               |

`tests` has the same folders. `tests/test_structure.py` says which folder may use which, and how long a
file may get. If it stops you, the code is in the wrong place.

## A request is a direction, not the whole order

1. Find where the question is answered now and change that place. Never a second way beside it.
2. Remove what the change replaces: code, setting, weights, test and text. One model, one way.
3. Think of what the request did not say: 25, 30, 50 and 60 pictures a second, a moving camera, a cut in
   the clip, a ball nobody sees, a hall never seen before, two rallies at once, a match that is live.
4. Prove it with numbers before and after, on marked rallies that were not used for the fit. Learned on
   one match and examined on the other is the figure that counts; the same match flatters.
5. Say what was measured, what got worse and what was not checked.

## What the code cannot tell you

- The per-frame model, the ball model, their weights and films are private. They lie on the host, are
  loaded by path and never enter this repository, an image, a test or a commit message.
- What that model calls the state of the ball or of a team is not to be trusted in a new hall. Touches
  are decided from how the ball moves, how near the hands are and what the players do.
- A touch that a person marked is an order: keep its place and its number.
- A single camera hides depth. Test the 3D ball with simulated flights too, not only against the picture.
- The card is shared by a live match. Load once, run in one thread, give memory back.
- An unsure answer is marked as unsure, never dressed up.

## Checks

```text
uv run ruff check . && uv run ruff format --check . && uv run pyright && uv run pytest
```

After a change of what `touches/signs.py` or `scan/rally_signs.py` measures the weights beside them have
to be fitted again (`scripts/fit_touches.py`, `fit_attacks.py`, `fit_rallies.py`). A release is the version
in `pyproject.toml`. Conventional Commits; commit only your own files.
