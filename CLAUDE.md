# CLAUDE.md

Read [AGENTS.md](AGENTS.md) for repository layout and commands.

## Key Commands
- `git submodule update --init --recursive` — fetch official `lucas-maes/le-wm` submodule (`third_party/le-wm`)
- `uv sync` — install environment (Python 3.12)
- `make test` — run pytest suite
- `make lint` — run `ruff check src tests scripts`
- `make format` — run `ruff format src tests scripts`
- `make smoke` — run end-to-end dummy test + `eval_planning.py +experiment=smoke_dummy`
