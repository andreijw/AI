# Contributing Guidelines & Coding Standards — RL and Robot Navigation

Welcome to the **AI Reinforcement Learning Framework**! Follow these mandatory conventions and workflows when
contributing, writing code, refactoring components, or submitting pull requests.

---

## 1. Python & Reinforcement Learning Coding Standards

### Python Version & Type Safety

- **Python Compatibility**: Target Python 3.12+ (the version CI tests). Modern syntax such as `X | Y` unions and
  built-in generics (`list[int]`) is available natively.
- **Explicit Type Hinting**: All public classes, methods, and functions must declare explicit argument and return types
  using `typing` (`Dict`, `List`, `Tuple`, `Optional`, `Union`, `Callable`, `Any`) and `numpy.typing` (`NDArray`).
- **Type Checking**: Code must pass `mypy` without errors before submission.

### Gymnasium API Conventions

- **Gymnasium v1.0+ Signatures**: Always expect and process `terminated` (task completion/failure) and `truncated`
  (time limit expiration) as separate boolean outputs from environment steps:
  `obs, reward, terminated, truncated, info = env.step(action)`
- **Resource Management**: Always ensure environments are closed cleanly using `env.close()` or context managers to
  prevent memory leaks and process zombies.
- **Standardized Vectorized Interfaces**: When utilizing vectorized rollouts (a `gym.vector.VectorEnv` built over a
  wrapper), interact through standard batch semantics.

### Pure NumPy Mathematical Integrity

- **Framework Independence**: Agent neural networks and policy representations are implemented in pure NumPy; that
  version of every agent is the default and the reference. The one exception is an optional PyTorch backend for
  off-policy agents, DDPG, TD3 and SAC so far (`TorchDDPGAgent`, `TorchTD3Agent`, `TorchSACAgent` on the shared
  `TorchOffPolicyAgent`, chosen with `backend: torch`):
  - It lives only in `packages/rl-core/src/rl_core/agents/torch_*.py`, subclasses the NumPy agent and overrides only its
    gradient steps; nothing imports those modules except `BaseAgent.class_for_config`, through the agent's `BACKENDS`
    (`tests/test_source_conventions.py` enforces both).
  - It must train as the NumPy agent does: in float64 on the CPU it matches it to rounding
    (`tests/test_torch_backends.py`), and its checkpoints are the NumPy agent's format.
  - PyTorch is never a required dependency: it is the `[torch]` extra, and CI does not install it.
  - TensorFlow, JAX and other frameworks remain out.
  - Exporting is not training: the ONNX export's `onnx` and `onnxruntime` (the `[onnx]` extra) are imported only inside
    the functions of `packages/rl-core/src/rl_core/export/onnx_model.py` (`tests/test_source_conventions.py` enforces
    it).
- **Numerical Stability**:
  - Use the shared numerically stable softmax, `rl_core.agents.softmax.stable_softmax`, which computes
    `exp(z - max(z))` per row to prevent overflow; do not write another copy.
  - Safeguard logarithms and divisions: use small epsilon offsets (e.g., `np.log(probs + 1e-8)`) to prevent `NaN` or
    negative infinity values.
  - Clip probability ratios and gradients where applicable (e.g., PPO surrogate clipping in `[1 - eps, 1 + eps]`).

### Determinism & Reproducibility

- **Seeding**: Support deterministic runs by propagating explicit random seeds to environments, agents and buffers.
  Every component that draws random numbers owns a generator from `rl_core.seeding.derive_rng(seed, stream)`, one
  named stream per role (`WRAPPER_STREAM`, `AGENT_WEIGHTS_STREAM`, `AGENT_EXPLORATION_STREAM`, `AGENT_REPLAY_STREAM`,
  `AGENT_EVAL_STREAM`, `EVAL_STREAM`): Gymnasium seeds an environment's start states exactly like
  `np.random.default_rng(seed)`, so a component seeded that way would draw the environment's numbers. Never call
  `np.random.seed`, the global `np.random.*` functions, or `default_rng(seed)` in an agent
  (`tests/test_source_conventions.py` fails if one appears; `tests/test_random_streams.py` checks that no two
  generators of an agent repeat each other's numbers).
- **Seeded environments**: A wrapper applies its constructor seed on the first `reset()` and then continues the
  sequence, so a seeded run is reproducible and every episode starts from a different state. Pass `reset(seed=...)`
  only to restart that sequence deliberately.

---

## 2. Code Style & Automated Formatting

Formatting and linting rules are strictly enforced by Ruff and configured in `pyproject.toml`.

Always run formatting and linting checks locally before committing:

```bash
# Auto-fix linting issues and reformat code
ruff check --fix .
ruff format .

# Check static typing
mypy
```

- **Versions are defined once** (`tests/test_versions.py`). Every third-party package the development environments, CI
  and the Release workflow install is pinned exactly in `requirements-lock.txt`, and every install passes it as
  constraints (`pip install -r requirements-dev.txt -c requirements-lock.txt`). To bump one, change its line there,
  or merge Dependabot's weekly pull request, and let CI run on it; a pin must still satisfy the floor its distribution
  declares. `requirements-dev.txt` names the tools without versions. The distributions' `pyproject.toml` files hold
  floors only, one per package across all three, so a robot or a game installing a release is not held to the pins.
  Python's version is `.python-version`. Pre-commit runs this `.venv`'s Ruff, mypy and Bandit, so it agrees with CI;
  the hooks call `ruff`, `mypy` and `bandit` from PATH, so **commit from the activated virtual environment**.
- **Line Length**: Max 100 characters for Python source code.
- **Import Sorting**: Handled automatically by Ruff (`I` rules).
- **Documentation**: All public modules, classes, and methods must have descriptive docstrings explaining parameters,
  return types, and raised exceptions.

---

## 3. Testing Requirements & TDD Workflow

- **Test-Driven Development (red → green → refactor)**: Write failing unit/integration tests in `tests/` that encode the
  acceptance criteria *before* implementing production logic, make them pass with the minimum code, then refactor with
  the tests green. See [§4 Steps 4–6](#step-4--red-write-failing-tests-first).
- **Run the Test Suite**:

```bash
# Run pytest with coverage reporting
pytest

# Run tests quietly
pytest -q

# Run them on four cores (pytest-xdist)
pytest -q -n 4
```

- **Coverage Floor**: CI fails below 90% branch coverage of the packages and `benchmark.py`
  (`pytest -n auto --durations=25 --cov-report=xml --cov-branch --cov-fail-under=90`); new code comes with the tests
  that cover it.
- All tests must pass cleanly (`0 failed`) before submitting a pull request.
- An exception raised in a `__del__` during the tests fails the test that triggered it: `pyproject.toml` turns
  pytest's `PytestUnraisableExceptionWarning` into an error, so such a failure means an object is torn down
  half-built or a resource is left open.

---

## 4. Feature & Bug Workflow

This workflow is the single source of truth for humans and every AI assistant (see `CLAUDE.md` and `GEMINI.md`).
Follow these steps **in order** for every new feature or bug fix. Do not skip or reorder steps.

**Who decides what.** When an AI assistant does the work, the maintainer makes three decisions: which work to do,
whether the plan is right (step 3, after it has been reviewed), and when to commit (after step 6's gates have
passed). The assistant makes the implementation, test and refactoring choices in between and reports them. Committed
hyperparameters and published benchmark numbers, scope, new dependencies and changes under `.github/` always go to
the maintainer.

**Skills.** In Claude Code each step is carried out by a skill in [`.claude/skills/`](.claude/skills/), started by
`dev-loop`. Setup:
[docs/ai-assistants.md → AI Assistant Skills](docs/ai-assistants.md#ai-assistant-skills). Other assistants and human
contributors can read the same files as checklists.

| Step | Skill |
| :--- | :--- |
| 0–3 Branch, roadmap item and plan | `dev-loop`, with `algorithm-crafter` for algorithm work and the plan reviewed by `architect` |
| 4 Tests first | `test-crafter` |
| 5 Implement | `dev-loop` |
| 6 Regressions, duplication and gates | `test-crafter` (mutation checks), `cleanup`, `experiment-runner` (learning run), then `pr-reviewer` |
| 7–9 Manual testing, completion, PR | `doc-sync`, then the `dev-loop` hand-off |
| A run that does not learn | `training-doctor`, before any hyperparameter is changed |

### Step 0 — Create a branch

- Start from an up-to-date `develop` and create one branch per roadmap item:

```bash
git checkout develop
git pull
git checkout -b feature/<kebab-case-name>   # or fix/<kebab-case-name> for bugs
```

- Never work directly on `develop`. All steps below happen on this branch.

### Step 1 — Update the roadmap

- Find the matching item in `docs/roadmap.md`. If none exists, add it under the appropriate phase.
- Flesh out the item: write a clear description, acceptance criteria, and known edge cases.
- Mark the item **In Progress**.
- The roadmap item is confirmed together with the plan in step 3. Stop here first only if the scope or the intended
  behaviour is unclear.

### Step 2 — Finalize the work item

- Incorporate any feedback from the confirmation step into `docs/roadmap.md`.
- Clarify scope, algorithmic constraints (pure NumPy, Gymnasium v1.0+ API), and explicit out-of-scope items.
- The work item is now locked — no scope changes without repeating steps 1–2.

### Step 3 — Plan the solution

- Identify every file, class, function, and configuration that needs to change.
- **Check existing components first** — search `packages/rl-core/src/rl_core/` and the challenge packages for similar
  logic before writing anything new (e.g. `rl_core/agents/base_agent.py` `BaseAgent`, whose save, load and
  checkpoint hooks are `CheckpointMixin`'s in `rl_core/agents/checkpointing.py`,
  `rl_core/agents/actor_critic_base.py` `ActorCriticBase`, the `environments/make_env.py` factories, `rl_core/utils/`).
  Plan to reuse or extend rather than duplicate.
- Design clean abstractions; avoid one-off inline logic for anything with a natural architectural boundary.
- For a change to a hyperparameter, a schedule or an update rule, walk the numbers through a typical run before
  proposing them. For new maths, write down the array shapes and the hand-derived gradients.
- Highlight any breaking changes, config schema updates, checkpoint format changes, or numerical stability
  considerations.
- Have the plan reviewed for structure (the `architect` skill) and revise it.
- **Stop here: share the reviewed plan and the roadmap item with the user and wait for approval** before touching
  any code.

### Step 4 — Red: write failing tests first

- Add or update tests in `tests/test_*.py` that encode the **expected behavior** defined in step 2.
- Cover happy paths **and** edge cases (e.g., state bounds, action clamping, terminal vs. truncated states,
  reproducibility under a fixed seed).
- A hand-written backward pass gets a finite-difference gradient check (`assert_gradients_match` in
  `tests/helpers.py`). For a bug, the first test reproduces the bug.
- Run only the affected tests and confirm they **fail for the right reason** (an assertion or missing feature, not an
  import or syntax error):

```bash
pytest tests/test_<area>.py
```

### Step 5 — Green: implement the minimum code

- Write only the code needed to make the failing tests pass.
- Follow the coding standards in [§1](#1-python--reinforcement-learning-coding-standards) and the formatting rules in
  [§2](#2-code-style--automated-formatting).
- Run the validate commands after each logical chunk of work:

```bash
ruff check .
ruff format --check .
mypy
pytest
```

### Step 6 — Refactor: fix regressions and remove duplication

- Run the full test suite: `pytest`. Keep it green throughout this step.
- Fix any failures caused by your changes by updating the **implementation**, not the tests.
- Only change a test if it was demonstrably wrong to begin with — document why in the PR.
- **Scan for code duplication** introduced or exposed by this change — repeated patterns across agents, environment
  wrappers, or training loops. Extract it into a shared helper before marking the step done. Do not defer it.
- Run the security and duplication audits that CI's `Checks` job runs on every pull request:

```bash
bandit -r packages/ benchmark.py -ll
pylint packages/*/src benchmark.py --disable=all --enable=duplicate-code --min-similarity-lines=20 --ignore-imports=yes --ignore-signatures=yes
```

- **Prove the tests can fail** (mutation check): break each new rule in the smallest way, confirm a named test
  fails, and undo the break (`.claude/skills/test-crafter/scripts/mutation_check.py` automates this). List the
  mutations in the PR.
- **Show that it still learns** when the change touches an update rule, a loss, a network, the trainer or a committed
  config: seeded runs through `benchmark.py` with `--output-dir` and `--report` pointing outside the repository,
  so saved runs and `docs/benchmarks/` are untouched. A few-episode smoke run is not evidence of learning.
- **Pass every gate** before asking for a commit: `ruff check .`, `ruff format --check .`, `mypy`, `pytest`, the
  two audits above, and a review of the final diff by someone who did not write it (the `pr-reviewer` skill in a
  fresh agent).

### Step 7 — Request manual testing

- Ask the user to manually verify the feature before it is considered done.
- Provide specific, actionable testing instructions: runnable commands (e.g.
  `python train.py --config configs/cartpole_ppo.yaml`, `python examples/demo_env_features.py`), expected metrics
  (rewards, episode lengths, convergence thresholds), and log output to look for.
- Reference the relevant rows in [TESTING.md](TESTING.md) (e.g. `ENV-*`, `TR-*`, `CKPT-*`).
- **Wait for the user's sign-off** before proceeding to step 8.

### Step 8 — Mark the feature complete

- Once the user confirms the feature works as expected, complete the roadmap item in the same commit:
  - Remove it from `docs/roadmap.md`, first moving any live follow-up to the open item it belongs to.
  - Add a condensed entry to [CHANGELOG.md](CHANGELOG.md) under today's date (`## <date>`, created if it is not
    already the newest section; `Added`, `Changed` or `Fixed`): what changed, the branch, and the measured results
    a reader would quote. The PR carries its own entry, so it merges complete and nothing is dated afterwards.
  - An item delivered over several PRs stays `[~]` with a progress note until the last of them completes it.
- If the feature introduced new manual test procedures, add them to [TESTING.md](TESTING.md).
- If `.github/workflows/` changed, run `python scripts/sync_workflow_docs.py` to refresh the README workflow list.

### Step 9 — Open the Pull Request

- Push the branch and open a PR into `develop`.
- Write the description exactly according to [.github/pull_request_template.md](.github/pull_request_template.md):
  summarize the changes, complete the checklist, detail verification steps, and list all files modified.

### Pull requests and approval

- Changes reach `develop` only through pull requests. Direct pushes, force pushes and deleting `develop` are blocked,
  and every commit must be signed.
- These CI checks must pass before a pull request can merge: `Checks` (Ruff, MyPy, Bandit, pylint duplicate-code,
  markdownlint, workflow list) and `Unit Tests`, both in `.github/workflows/ci.yml`. CodeQL scanning and a Copilot
  review also run on every pull request. A pull request that changes only documentation skips the Python steps
  and still reports both checks; `Checks` still runs Ruff there, and
  `python scripts/check_doc_links.py --python-blocks` lints every `python`, `py` and `python3` block in the
  Markdown (syntax errors and the rules that need no other code). A snippet is a fragment, so `F821`, `F401`, `I001`,
  `B018` and `B007` are off (`BLOCK_IGNORES` in that script; add a code only with a block that needs it) and a
  misspelt name goes unnoticed. Tag a block that cannot pass alone `text`, or put
  `<!-- check-doc-python: skip -->` before its fence, with a blank line between (markdownlint's MD031). A fence
  indented four or more spaces is not seen.
- The maintainer owns every file ([.github/CODEOWNERS](.github/CODEOWNERS)), so a pull request from anyone else
  needs the maintainer's approval to merge. A new push dismisses an earlier approval.
- Contributions from forks are welcome: open the pull request against `develop` and the maintainer will review it.

---

## 5. Generated Artifacts (Logs & Checkpoints)

Training runs and the test suite write bulky outputs that must never be committed.

- **Documentation media** — the frames and short clips that the docs show are committed, and live in
  `docs/images/` only, as `.png` (at most 60 KiB each) or `.gif` (at most 600 KiB each), and all of them together
  within 6 MiB: git keeps every version, so the budget is per regeneration of the whole set. Each file is listed in
  `scripts/doc_media.json` with the command that made it, and linked from a Markdown page;
  `scripts/check_doc_sources.py` enforces all of this in CI's `Checks` job. `benchmark.py` writing a tracked report
  puts its learning curves in `docs/images/benchmarks/` and lists them itself; with `--report` elsewhere it writes
  nothing under `docs/`. A video, a checkpoint or a plot anywhere else is still training output. Diagrams are
  Mermaid in the Markdown, not images (the `doc-sync` skill).
  `scripts/make_doc_media.py` makes every entry that has a `recipe` (`--all`, or the paths named) from a seeded episode
  of the recipe's config (a `sonar`, `motor` or `exploration` recipe: one of the figures `scripts/sonar_figures.py`,
  `motor_figures.py` or `exploration_figures.py` draws with matplotlib, recording also matplotlib's version and that
  script's SHA-256), writes only under `docs/images/` and
  within the budget, and records in `made_with` the
  config's and checkpoint's SHA-256, the script's own SHA-256, the commit, whether any input differs from it
  (`tree`; `unknown` when git cannot say), the platform and the library versions. A clip is a GIF 300 px wide,
  32 to 64 colours, of one episode or its first 10 s, at 15 to 25 fps as played: a GIF stores whole hundredths of a
  second a frame, so 16, 20 and 25 fps are allowed and 15 (stored as 70 ms, 14.3 fps) is not. An environment that
  renders only a few frames a second (Taxi-v4's 4) is shown with `hold`: each rendered frame stays for `hold` clip
  frames, and the GIF stores the repeats as one longer frame, so it moves at the fps divided by `hold` (16 / 4, about
  4 frames a second as played, near the environment's own). A trained agent's
  recipe names its `checkpoint` under the git-ignored `checkpoints/release/` and the `release_asset` a GitHub Release
  carries it as (`seed1-<challenge>-<agent>.pt`); the checkpoint itself is never committed, and the script stops,
  naming the asset to download, when it is missing (TESTING.md `CI-13`). The virtual robot's clips are the exception
  (the maintainer's decision, 2026-12-25): a `--record` run of `python -m rl_hardware.virtual`, every 10th or 20th
  frame resized to 427x240, 64 colours, at 333 ms a frame, so a minute of driving and its captions stay readable;
  their `made_by` gives the whole command chain (`virtual_explore.gif`, `virtual_arbiter.gif`, `virtual_route.gif`).

- **Gitignored artifact directories** — keep these out of git (already blocked in `.gitignore`):
  - `logs/` (TensorBoard and raw metrics logs)
  - `checkpoints/` (serialized NumPy agent weights)
  - `test_logs/` and `test_checkpoints/` (temporary test-suite outputs)

  The one exception is `tests/data/checkpoints/`: one small reference checkpoint per agent, which
  `scripts/write_reference_checkpoints.py` writes and `tests/test_reference_checkpoints.py` pins (keys, dtypes, shapes
  and values; loading and saving back). Rewrite them only when the checkpoint format changes on purpose.
- **Checkpoint format** — persist model weights as NumPy `.npz` files (or plain state dicts). Keep checkpoint frequency
  (`save_frequency`) balanced to avoid excessive disk writes; `train.py` also saves once after its last episode
  (`Trainer(save_final=True)`, unless that episode was just saved), so the newest checkpoint holds the final weights.
  Trainers built elsewhere (benchmark, record, robustness, export, scripts) do not unless they pass `save_final=True`.
  `BaseAgent.save` writes one compressed `.npz`: what the
  agent's `_checkpoint_arrays` and `_extra_checkpoint_state` return, the state of every generator attribute (`rng_*`
  keys), and for DQN and DDPG the filled part of the replay buffer (`replay_*`), so a loaded agent continues exactly as
  the saved one would have. An agent built by `make_agent` adds its environment's observation settings
  (`observation_setting_*`), which `load` checks, and one with `normalize_observations` its running statistics
  (`obs_norm_*`); no other key may use those prefixes. `load` checks the whole file before assigning anything,
  including that every entry the agent itself saves is present (except its `_OPTIONAL_CHECKPOINT_PREFIXES`) with
  the agent's shape (`_check_checkpoint_arrays`; a replay buffer's columns are the buffer's to check), so a
  refused checkpoint leaves the agent as it was. A generator held inside another object is that object's to save.
  Beside each agent checkpoint the trainer writes `trainer_episode_<n>.npz`, which
  `train.py --resume` needs.
