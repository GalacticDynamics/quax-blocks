See the [Scientific Python Developer Guide][spc-dev-intro] for a detailed
description of best practices for developing scientific packages.

[spc-dev-intro]: https://learn.scientific-python.org/development/

# Quick development

The fastest way to start with development is to use nox. If you don't have nox,
you can use `pipx run nox` to run it without installing, or `pipx install nox`.
If you don't have pipx (pip for applications), then you can install with
`pip install pipx` (the only case were installing an application with regular
pip is reasonable). If you use macOS, then pipx and nox are both in brew, use
`brew install pipx nox`.

To use, run `nox`. This will lint and test using every installed version of
Python on your system, skipping ones that are not installed. You can also run
specific jobs:

```console
$ nox -s lint  # Lint only
$ nox -s tests  # Python tests
$ nox -s build  # Make an SDist and wheel
```

Nox handles everything for you, including setting up an temporary virtual
environment for each run.

# Setting up a development environment manually

You can set up a development environment by running:

```bash
python3 -m venv .venv
source ./.venv/bin/activate
pip install -v -e .[dev]
```

If you have the
[Python Launcher for Unix](https://github.com/brettcannon/python-launcher), you
can instead do:

```bash
py -m venv .venv
py -m install -v -e .[dev]
```

# Post setup

You should prepare pre-commit, which will help you by checking that commits pass
required checks:

```bash
pip install pre-commit # or brew install pre-commit on macOS
pre-commit install # Will install a pre-commit hook into the git repo
```

You can also/alternatively run `pre-commit run` (changes only) or
`pre-commit run --all-files` to check even without installing the hook.

# The code graph

`graphify-out/graph.json` is a
[graphify](https://github.com/Graphify-Labs/graphify) map of this repository:
its symbols and the relationships between them. AI assistants query it instead
of grepping, and you can too. Extraction is local tree-sitter parsing — no model
call, and nothing leaves your machine — and every edge is marked `EXTRACTED`
(explicit in the source) or `INFERRED` (resolved by graphify), so you can tell
what was read from what was deduced.

The graph indexes `src/` only; `.graphifyignore` is an allow-list, so tests,
docs, CI config and the noxfile are left out. That keeps the committed file
small, and the cost is that graphify cannot tell you which tests cover a symbol.
Grep `tests/` for that, once a query has located the symbol.

The graph is committed, and the commit checks rebuild it **on Linux**; the same
hook registers the merge driver that lets two branches which both changed the
graph merge cleanly. On macOS and Windows the hook leaves the graph alone,
because graphify builds a slightly different graph on each operating system and
the weekly job, which runs on Linux, would rewrite it back. So the committed
graph is current to the last Linux build, and the weekly job catches up what was
committed elsewhere. The first hook run in a clone (a commit, or the runner's
`run graphify-update`) registers it, so there is nothing to set up beforehand.
To query it, install the pinned release:

```bash
uv tool install "graphifyy==0.9.119"
```

Then query it:

```bash
graphify query "how are comparison mixins dispatched"  # a scoped subgraph for a question
graphify explain "LaxComparisonMixin"                  # one symbol and its neighbours
graphify path "LaxAddMixin" "LaxMathMixin"             # how two things connect
```

Day to day:

- On Linux the rebuild runs with your other commit checks. Like a formatter, it
  rebuilds and stops the commit; `git add graphify-out/graph.json` and commit
  again. On macOS and Windows it registers the merge driver and does not
  rebuild. If you rebuild there to query current code, run
  `git restore graphify-out/graph.json` before you commit, so your platform's
  form of the graph does not land.
- Commit without rebuilding: `SKIP=graphify-update git commit ...`. A clone that
  only ever commits that way never registers the merge driver; register it by
  hand:

  ```bash
  PY="$(sed -n '1s/^#!//p' "$(command -v graphify)")"
  git config merge.graphify.name "graphify graph.json union merge"
  git config merge.graphify.driver "\"$PY\" -m graphify merge-driver %O %A %B"
  ```

- A conflict in `graph.json` from a merge or rebase before this clone's first
  commit means the merge driver was not registered yet (the hook does it): run
  the three `git config` lines above, then redo the merge.
- If a rebuild is ever refused because the graph would shrink — you deleted code
  — use `GRAPHIFY_FORCE=1 git commit ...`. It usually just shrinks and says
  nothing.
- If the graph ever conflicts in a merge, rebuild rather than edit it:
  `rm graphify-out/graph.json && PYTHONHASHSEED=0 graphify update . --force && git add graphify-out/graph.json`
  (POSIX shell).
- A changed `graph.json` in a pull request is generated output. It is one line,
  collapsed by GitHub, and is not reviewed.
- The weekly job runs on Linux and brings the graph up to date with commits made
  on macOS or Windows, where the hook does not rebuild; merge the pull request
  it opens. `src/quax_blocks/_version.py` is generated when you install the
  package, and graphify skips gitignored files, so a working Linux checkout
  normally rebuilds the same graph as a fresh clone. If yours does not, look for
  an untracked file that is not ignored with
  `git ls-files --others --exclude-standard -- '*.py' '*.pyi'`.

# Testing

Use pytest to run the unit checks:

```bash
pytest
```

# Coverage

Use pytest-cov to generate coverage reports:

```bash
pytest --cov=quax-blocks
```

# Pre-commit

This project uses pre-commit for all style checking. While you can run it with
nox, this is such an important tool that it deserves to be installed on its own.
Install pre-commit and run:

```bash
pre-commit run -a
```

to check all files.

# Releasing

Every pull request to `main` needs a milestone; the "Milestone Check" status
blocks it otherwise. A release `vX.Y.0` is planned under the milestone `vX.Y.0`.
Once `vX.Y.0` is out, fixes for that line go under a milestone `vX.Y.x` whose
description reads `on-merge: backport to versions/vX.Y.x`, and they are
backported to the branch `versions/vX.Y.x`.

To release `vX.Y.0`:

1. Check that CI on `main` and the Weekly CI (including the pre-release deps
   jobs) pass, and that the milestone `vX.Y.0` has no open issues.
2. Create the branch `versions/vX.Y.x` at the tip of `main`.
3. Open the milestone `vX.Y.x` with the backport description above. Then open
   the milestone for the next minor release, `vX.(Y+1).0`, and close `vX.Y.0`.
   Open the next minor milestone last and never leave zero milestones open:
   Dependabot and the weekly graph refresh give their pull requests the
   highest-numbered open milestone.
4. Publish a GitHub release named `vX.Y.0` with the target `versions/vX.Y.x`.
   The notes can be generated from the categories in `.github/release.yml`. The
   tag sets the package version, and publishing the release starts the `CD`
   workflow, which uploads to PyPI.

A patch release `vX.Y.Z` is published the same way from `versions/vX.Y.x`, after
the fixes have been backported to that branch.

Tags that match `v*` cannot be deleted or moved and must be signed, and `main`
needs a review, signed commits and squash merges. Repository admins can bypass
these rules.
