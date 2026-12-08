_Status: staged, not applied (2026-12-08). Apply after P2b finishes. Onboarding page for fchow: https://claude.ai/artifact/Xvg3GEyQNyx8qpyEpsDFK5 (source in section 6). The README parts were applied on 2026-12-08 in 8d29be3._

# Proposal: several people on one machine, and the projects as equals

Draft for Walter, 2026-12-08. Nothing here is applied yet. Sections 3–6 are drafts of real files; edit freely.

---

## 1. The workflow

**Principle:** each person has their own checkout and their own git identity. Everything that is big or machine-wide (data, results, checkpoints, the GPU lock, the Hugging Face cache) lives once, in a shared folder. The docs in git stay the shared memory, because each person's Claude has its own private memory.

| thing | where | shared or per person | why |
|---|---|---|---|
| Code and docs (git checkout) | `/mnt/data/<user>/loop-transformer` | per person | own branch, own index, own commits; no one commits the other's half-finished files |
| Python venv | `<checkout>/.venv` | per person | the package is installed in editable mode, so a venv runs the code of the checkout it belongs to |
| GitHub access | each person's own SSH key or `gh auth login` | per person | pushes show who did what; no shared keys |
| `data/`, `results/`, `checkpoints/` | `/mnt/data/shared/loop-transformer/` and a symlink from each checkout | shared | 50+ GB; datasets are built once; dashboards show everyone's runs |
| GPU lock file | `/mnt/data/shared/loop-transformer/locks/running.json` | shared | the 2-trainings rule only works if everyone sees everyone's runs |
| Run logs | `/mnt/data/shared/loop-transformer/logs/` | shared | today they sit in `/tmp/claude-1001`, which only Walter can read |
| Hugging Face cache | `/mnt/data/shared/huggingface` | shared | models and datasets are downloaded once |
| Claude memory | each person's `~/.claude` | per person | private; anything the team needs goes in the repo |
| Personal instructions for Claude | `<checkout>/CLAUDE.local.md` (gitignored) | per person | e.g. "explain in plain language", "ask before >30 min GPU" |

**Git rules (low ceremony for a team of two):**
- **Code:** a branch `<user>/<topic>` and a pull request. The other person (or their Claude) reviews. Merge to `main` yourself once it's reviewed.
- **Docs and results:** commit straight to `main` with `git pull --rebase` first. These are append-mostly files, so conflicts are rare and easy.
- **Generated files** (`docs/protein/visual/training.html`, `dashboard.json`, `docs/visual/curves/*.json`): never hand-merge. On a conflict, take either side, run the export script again and commit.
- **Append-only files** (`research-log.md`, `decisions.md`): on a conflict, keep both entries in time order.

**GPU rules:**
- Don't overlap. Before launching, run `scripts/lock.py show`. If someone else's job is on the GPU, wait or talk first.
- When the GPU is free, whoever launches may use all of it: up to 2 trainings, all the GPU memory and the CPU budget.
- Every lock entry records its owner. Remove only your own entries. Never stop another person's process.

**Who decides:**
- Each project has a lead (the README names them). The lead decides that project's decision cards. Anyone can write a card; the card's "decided by" line records who decided.
- Experiments that change what someone else's result means, or that take the GPU overnight, need both people.

**Run names:** unique across people. Prefix with the experiment step, as now (`p2b-looped-s0`); if two people run the same step, add the user (`p2b-looped-s0-fchow`).

---

## 2. One-time setup (in order)

Do steps 2–4 after P2b finishes (about 15:00 EST today), because the runs write into `results/` now.

1. **Walter (needs sudo, so Walter types it):** `sudo usermod -aG shareddata walter`, then log out and in. `/mnt/data` is group `shareddata`; fchow is in it, Walter is not.
2. **Create the shared folder** (as either user, once both are in the group):
   ```bash
   mkdir -p /mnt/data/shared/loop-transformer/{data,results,checkpoints,locks,logs} /mnt/data/shared/huggingface
   chgrp -R shareddata /mnt/data/shared && chmod -R g+rwXs /mnt/data/shared
   setfacl -R -d -m g:shareddata:rwX /mnt/data/shared
   ```
3. **Move the big folders from Walter's checkout and leave symlinks:**
   ```bash
   cd /mnt/data/walter/loop-transformer
   for d in data results checkpoints; do mv $d/* /mnt/data/shared/loop-transformer/$d/ && rmdir $d && ln -s /mnt/data/shared/loop-transformer/$d $d; done
   mv /mnt/data/walter/huggingface/* /mnt/data/shared/huggingface/
   ```
   (Same filesystem, so `mv` is instant. Then change `HF_HOME` in the code: 4 places set `/mnt/data/walter/huggingface`.)
4. **Change `scripts/lock.py`** (small code change, see section 7): shared lock file, owner field.
5. **fchow's checkout:** see the setup block in the start prompt (section 6).
6. **Remove the ACLs from 2026-12-08** on `/mnt/data/walter/loop-transformer` once fchow has her own checkout, or keep them as read access. Optional.

---

## 3. Draft: `CLAUDE.md`

```markdown
# loop-transformer

A monorepo of small research projects that share one machine and one harness. The docs are the
projects' memory: read `docs/README.md` for how they work.

## Start of a session
1. Run `scripts/lock.py show`. It lists every queue running on this machine, from any person and any project.
2. Run `git pull --rebase`.
3. Read `docs/README.md` (the harness), then the `HANDOFF.md` of the project you work on.
   Projects: `docs/looped-math/` (code `src/looptf/toy/`), `docs/protein/` (code `src/looptf/protein/`),
   `docs/virtual-cell/`. Each project's `README.md` gives its status and lead.
4. Read `CLAUDE.local.md` if it exists. It holds the instructions of the person you work with.
5. Repo-wide structure and tech debt: `docs/housekeeping.md`. Add debt you notice there.

## Machine (shared by several people)
- Each person has their own checkout at `/mnt/data/<user>/loop-transformer`, with its own `.venv`. Run `.venv/bin/python`.
- `data/`, `results/`, `checkpoints/` are symlinks to `/mnt/data/shared/loop-transformer/`. They are shared with everyone. Do not delete or move files there that you did not create.
- Write run logs to `/mnt/data/shared/loop-transformer/logs/`, not to `/tmp`.
- GPU: one RTX 5090, 32 GB, power-limited to 450 W. Everything must fit on that card.
- Do not overlap with another person's jobs. If `scripts/lock.py show` lists a GPU job from another user, do not launch GPU work; tell your person and wait.
- When the GPU is free, you may use all of it: at most 2 trainings at a time.
- Register every queue with `scripts/lock.py add`. Remove only your own entries. Never stop a process that another person started.
- Do not run tests or evals on the GPU while trainings run.
- Use at most 12 of 24 CPU threads (`torch.set_num_threads`, `OMP_NUM_THREADS`, `threadpoolctl`) and `nice -n 10` for CPU-heavy work.

## Git
- Code changes: work on a branch `<user>/<topic>` and open a pull request.
- Docs and results: commit to `main` after `git pull --rebase`. Push after every commit.
- Stage files by explicit path. Do not commit another session's half-finished work.
- On a conflict in a generated file (`docs/protein/visual/training.html`, `dashboard.json`, `docs/visual/curves/*.json`), take either side, run the export script again, then commit.
- On a conflict in `research-log.md` or `decisions.md`, keep both entries in time order.

## Working with the team
- Before any experiment or design change that alters what a result means (or spends > 30 min of
  GPU), write a decision card with the `decision-brief` skill and ask. The project's lead decides.
  Routine execution proceeds without asking.
- Write to the docs as you go (`docs/README.md` lists what goes where). Status snapshots:
  `status-update` skill. Check results against the pre-registered rules in the project's `plan.md`.
- Human-facing docs (ideas, hypotheses, plan, decisions, specs, log, results) use plain language
  and glossary terms. Agent-facing docs (`plans/impl/`, HANDOFF how-tos, skills) use ASD-STE100
  style: one imperative instruction per sentence, exact paths and commands.
- Superpowers specs and plans go in `docs/<project>/plans/specs/` and `docs/<project>/plans/impl/`.
- Before writing or restyling any HTML page, read `docs/ui-guidelines.md` and follow it.
- Keep `docs/glossary.md` (plain) and `docs/glossary-agent.md` (terse) in sync when a new term comes up.
- Sign entries in `research-log.md`, `decisions.md` and HANDOFF "Running now" with the person's user name, e.g. `(walter)`.
```

Walter's personal lines (newer to ML research, wants the key calls shown, plain explanations) move to Walter's `CLAUDE.local.md`. fchow writes her own.

---

## 4. Draft: root `README.md`

The arithmetic "task / reproduce" detail moves to `docs/looped-math/README.md` (a new "Reproduce" section, text unchanged), so the root page treats the projects alike.

```markdown
# looped-transformer

A small research monorepo. Each project trains tiny models from scratch on one GPU, asks one
question at a time, and writes down every decision and result. The projects share code
conventions, a docs harness and the machine.

Public site with every result page: **[waltertan12.github.io/looped-transformer](https://waltertan12.github.io/looped-transformer/)**

## Projects

| project | question | status | start here |
|---|---|---|---|
| Looped math | Does running the same layers several times (a looped transformer) add reasoning depth? Tiny models on nested arithmetic. | results in; wider-block follow-up | [`docs/looped-math/`](docs/looped-math/README.md) |
| Protein models | How close can a small ESM-2-style protein model trained from scratch get to ESM-2 8M, and do loops help it? | first runs done; shallow / looped / deep comparison running | [`docs/protein/`](docs/protein/README.md) |
| Virtual cell | Toy gene networks shaped like the arithmetic task | idea | [`docs/virtual-cell/`](docs/virtual-cell/README.md) |

### Looped math

Three models on nested PEMDAS arithmetic, where the number of steps and the number size are separate dials: shallow (2 blocks once, 4.4M), looped (the same 2 blocks 8 times, 4.4M), deep (16 blocks, 19M).

- **Loops buy steps.** On many-step problems with small answers, looped beats shallow by +0.11 to +0.25 and matches deep within ±0.03.
- **Weights buy number size.** On big answers and inputs, deep beats looped by +0.05 to +0.15.

[Results page](https://waltertan12.github.io/looped-transformer/visual/loop-depth-results.html) · [attention viewer](https://waltertan12.github.io/looped-transformer/visual/attention.html) · [hypotheses](docs/looped-math/hypotheses.md)

### Protein models

ESM-2-style models that read only amino-acid sequences, scored against ESM-2 8M on perplexity, a helix / strand / coil probe and contacts from attention. Same three shapes: deep 6×1, shallow 3×1, looped 3×2.

- **A from-scratch copy of ESM-2 8M on one GPU overnight** (5B letters, 7 h): perplexity 14.95 (ESM-2 8M 12.86), Q3 0.717 (0.742), long-range contacts 0.094 (0.204).
- **Shallow vs looped vs deep:** running.

[Training dashboard](https://waltertan12.github.io/looped-transformer/protein/visual/training.html) · [amino-acid map](https://waltertan12.github.io/looped-transformer/protein/visual/p0-amino-acids.html) · [hypotheses](docs/protein/hypotheses.md)

## Setup

    python3 -m venv .venv && .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128
    .venv/bin/pip install -e ".[dev]"

Hardware: one RTX 5090 (32 GB). Each project's README says how to rebuild its data and reproduce its runs.

## Layout

- `src/looptf/<project>/`: code per project (`toy/` = looped math, `protein/`)
- `scripts/`: data builds, run queues, scoring, page exports; `scripts/lock.py` coordinates the GPU
- `docs/`: the written memory, one folder per project. Start with `docs/README.md`
- `src/looptf/model.py`, `evaluate.py`, `train.py`, `configs/`: an earlier stopped approach (Qwen retrofit), see `docs/looped-math/history/`

## Working on this repo

Several people share the machine. Read [`docs/README.md#working-together`](docs/README.md#working-together) before your first run.
```

---

## 5. Draft: changes to `docs/README.md`

**a. Layout block: drop the ACTIVE / IDEA labels** (status lives in each project's README):

```
  looped-math/         do looped transformers add reasoning depth? (tiny arithmetic models)
  protein/             ESM-style protein models from scratch (shallow / looped / deep)
  virtual-cell/        toy gene networks shaped like the arithmetic task
```

and in "The files in an active project" rename the heading to "The files in a project".

**b. Replace "One machine, shared by all projects" with:**

```markdown
## Working together {#working-together}

Several people share this machine and this repo. Each person's Claude has its own private memory, so
anything the team needs to know goes in these docs.

**Your setup.** Your own checkout at `/mnt/data/<user>/loop-transformer`, your own `.venv`, your own
GitHub login. `data/`, `results/` and `checkpoints/` are symlinks to `/mnt/data/shared/loop-transformer/`,
shared with everyone. Personal instructions for your Claude go in `CLAUDE.local.md` (gitignored).

**Git.** Code on a branch `<user>/<topic>` with a pull request. Docs and results straight to `main`
after `git pull --rebase`. Generated pages: on a conflict, export again. Append-only files: keep both entries.

**GPU.** One card. Run `scripts/lock.py show` before launching. If another person's job is on the GPU,
don't overlap: wait or talk first. When it's free, whoever launches may use all of it (at most 2
trainings). Register every queue with `scripts/lock.py add`. Never stop someone else's process.

**Who decides.** Each project's README names a lead. The lead decides that project's decision cards;
anyone can write one. A run that changes what someone else's result means needs both people.

**Signing.** Sign entries in `research-log.md`, `decisions.md` and HANDOFF "Running now" with your user
name, e.g. `(fchow)`, so the record shows who did what.
```

**c. In "Starting a new project", step 1:** add "and a **Lead:** line".

**d. Each project README:** add one line under Status, e.g. `**Lead:** walter.` (protein: walter and fchow? your call).

---

## 6. Prompt for fchow's first session

She runs the setup block herself first (it needs her credentials), then pastes the prompt into Claude Code started in her checkout.

**Setup (in a terminal, once):**
```bash
# GitHub: Walter adds fchow as a collaborator on waltertan12/looped-transformer first
gh auth login                      # or add an SSH key to GitHub
git clone git@github.com:waltertan12/looped-transformer.git /mnt/data/fchow/loop-transformer
cd /mnt/data/fchow/loop-transformer
git config user.name "<her name>" && git config user.email "<her GitHub email>"
for d in data results checkpoints; do ln -s /mnt/data/shared/loop-transformer/$d $d; done
python3 -m venv .venv && .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv/bin/pip install -e ".[dev]"
claude
```

**Prompt:**
```
I'm fchow. I'm joining Walter on this repo; we share this machine and its one GPU.
My checkout is /mnt/data/fchow/loop-transformer; Walter's is /mnt/data/walter/loop-transformer.
Never edit files in Walter's checkout, and never stop a process you did not start.

1. Run scripts/lock.py show and git pull --rebase. Tell me what is running on the GPU and who started it.
2. Read CLAUDE.md and docs/README.md, especially "Working together". Then read docs/protein/README.md
   and docs/protein/HANDOFF.md, and skim docs/looped-math/README.md.
3. Check my setup: data/, results/ and checkpoints/ are symlinks to /mnt/data/shared/loop-transformer/,
   .venv/bin/python imports looptf from this checkout's src/, and pytest tests/test_protein_model.py passes
   on CPU (the GPU may be busy). Report anything missing; do not fix shared files yourself.
4. Orient me in plain language, in under 300 words: what each project asks, what has been found,
   what is running now, and the open decisions where I could help.
5. Ask me what I want to work on, and what I want you to know about how I work, then write my answers
   to CLAUDE.local.md.

Rules from the start: work on branches named fchow/<topic> for code; commit docs to main after
git pull --rebase; sign log and decision entries with (fchow); ask me before any run over 30 GPU minutes,
and never launch GPU work while someone else's job is on the GPU.
```

---

## 7. `scripts/lock.py` change (spec, not yet written)

- Lock file: `$LOOPTF_LOCK_FILE` if set, else `/mnt/data/shared/loop-transformer/locks/running.json` if that folder exists, else the old `<repo>/.locks/running.json`.
- Each entry gets `"user": getpass.getuser()`; `show` prints it.
- `remove` refuses an entry whose user is not you (with a `--force` flag that prints a warning).
- Write the file with group write permission (`os.chmod(..., 0o664)`), so the other user can update it.
- Dead-process cleanup already works across users (a `PermissionError` from `os.kill(pid, 0)` counts as alive).

Test: two entries from two users; `show` lists both; `remove` of the other user's entry fails without `--force`.
