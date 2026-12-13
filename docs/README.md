# How the docs work

The docs are the project's memory. Two jobs:

1. **Restart.** Any new session (person or agent) can pick up the work from the docs alone.
2. **Record.** Every idea, hypothesis, decision and result is written down, so we can see what
   happened, what changed and why.

If it is not in the docs, it did not happen. Write as you go, not at the end.

## Pages (every HTML page, public on GitHub Pages)

| page | project | what it shows | public link | source |
|---|---|---|---|---|
| Loop-depth results | looped-math | charts, a primer on every term, what we learned, the roadmap | [open](https://waltertan12.github.io/looped-transformer/visual/loop-depth-results.html) | `docs/visual/loop-depth-results.html` |
| Attention viewer | looped-math | click any character, see where each model looks, pass by pass | [open](https://waltertan12.github.io/looped-transformer/visual/attention.html) | `docs/visual/attention.html` |
| Training curves | looped-math | loss and accuracy over training for every run | [open](https://waltertan12.github.io/looped-transformer/visual/training-curves.html) | `docs/visual/training-curves.html`, data in `docs/visual/curves/` (committed since 2026-12-07; refresh with `scripts/curves_export.py` and `scripts/breakdown_export.py`, then commit) |
| Protein snapshot | protein | everything done so far in one page, up to E2 (23.6B letters): what we built, how it learns, findings with charts, what longer training changed, caveats, open decisions, parked ideas | [open](https://waltertan12.github.io/looped-transformer/protein/visual/snapshot.html) | `docs/protein/visual/snapshot.html`. Rebuild with `scripts/protein_snapshot_export.py` (prose is in `scripts/protein_snapshot.template.html`, update it when findings or decisions change) |
| Protein results | protein | the first test at 2.5B letters (12-08), with a notice on what longer runs revised. Shallow vs looped vs deep: how much of the gap the loop closes, curves, every run, caveats, next steps | [open](https://waltertan12.github.io/looped-transformer/protein/visual/results.html) | `docs/protein/visual/results.html`, data inlined. Rebuild with `scripts/protein_results_export.py` (template `scripts/protein_results.template.html`), then commit |
| Why loops lag on perplexity | protein | two eval-only checks: every score read after each block, and where the looped model's perplexity gap sits (easy vs hard, short vs long proteins), at 2.5B, 11.8B and 23.6B letters (switch on the page) | [open](https://waltertan12.github.io/looped-transformer/protein/visual/depth-probe.html) | `docs/protein/visual/depth-probe.html`, data inlined. Run `scripts/protein_depth_probe.py` and `--set e1` (GPU, under 3 min each), then rebuild with `scripts/protein_depth_probe_export.py` (template `scripts/protein_depth_probe.template.html`) |
| Amino-acid map (P0) | protein | a protein model that only read letters sorts amino acids by chemistry | [open](https://waltertan12.github.io/looped-transformer/protein/visual/p0-amino-acids.html) | `docs/protein/visual/p0-amino-acids.html` |
| Our amino-acid map | protein | the same amino-acid map, rerun on the models we trained: all 20, up to 23.6B letters, sort amino acids by chemistry about as well as ESM-2 8M, and training longer changes little | [open](https://waltertan12.github.io/looped-transformer/protein/visual/amino-acids-ours.html) | `docs/protein/visual/amino-acids-ours.html`, data inlined. Rebuild with `scripts/protein_p0_ours.py` (CPU, a few minutes; `--page-only` reuses `results/protein/p0/p0_ours.json`), template `scripts/protein_p0_ours.template.html` |
| Protein classes map | protein | 440 proteins from 11 families, placed by each model after it reads them: every trained model puts about 94-97% next to a member of their own family, letter counts alone get 87%. K-means and tree clustering show a wider gap (74-83% against 68%). Now 18 trained models, including the six E2 models (23.6B letters). ESM-2 35M is no better than 8M | [open](https://waltertan12.github.io/looped-transformer/protein/visual/protein-classes.html) | `docs/protein/visual/protein-classes.html`, data inlined. Run `scripts/protein_classes.py --fetch` (UniProt, once) then `scripts/protein_classes.py` (CPU, a few minutes), `--page-only` rebuilds from `results/protein/classes/classes.json`. Template `scripts/protein_classes.template.html` |
| Training dashboard | protein | progress, scores against ESM-2 8M, training curves for every run, and a train versus held-out check for memorizing | [open](https://waltertan12.github.io/looped-transformer/protein/visual/training.html) | `docs/protein/visual/training.html`, data inlined (also `dashboard.json`). Refresh with `scripts/protein_dashboard_export.py`, then commit both files |

Rule: when you add an HTML page, add a row here and a link in `index.md`. Pages must work on GitHub Pages: inline their data, or fetch only files that are committed next to them.

## Layout

```
docs/
  README.md            this file: how the harness works
  index.md             landing page of the public site (GitHub Pages serves docs/)
  housekeeping.md      repo structure and tech-debt to-do list, across projects
  glossary.md          shared terms, plain language (for Walter)
  glossary-agent.md    shared terms, terse (for agents)
  visual/              HTML pages published as claude.ai artifacts (looped-math; see below)
  ui-guidelines.md     rules for every HTML page (read before writing one)
  looped-math/         do looped transformers add reasoning depth? (tiny arithmetic models)
  protein/             ESM-style protein models from scratch (shallow / looped / deep)
  virtual-cell/        toy gene networks shaped like the arithmetic task
```

Each project folder starts with a `README.md`: intent, current question, status, file map. Status lives there, not here.

**Handoffs.** Each project has its own `HANDOFF.md` with its research state: what runs, how to
resume, next actions. There is no top-level handoff. Repo-wide structure and tech debt go in
`housekeeping.md` instead.

## The files in an active project

| file | holds | audience | when to write |
|---|---|---|---|
| `README.md` | intent, current question, status, file map | human | when the question or status changes |
| `HANDOFF.md` | what is running, how to resume it, next actions | agent and human | whenever the running state changes |
| `ideas.md` | idea backlog (short / medium / long) | human | when an idea comes up, even half-formed |
| `hypotheses.md` | every hypothesis (H-number), its test, its verdict | human | when an idea becomes testable; when a verdict lands |
| `plan.md` | next steps, each with decision rules written **before** results | human | before a run; revise when a step finishes, say why |
| `decisions.md` | decision cards (D-number): question, options, who decided, outcome | human | before any run that changes what a result means or uses > 30 min GPU |
| `plans/specs/` | design of one experiment (superpowers brainstorming) | human | before building it |
| `plans/impl/` | step-by-step build plan (superpowers writing-plans) | agent | after the spec is agreed |
| `research-log.md` | reasoning and results, in time order, plus dated "Status snapshot" entries (`status-update` skill) | human | after every result, surprise or change of mind, and at milestones |
| `results/` | one write-up per finished experiment | human | when an experiment is scored |
| `prior-art/` | closest papers, compared with our results | human | when a paper bears on a hypothesis |
| `history/` | how the direction changed, and stopped approaches | human | when the direction shifts |

## How an idea moves to a verdict

```
ideas.md  ->  hypotheses.md (H-number)  ->  plans/specs + plans/impl  ->  decisions.md (D-number, Walter decides)
   ->  plan.md (rules written before the run)  ->  run  ->  research-log.md  ->  results/<name>.md
   ->  verdict in hypotheses.md  ->  HANDOFF.md (current state) + status snapshot in research-log.md  ->  history/ if the direction changed
```

Small or obvious steps can skip `plans/`. A decision card is never skipped for a run that changes
what a result means or uses more than 30 minutes of GPU.

## One place for each kind of information (since 2026-12-07)

Walter trimmed overlapping files on 2026-12-07. Each kind of information now has one home:
- **Now:** `HANDOFF.md`. What runs, what's next, how to resume. Overwritten as things change.
- **History:** `research-log.md`. Everything that happened, in order, including status snapshots. Never rewritten.
- **Roadmap:** `plan.md`. Steps and the scoreboard. It links decision cards instead of repeating them.
- **Options and background:** `ideas.md`.
- Older `status.md` files are kept unchanged in each project's `history/status-log.md`.

## Two writing styles

**Human-readable** (README, ideas, hypotheses, plan, decisions, specs, research log, results,
status, history). Plain language, terms from `glossary.md`. Say what was done, why, the result
with its number, and what it means. Say what a result does *not* show yet (one seed, unfinished run).

**Agent-readable** (`plans/impl/`, the "how to" parts of `HANDOFF.md`, `CLAUDE.md`, skills,
`glossary-agent.md`). Write in the style of ASD-STE100 Simplified Technical English:
- One instruction per sentence. Use the imperative: "Run X." "Do not edit Y while Z runs."
- Give exact paths, commands, flags and expected output.
- Use one word for one thing. Do not use synonyms.
- State conditions before actions: "If the run crashes, run the same mode again."

## Rules for the record

- `research-log.md` and `decisions.md` are append-only. Do not rewrite old entries.
  To correct one, add a dated note below it.
- H-numbers and D-numbers are never reused.
- Use absolute dates with a time zone (`2026-11-24 15:30 EST`), never "yesterday".
- When a new term comes up, add it to both glossaries.
- Commit docs as you go. Push after committing.

## Starting a new project

1. Create `docs/<project>/README.md` (intent, status, file map) and `notes.md`. That is enough at
   the idea stage. When the project becomes active, merge `notes.md` into `ideas.md` as a "Background"
   section.
2. When the first experiment is planned, add the files in the table above.
3. Add the project to `index.md` and to the root `README.md`.

## Context compaction (since 2026-12-09)

When a Claude Code conversation gets too long, Claude Code compacts it: the old messages are replaced by a summary. Two hooks keep the handoff current across that step. Both live in `scripts/hooks/` and are registered in Walter's `~/.claude/settings.json`.

- **Before compaction** (`PreCompact`): `scripts/hooks/precompact_handoff.py` writes the machine state into the most recently changed `docs/<project>/HANDOFF.md`, as a block headed "Machine state before the last context compaction (automatic …)" between `AUTO-COMPACT-SNAPSHOT` markers. The block holds registered jobs, GPU use, running Python jobs, the last commits, uncommitted files and the newest log lines. Each compaction replaces the block. The script does not commit. It also tells the summary to keep open decisions, running jobs with PIDs, standing rules and the next step.
- **After compaction** (`SessionStart`, matcher `compact`): `scripts/hooks/postcompact_handoff.sh` tells Claude to update the human sections of that `HANDOFF.md` from the summary, add a status snapshot to the project's `research-log.md` if the state changed, and commit.

A hook cannot make Claude write before compaction (hooks at that moment run shell commands only), so the facts are saved mechanically before and the judgment calls are written right after.

## One machine, shared by all projects

One GPU. Before launching anything, run `scripts/lock.py show`. Register a new queue with
`scripts/lock.py add`. The GPU rules are in the root `CLAUDE.md`.
