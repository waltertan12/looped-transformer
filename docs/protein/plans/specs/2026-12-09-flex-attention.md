# FlexAttention for protein training: brief and decision (PD-005, 2026-12-09)

**Outcome (2026-12-09, later).** Walter chose A. All 8 tests passed. Measured 1.26x alone and 1.31x side by side, loss tracks P2b about 10x closer than seed noise. One change from the plan below: dynamic shapes instead of fixed width sizes (fixed sizes hit the recompile limit). Details: [research log](../../research-log.md#log-flex-done). Use `--attn flex` for new runs.

**TL;DR.** FlexAttention is a PyTorch feature that builds a fast attention kernel from a small rule you write, like "ignore keys past this protein's end". It skips the padded parts of the table instead of computing them and throwing them away. In our test it ran attention 4.5x faster than today's code with the same answers. For a whole training step we expect about 1.35-1.4x, which is not yet measured. Before training with it we need 8 more tests (below), mainly that gradients match, that scores on an old checkpoint don't move, and that it doesn't keep recompiling. Recommendation: build it with fixed width sizes (option A), run the tests, then run the distillation pilot on the faster code. Leave packing for later because it touches token dropout.

Evidence so far: [research log, attention speed test](../../research-log.md#log-attn-bench). Scripts: `scripts/protein_attn_bench.py`, `scripts/protein_attn_flex_bench.py`.

## What FlexAttention is

**Attention in one paragraph.** Each letter in a protein asks "which other letters matter to me?". The model scores every pair of letters, which makes a table of size length x length (a 500-letter protein gives a 500 x 500 table). It turns each row into weights that add up to 1, then mixes the other letters' information by those weights. We run 20 of these tables (heads) per block, 6 blocks per step.

**Where padding comes in.** A batch is a rectangle, so shorter proteins get filled out with pad tokens up to the longest one in their chunk. A real letter must never take information from a pad. Today we pass PyTorch a second table (the "bias") with a huge negative number at every pad column, which pushes those weights to zero.

**Why that blocks FlashAttention.** FlashAttention is the fastest attention routine. It never writes the whole table to GPU memory and works on it tile by tile instead. It only knows two built-in shapes, "no mask" and "can't look ahead". Hand it an arbitrary table of numbers and PyTorch falls back to slower routines that read that table from memory. That's what we measured: flash refuses our call.

**What FlexAttention does instead.** You don't hand it a table. You hand it a tiny rule as Python code:

```python
def mask_mod(b, h, q_idx, k_idx):
    return k_idx < length[b]  # protein b: keep keys before its end
```

PyTorch then does two things:
1. **Writes a custom kernel with your rule baked in.** `torch.compile` turns the rule into GPU code (a Triton kernel) that works tile by tile like flash. That's why it's "flash-speed" even with a mask.
2. **Skips whole empty tiles.** It cuts the table into 128 x 128 tiles and records which tiles are entirely padding (the "block mask"). Those tiles are never computed. Partly padded tiles apply the rule letter by letter.

**Analogy.** A grader marking a stack of exam booklets, some with blank pages at the end. Today we give the grader a sheet listing every blank page and say "check this list for every page". Flash is a grader who refuses to work with a list. Flex is telling the grader "stop at the last written page of each booklet": nothing to look up, and whole blank sections never get opened. That's why flex beat flash-without-mask in our test (7.6 ms vs 14 ms). Flash-without-mask still marks the blank pages.

**In plain English:** same math, same answers, but the GPU stops doing work on padding and stops reading a big mask from memory.

## The catch: recompiling

The kernel is compiled for one exact set of sizes. Our micro-batches change in **width** (longest protein in the chunk) and in **row count** every step. Each new combination means a fresh compile of several seconds, so training would stall. Two fixes:
- **Fixed width sizes.** Round each chunk's width up to the next multiple of 128 (at most 8 sizes up to 1,024), and round or cap the row count to a few fixed values. A few compiles at the start, then none. Costs a little extra padding.
- **Packing.** Lay proteins end to end into rows of one fixed length (for example 1,024), with a rule "only attend within your own protein". One size, no padding anywhere in the model. More work and more risk (below).

I haven't yet checked whether a changing row count alone triggers recompiles. It's test 5 below.

## Tests still needed

The bench only checked attention outputs on random numbers. Before a real run depends on it:

| # | Test | Pass means | GPU time |
|---|---|---|---|
| 1 | **Same gradients.** Real model, real fixed batch, one step with the old path and the flex path. Compare loss and every weight's gradient. | Loss equal within bf16 rounding, gradient difference no bigger than the old path's own difference from a full-precision (fp32) run. | 1 min |
| 2 | **Error vs exact math.** Compare both paths to an fp32 reference, not just to each other. | Flex is at least as close to exact as today's code. (The 0.016 gap we saw is fine only if the old path is equally far off.) | 1 min |
| 3 | **All three shapes.** Tests 1-2 on deep 6x1, shallow 3x1 and looped 3x2 (looped reuses blocks, so the same mask is used twice per step). | Same as 1-2 for each. | 2 min |
| 4 | **Odd lengths.** Proteins shorter than one tile (under 128), exactly 128, 129, and the 1,022 maximum, mixed in one chunk. | Matches old path. No NaN. | 1 min |
| 5 | **No recompile storm.** Run 300 real steps, count compiles (`torch._dynamo` counters). | Compiles stop after the first few dozen steps. Step time is flat after warm-up. | 5 min |
| 6 | **Old checkpoints load, scores unchanged.** Load a P2b checkpoint, run the full scoreboard. The contact reader keeps its explicit-table path because it needs the table itself. | Perplexity, Q3, contacts identical to the stored P2b scores (same eval code path). | 10 min |
| 7 | **Loss tracks P2b.** Short run of deep s0 with flex, same seed and data order as P2b deep s0. | Loss curve within the s0-vs-s1 seed gap over the whole stretch. | 15 min |
| 8 | **Real speed, alone and paired.** Letters per second for one run alone and two side by side (how we actually train), plus peak GPU memory. | Faster in both settings, memory not higher. Record the number in the log. | in 7 |

About 35 GPU minutes in total, a little over the 30-minute line, so this card exists. No training run changes meaning. The old path stays behind a flag (`--attn sdpa|flex`) so any result can be rechecked on the old code.

## Options

- **A. Flex with fixed width sizes (recommended).** About half a day of code plus the tests. Expected about 1.35-1.4x per step, so a 2.5B-letter pair goes from about 3.6 h to about 2.6-2.7 h. Changes nothing about the recipe: each protein still sees only itself, and token dropout is unchanged.
- **B. Flex plus packing.** Bigger gain: the 22% padding also disappears from the feed-forward layers and the embedding. A guess of 1.6-1.8x, not measured. **Blunt caveat:** packing touches the recipe in two places. Rotary positions must restart at 0 for each protein, and token dropout scales each protein by its own masked fraction (`model.py`, per row today), which must become per protein. Get either wrong and the model trains fine but differently, and P2b/P2c stop being comparable without anyone noticing. Needs its own tests on top of A's.
- **C. Not now.** Go straight to the distillation pilot at today's speed. Fine if the F pilot is short. Distillation also adds a teacher forward pass every step, so the slowdown compounds.
- **Not an option: FlashAttention itself.** It can't take our mask. The only way to use it correctly is packing plus the separate `flash-attn` library's variable-length call, which adds a dependency with uncertain RTX 5090 support for a smaller gain than flex.

## Recommendation

**A now, B later if we start long runs.** A is cheap, low-risk and makes every later run about a quarter shorter, including F. Do B only when we commit to long runs (option H, 10B+ letters), where the extra speed is worth the risk to the recipe.

**Needs Walter?** Yes: about 35 GPU minutes of tests and a change to training code. GPU is free now.
