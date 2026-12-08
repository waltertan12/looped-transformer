# Hypotheses

Protein hypotheses are numbered PH1, PH2… so they never clash with the looped-math H-numbers. To re-rank what comes next, reorder its rows. The rules for each test live in its decision card.

## Running now

Nothing.

## Next, in priority order

| # | Hypothesis | How we'll test it | Cost | Details |
|---|---|---|---|---|
| PH1 | An ESM-2 8M copy trained from scratch on one GPU overnight gets close to ESM-2 8M on the scoreboard. "Close" is measured, not assumed: the gap per score is the result | P2a: deep copy, 2 seeds, curves over training | One night | [PD-003](decisions.md) |
| PH2 | Knowledge appears in order. Guessing letters comes first, then local structure (helix / strand), then contacts last | Same P2a curves: the letters-seen point where each score takes off | Same run | [PD-003](decisions.md) |
| PH3 | Loops help contacts more than perplexity. Looped beats shallow by more on long-range contacts than on perplexity, and gets closer to deep there | P2b: shallow vs looped vs deep at the P2a budget | About 4 runs | [PD-002](decisions.md) |
| PH4 | Long-range contacts need long context. Cropping training to 256 letters hurts long-range contacts much more than helix / strand | P3 lever, one change against the P2a baseline | 2 runs | [plan](plan.md#steps) |

## Done

| # | Hypothesis | Result | Details |
|---|---|---|---|
| P0 | ESM-2's amino-acid table groups amino acids by side-chain chemistry | **Yes.** 70% nearest-neighbour group match (chance 14%), PC1 vs hydropathy r = 0.80 | [README](README.md#results) |
