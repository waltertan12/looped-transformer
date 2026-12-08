# Hypotheses

The protein track has one hypothesis. Everything else we track is a question we measure along the way, not something we predict. Hypothesis numbers (PH) never clash with the looped-math H-numbers. The rules for each test live in its decision card.

_Note (2026-12-07): the first draft of this file listed PH1–PH4. Walter pointed out that those were measurements, not hypotheses. They are now questions Q1–Q3 below, and PH1 names the real hypothesis. Nothing had been tested yet._

## The hypothesis

| # | Hypothesis | How we'll test it | Status |
|---|---|---|---|
| PH1 | **Loops can match a larger model with fewer weights and more passes.** A looped model with about half the unique weights of ESM-2 8M, run for the same amount of compute, scores as well as a deep model of the full ESM-2 8M shape, trained on the same number of letters. | P2b against P2a. "Matches" means the gap is no bigger than the seed noise P2a measures, judged on each score separately: perplexity, helix / strand / coil, long-range contacts. The looped model must also beat the shallow model by more than seed noise, otherwise the loop did nothing and matching is just a sign that the extra weights were never needed. | **Partly holds (P2b, 2026-12-08).** Holds for helix / strand / coil and long-range contacts (looped within seed noise of deep, well above shallow). Fails for perplexity (looped is about halfway between shallow and deep). [Log](research-log.md#log-p2b-done) |

This is the same hypothesis as the looped-math track, moved to proteins. There it holds in part: loops buy sequential steps but not capacity. On proteins the two scores split the question, because perplexity leans on capacity (remembering thousands of protein families) while contacts lean on steps (linked guesses). So PH1 may hold for contacts and fail for perplexity. That split would itself be the result.

## Questions we measure (not predictions)

| # | Question | Where the answer comes from |
|---|---|---|
| Q1 | How close does an ESM-2 8M copy trained from scratch on one GPU overnight get to the real ESM-2 8M? | P2a, the gap per score |
| Q2 | In what order does knowledge appear during training: guessing letters, local structure, contacts? | P2a checkpoint curves, the letters-seen point where each score takes off |
| Q3 | Do long-range contacts need long context? Does cropping training to 256 letters hurt them more than local structure? | A later P3 lever, one change against the P2a baseline |

## Done

| # | Result | Details |
|---|---|---|
| PH1 (P2b) | Looped 3x2 (about 4M weights) matches deep 6x1 (7.5M) on Q3 (0.703 vs 0.706) and long contacts (0.087 vs 0.090), within seed noise, and beats shallow 3x1 on both. It does not match deep on perplexity (15.57 vs 15.39; shallow 15.77). Loops buy structure, not memory. | [log](research-log.md#log-p2b-done) |
| P0 | ESM-2's amino-acid table groups amino acids by side-chain chemistry. 70% nearest-neighbour group match (chance 14%), PC1 against hydropathy r = 0.80 | [README](README.md#results) |
