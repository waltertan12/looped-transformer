# Protein language models: where ESM-2 sits

Written 2026-12-08 from memory, **not verified**: names, years and numbers below need checking against the papers before we quote them in results. The point is the map, not the details.

## What ESM-2 is, in one line

An encoder-only masked language model (BERT style) trained on single protein sequences from UniRef (UniRef50 clusters, sampling members from UniRef90), with rotary position embeddings, scaled from 8M to 15B weights. No alignments, no structures. Structure shows up anyway, in the attention maps. Lin et al., Science 2023 (preprint 2022), the same paper as ESMFold.

## How it differs from other protein models

| Family | Examples | Input | Trained to | Main use | How it differs from ESM-2 |
|---|---|---|---|---|---|
| Early sequence models | UniRep (2019, LSTM), SeqVec (2019, ELMo), TAPE benchmark (2019) | one sequence | predict the next letter (or both directions) | embeddings | Smaller, recurrent, weaker. ESM-1b (Rives et al. 2019/2021) showed transformers at scale learn structure. |
| Masked LMs (ESM's family) | ESM-1b, ESM-1v, **ESM-2**, ProtBert / ProtT5 (ProtTrans, 2021), Ankh (2023), AMPLIFY (2024), ESM C (2024) | one sequence | fill in hidden letters | embeddings, variant effects, folding backbone | The reference point. ProtT5 is an encoder-decoder trained on more data (BFD). AMPLIFY and ESM C get ESM-2-level results from much smaller models with better data and modern block parts. |
| Generative (autoregressive) | ProGen / ProGen2 (Salesforce), ProtGPT2 (2022), ProGen3 | one sequence | predict the next letter, left to right | design new proteins | GPT-style, so they can write sequences. Masked LMs give better embeddings, generators give better samples. |
| MSA-based | MSA Transformer (2021), AlphaFold 2 (2021), PoET (2023) | a protein plus its aligned relatives | fill in letters or predict structure | structure, variant effects | Reads relatives explicitly at question time. ESM-2 has to store family knowledge in its weights. See the retrieval idea in `../ideas.md`. |
| Structure-aware LMs | SaProt (2023), ProstT5 (2023), ESM3 (2024) | sequence plus structure tokens (Foldseek 3Di letters, or a learned structure code) | fill in both | better embeddings, design | Adds 3D information as extra letters. ESM3 adds function tags too and generates all three. |
| Folding models | ESMFold (2022), AlphaFold 2 / 3, RoseTTAFold | sequence (ESMFold) or MSA (AF2) | predict 3D coordinates | structure | Supervised on known structures. ESMFold puts a folding head on ESM-2. |
| DNA / genome LMs | Evo (2024), Evo 2 (2025) | DNA | next letter | genomes, protein design via DNA | Read DNA, not protein, at genome length. |

## How ESM changed after ESM-2

- **ESMFold (2022):** a structure head on ESM-2 3B/15B. Fast folding from one sequence, less accurate than AlphaFold 2 on hard targets.
- **The team spun out as EvolutionaryScale (2024).**
- **ESM3 (2024):** one generative model over three tracks (sequence, structure tokens, function keywords), up to about 98B weights. Prompted to design a new fluorescent protein (esmGFP) far from known ones.
- **ESM C, "Cambrian" (Dec 2024):** a representation model (the ESM-2 replacement) at 300M, 600M and 6B. Trained on UniRef plus metagenomic sequences (MGnify, JGI). Reported that 300M matches ESM-2 650M and 600M rivals ESM-2 3B. Modern block parts.

## Field-wide lessons since ESM-2 (useful for us)

- **Bigger stops paying for some tasks.** On ProteinGym (variant-effect benchmark), gains flatten past about 1B weights. Perplexity keeps improving, task scores don't always follow.
- **Data and recipe matter as much as size.** AMPLIFY and ESM C report small models matching much larger ESM-2s through data curation, longer training of the small model, and SwiGLU / RMSNorm-style blocks.
- **Structure as input helps embeddings** (SaProt, ESM3), at the cost of needing structures (or predicted ones).
- **Retrieval helps generation and fitness** (PoET): conditioning on relatives at question time instead of memorising them.

What this means for our track is written as candidate levers in `../ideas.md` ("Ways to improve our models").
