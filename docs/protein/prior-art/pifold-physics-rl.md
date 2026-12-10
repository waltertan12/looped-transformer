# pi-Fold reference note: physics-informed RL for structure prediction

**Status: read, verified from the PDF.** Walter raised this paper on 2026-12-09 as a possible direction. The paper is saved at `papers/dang2026-pifold-physics-rl-arxiv-v1.pdf` (16.8 MB, CC BY 4.0). Page-level quotes below come from the text layer of that file. It is background for the idea in `../ideas.md#physics-rl`, not a plan.

**Name warning.** Two different papers are called some form of "PiFold".

- **This one:** pi-Fold (written as the Greek letter pi), "Plausible Biomolecular Structure Prediction via Physics-informed Reinforcement Learning", arXiv:2612.11813 [q-bio.BM], submitted 2026-12-01. Authors Tai Dang, Hieu Tran, Long-Hung Pham, Sang T. Truong, Edward A. Pham, Jeffrey S. Glenn, Thang Luong. No journal venue listed. This is the one about RL with physics rewards.
- **Not this one:** PiFold (Gao et al., ICLR 2023), about protein **inverse** folding, which is the opposite task of predicting a sequence from a structure. Searching "PiFold" finds that one first.

## What the paper does

It takes a co-folding model that is already trained (one that predicts a protein plus a bound small molecule together) and fine-tunes it with reinforcement learning, where the reward comes from physics tools rather than from a distance to the true structure.

- **Why:** the authors argue current diffusion models use "distance-based supervised training without adequately accounting for physically plausible interactions". So a prediction can score well on distances and still have atoms clashing or impossible bond geometry.
- **RL algorithm:** Group Relative Policy Optimization (GRPO), the same family used for reasoning RL in language models. They treat the diffusion sampling process as the thing the policy controls, and they "replace the base model's standard sampler with a reverse-time" stochastic sampler to get the randomness GRPO needs.
- **Rewards** (a weighted sum, with the weights they used): Rosetta all-atom energy (weight 1.0), AutoDock Vina binding affinity (1.0), ligand strain energy (0.3). A KL penalty keeps the policy near the starting model, with separate strengths for the ligand (1e-5) and the structure (2e-3).
- **Base model:** "We initialize our model from Protenix Mini 0.5 (130M)". AlphaFold3, Boltz1, Boltz2 and Protenix are the baselines it is compared with, not the thing fine-tuned.
- **What is trained:** "During training, only the diffusion module is updated, while all other model components remain frozen."
- **Compute:** 28,000 steps, batch size 32, across 16 NVIDIA H100 GPUs, peak learning rate 1.5e-5, AdamW with cosine annealing and 1,000 warm-up steps.
- **Data:** 50% PDB structures, 25% synthetic pharmacophore data, 25% BindingDB monomer data. PDB clustered at 40% sequence identity.

## Results they report

- **FoldBench:** best overall MolProbity score of 1.34, "halving steric clashes and nearly eliminating rotamer outliers". MolProbity is a standard geometry-quality score where lower is better.
- **Binding affinity correlation:** R = 0.631, against its own starting point Protenix Mini (0.611) and AlphaFold3 (0.546, read from the same passage).
- Also claimed state of the art on SKEMPI (effects of mutations on protein pairs), CASP16 and OpenFE (binding affinity), and Run-N-Poses (ligand geometry).
- A human evaluation is mentioned without detail in the abstract.

All of these are the authors' own numbers and have not been checked by anyone here.

## Limitations the paper itself states

- Fine-tuning only the diffusion module "limits the model's ability to discover alternative binding sites beyond those encoded in the pretrained Pairformer", so the RL mostly makes local refinements to binding modes the base model already had.
- Training "is sensitive to hyperparameter choices, particularly the learning rate and KL" strength.

## Why it matters to us

The useful idea is not the ligand docking. It is that **a physics energy function is a verifier**. It gives a score for a proposed structure without needing the right answer, which is what RL with verifiable rewards needs. That is the same shape as the arithmetic track's checkable answers, applied to biology. See `../ideas.md#physics-rl` for what we would have to build first.
