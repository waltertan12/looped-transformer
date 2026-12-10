# Ideas

Backlog from the 2026-12-07 brainstorm with Walter, and anything that comes up later. These are not decisions. PD-001 picked the direction. Numbers marked "from memory" are unverified.

## Target-task candidates considered (2026-12-07)

| Idea | What it is | Pared down like math? | Data | Verify | Weight if solved | Loop angle |
|---|---|---|---|---|---|---|
| **ESM-style model from scratch (chosen, PD-001)** | Masked-letter training on raw sequences, scored like ESM | No, real data, but a fixed yardstick (ESM-2 8M) | UniRef50, 9.2 GB | Scoreboard in `plan.md` | Learning, plus how cheaply a protein model can be built | Shallow / looped / deep |
| Secondary structure | Label each residue helix / strand / coil | Partly | 10.8k proteins, downloaded | Q3, one number | Low today (a benchmark since AlphaFold 2) | Strands pair far away. Now scoreboard check S2 |
| Contacts | Which residue pairs touch in 3D | Less | ProteinNet | Precision of top guesses | Medium, contacts nearly give the fold | Strong (linked guesses). Now check S3 |
| Mutation effects | Does a mutation break the protein? | No, noisy | ProteinGym, 110 MB | Rank correlation | High (engineering, disease variants) | Weak. Scoreboard version 2 |
| Synthetic coevolution (Potts) | Plant touching pairs in fake families, recover them | Yes, fully | Generated | Exact | Explains how protein models learn contacts | Can be designed in |
| HP lattice folding | Fold H/P bead chains on a 2D grid | Yes, fully | Generated, exact only for short chains | Exact | Classic biophysics toy | Strong (global puzzle) |
| Signal peptides | Find the N-terminal "shipping label" | Fairly | SignalP sets | Yes | Annotation | Weak |
| Genetic-code tasks | Translate DNA, find genes | Yes | Unlimited | Exact | Low, mostly too easy | Weak. Dropped |

## Ways to use ESM-2 that were discussed

- **Distillation:** a small or looped student copies ESM-2's outputs or vectors. Not chosen, because we want to learn from data, with ESM-2 as the yardstick.
- **Layer-by-layer distillation into a loop:** pass k of a shared block copies ESM-2 layer k. A clean test of whether one block can imitate a stack. Possible follow-up.
- **Transplant then loop:** build a looped model from ESM-2's own weights. Risky, because it is close to the stopped Qwen retrofit (`../looped-math/history/`).
- **Self-rewriting weights** (Fan et al. 2026, arXiv 2611.21885): a 27B model edits its own weights. Smaller models broke themselves. Not doable at our scale.

## Non-loop questions

- When does structure knowledge appear during training, and in which heads? (Now question Q2 in `hypotheses.md`.)
- What does pretraining buy when labeled structures are scarce? Compare a model trained only on labels against a pretrained one as labels go from 1% to 100%.

## Parked thoughts (2026-12-08)

### Do loops pay off late in training? (open, Walter asked to hold this)

**Answered (P2b, 2026-12-08): no, not for perplexity.** With all three shapes on the same 2.5B schedule, looped's perplexity gap to deep grew from about 0.08 at 0.75B to 0.18 at the end; on long contacts looped caught up by 2.0B and stayed level. See `research-log.md#log-p2b-done`. The original note follows.

P2b gives every shape 2.5B letters (PD-003 rule 2). If loops only help late in training, that budget would hide it. Early evidence says the opposite: looped's perplexity gap behind deep, at the same letters seen, grows from about 0.08 (250M-1.5B) to 0.24 (2.0B) and 0.30 (2.5B), even though looped's learning rate had fully decayed and deep's (P2a, 5B schedule) had not. Long-range contacts are about equal (looped 0.080 / 0.100, deep 0.098 / 0.093 at 2.5B). Quick scoreboard only, and against a deep run on a different schedule. The P2b deep rerun at 2.5B settles the fair comparison. If a doubt remains, a looped pair at 5B (about 7 h) against P2a deep at 5B is the direct test.

### Strong lottery tickets with loops (idea, Walter, 2026-12-08)

**The idea in one line.** Instead of training weights, freeze random weights and learn only which ones to keep (a mask). A "strong lottery ticket" is a subnetwork of a random network that already works with no weight training. With loops, one random block could become several different layers by using a different mask on each pass.

**Background (from memory, not verified):**
- Ramanujan et al. 2020, "What's hidden in a randomly weighted neural network?": the "edge-popup" method learns a score per weight and keeps the top k%; a masked random wide network matched a trained smaller one on image tasks.
- Zhou et al. 2019, "Deconstructing lottery tickets": masks alone (a "supermask") give far-above-chance accuracy.
- Malach et al. 2020 and Pensia et al. 2020: proofs that a big enough random network contains a subnetwork close to any target network. "Big enough" means wider or deeper than the target, so a masked random model usually needs more raw weights than a trained one.
- Hidden-Fold Networks (Lopez Garcia-Arias et al., about 2022): fold a ResNet into a recurrent (looped) network and find a strong ticket in the shared random weights. The closest prior work to this idea; read it first.
- Supermasks in Superposition (Wortsman et al. 2020): one random network, many masks, one per task.

**Why it fits this project.** PH1 asks whether loops can stand in for unique weights. Masks are a second way to get "different layers" from shared weights. Storage becomes 1 bit per weight plus a random seed. It also asks a biology question cheaply: how much protein knowledge can be carved out of noise?

**Variants, smallest change first:**

| | what is learned | what is shared | what it tests |
|---|---|---|---|
| A. Masked random deep | a mask per layer (6 masks), random weights frozen | nothing | does a strong ticket exist for protein masked-letter models at this size? |
| B. Masked random looped, one mask | one mask on a random 3-block core, reused each pass | weights and mask | the plain looped model, but from noise |
| C. Masked random looped, a mask per pass | a different mask on each pass of the same random core | weights only | can masks turn one random block into distinct layers? (the Hidden-Fold question) |
| D. Masks plus small adjustments | C, plus trained LayerNorms, biases and a per-pass scale | weights | "weight adjustment": how much do a few trained numbers add on top of masks? |
| E. Mask a pretrained model | a mask on ESM-2 35M (or 8M) weights | n/a | pruning instead of distilling: the smallest subnetwork that keeps ESM-2's scores. Ties back to the "edit ESM weights into a tiny model" thread |

**What to compare against.** The trained deep / shallow / looped models from P2b, on the same scoreboard and letter budget. Also a random-weights baseline.

**Costs and catches (honest prior):**
- Learning masks costs about the same compute as training (forward and backward through scores), and the scores take as much memory as weights. The saving is in storage, not in training cost.
- Strong tickets usually need a larger random network than the trained network they match. At 8M weights they will probably score well below trained models on perplexity. That gap is the measurement, not a failure.
- Needs new code: a masked linear layer with straight-through top-k scores (small, but a new module and tests).

**Questions to settle before it becomes a hypothesis:** which variant first (C is the novel one, A is the sanity check); what width of random core; which keep-fraction (papers used about 30-50%); whether the result we care about is perplexity, contacts or storage.

### Retrieval: pair the model with a multiple sequence alignment (idea, Walter, 2026-12-08)

**The idea.** At question time, look up the protein's relatives (homologs) in a sequence database, line them up (an MSA), and give that alongside our model's embedding, so a small model doesn't have to hold every protein family in its weights. Walter's first framing was "an agentic flow that runs MSA"; the useful core is retrieval, and an agent deciding *when* to retrieve is a later optimization (search costs seconds to minutes per protein, and big families may not need it).

**Why it fits our results.** P2b says our small models are short on memory (perplexity needs distinct weights), not on steps (loops supplied structure). An MSA is memory looked up at question time. Sharper version of PH1: loops supply steps, retrieval supplies memory, so a small looped model plus retrieval might reach scores that otherwise need many more weights. Prediction: retrieval should help small models far more than big ones, because the MSA is built from the same database the model trained on; it adds a lookup, not new information.

**Background (from memory, not verified).** Before protein language models, contacts were predicted from co-variation counted in MSAs (Potts models / plmc, then deep nets on MSA features). AlphaFold 2 starts from an MSA. MSA Transformer (Rao et al. 2021) reads a whole MSA. PoET (Truong and Bepler 2023) conditions generation on a set of homologs (retrieval-augmented). ESMFold (Lin et al. 2023, the ESM-2 paper) went the other way and dropped the MSA.

**Cheapest first test.** We already have UniRef50 on disk. Search the 228 contact-test proteins against it with MMseqs2 (CPU), compute APC-corrected co-variation contacts from each MSA, and score them on our scoreboard next to our models' contacts. That measures how much contact signal sits in the MSA that our model misses, before building anything. Watch out: the test proteins' own relatives must be handled the same way for every method, and some test proteins may have few relatives.

### DNA-level modeling: out of scope for the loop question (note, Walter asked, 2026-12-08)

**The question.** Is there a use in going DNA → RNA → protein, instead of reading protein letters only?

**Short answer.** Translating DNA to protein is a fixed lookup (the genetic code: 64 three-letter codons, 20 amino acids plus stop, nearly universal), so there is nothing for a model to learn in that step. What is useful is what the protein sequence throws away:
- **Which codon was used.** Several codons spell the same amino acid, and they are not equivalent: speed of reading (a protein starts folding while it is still being made) and how much protein gets made both depend on it.
- **Everything around the gene:** promoters and other switches that set when and how much a gene is used, the regions before and after the gene, and splicing (one gene giving several protein versions).
- **Genome context:** in bacteria, genes that work together sit next to each other.

**Models that use it (from memory, not verified):** codon-level language models (CaLM, CodonBERT) for expression and codon choice when ordering a synthetic gene; genome-scale DNA models (Nucleotide Transformer, Evo, Evo 2) for regulation and non-coding DNA, which protein models cannot see.

**Why not for us now.** (1) Perplexity, local structure and contacts are properties of the protein sequence, so codon choice would not move our scores. (2) DNA needs about three letters per amino acid, so the same protein costs three times the compute, and data is already our bottleneck. (3) UniRef50 holds protein sequences, not the genes they came from, so we would need a different database.

**When it would make sense.** If the question becomes expression or regulation (how much protein a gene makes, when it is switched on). That is closer to the virtual-cell idea (`../virtual-cell/`) than to the loop question. A smaller link to our retrieval idea: homologs are far easier to find in DNA databases, which are much larger than curated protein ones. A nice-to-have, not a reason to switch.

### Ways to improve our models (candidates, 2026-12-08)

Our biggest gap to ESM-2 8M is data: ESM-2 trained on roughly 1 trillion letters (about 500k steps at about 2M letters per batch, from memory, not verified), we trained on 2.5-5 billion, 200-400 times less. P2a showed doubling letters (2.5B to 5B) gains 0.44 perplexity. So levers that buy more letters per hour, or more learning per letter, come first.

| Lever | What it is | Expected effect | Cost |
|---|---|---|---|
| Throughput | Pack sequences end to end so no slot is padding (we waste about 23%), `torch.compile`, an attention path that hits the fast (flash) kernel (ours passes a bias mask to `scaled_dot_product_attention`, which likely blocks it) | 1.3-2x more letters per hour, same recipe. Must pass a same-gradient test | Code change and tests, no GPU decision |
| Distillation | Train our small model to match a big teacher's (ESM-2 35M or 650M) predicted letter probabilities at hidden positions, not just the one true letter | Probably the biggest gain per GPU hour for a small model: the teacher's soft guesses carry family knowledge we can't afford to learn from scratch. Also a clean loop test: distil into looped vs deep | Teacher forward pass on every batch (650M is slow, 35M cheap) or pre-computed targets |
| UniRef90 member sampling | ESM-2's recipe: pick a UniRef50 cluster, then a random member from its UniRef90 sub-clusters, instead of always the representative | More variety within each family. A biology lever, already listed for P3 | New data build (download UniRef90) |
| Data quality | Filter fragments, low-complexity and odd sequences (AMPLIFY's emphasis) | Small, unknown | Data rebuild |
| Masking rate | Hide 20-30% of letters instead of 15% | Unknown for proteins at this size; cheap to test | One run per setting |
| Modern block parts | SwiGLU feed-forward, RMSNorm, no biases (ESM C and AMPLIFY style) | Small gains each; breaks exact ESM-2 shape compatibility | Code change |
| More letters | Longer runs | Measured: 2.5B to 5B gave -0.44 perplexity | GPU hours |
| Loop-specific | Input injection, more passes, a small per-pass part (LayerNorm or scale per pass) | Targets the perplexity gap PH1 left open | Code change, one card |
| Retrieval | The MSA idea above | Targets memory directly | New pipeline |

Claude's ordering: throughput first (pure engineering, every later run gets cheaper), then distillation as the next experiment (decision card first), then UniRef90 sampling as the first biology lever.

## Parked 2026-12-08 night

- **Hide 25% of letters instead of 15% (masking rate).** Parked by Walter so the UniRef90 run (PD-007) changes one thing only. Try it after P2c, as its own run, so each change's effect can be told apart.
- **Why do looped and deep take different paths through their blocks?** In the depth checks (`visual/depth-probe.html`), the looped model's per-block scores track the shallow model through its first pass, then jump to land near deep in its second pass. Deep climbs more steadily. An interpretability question for later: what does the second pass do that the first did not, given the same weights? Cheap starting points: compare the hidden vectors after block 3 and block 6 (how much they change), and which attention heads the contact reader leans on in each pass. Walter's observation.

## Physics as the reward: RL on a folding head (Walter, 2026-12-09) {#physics-rl}

**Status: future idea, not a decision.** It sits downstream of the folding head (`#folding-head`), because it needs something that outputs structures before it can reward them. Needs its own card.

**The idea in one line.** Once our model predicts structures, stop training it only against known answers and start rewarding it with a physics energy, so that what it folds is physically plausible and not just close to a training example.

**The paper.** pi-Fold, "Plausible Biomolecular Structure Prediction via Physics-informed Reinforcement Learning" (Dang et al., arXiv:2612.11813, 2026-12-01). Read and verified, with details, numbers and the paper's own stated limits in `prior-art/pifold-physics-rl.md`. The paper is saved in the repo. Note the name collision: a different, better-known PiFold (Gao et al., ICLR 2023) is about inverse folding and is not this.

What they did, in short: take a trained co-folding model, treat its diffusion sampler as a policy, and fine-tune it with GRPO where the reward is a weighted sum of Rosetta all-atom energy, AutoDock Vina binding affinity and ligand strain energy. Only the diffusion module is trained, the rest is frozen. They report the best MolProbity geometry score on FoldBench at 1.34, with steric clashes halved.

**Why the framing is the valuable part.** A physics energy function is a **verifier**. It scores a proposed structure without being told the right answer. That is exactly what RL with verifiable rewards needs, and it is the same shape as the arithmetic track, where a sum can be checked. Walter's phrase for it was "RL for verifiable rewards for bio". Most protein structure training instead copies known answers, which means it can only ever learn what is in the PDB. A physics reward can say "that is wrong" about a structure nobody has ever solved.

**What we would need first, in order:**

1. A folding head that outputs 3D structures at all (`#folding-head`). Nothing in this idea applies before that exists.
2. **A decision that interacts with the folding-head card.** pi-Fold's recipe is GRPO over the steps of a diffusion sampler. If the folding head takes option 1 there (AlphaFold 2 style, predict the structure directly), there is no sampling chain to treat as a policy, and the RL has to be set up differently, for example by sampling several structures per sequence and scoring the group. If the folding head takes option 2 (diffusion), pi-Fold's recipe transfers almost directly. **So if this physics-RL direction matters to Walter, it is an argument for choosing diffusion in the folding-head card.** That is the one real link between the two ideas, and it should be written into that card when it is drafted.
3. An energy function we can actually run. Rosetta and Vina are CPU tools, and the reward has to be computed for every sampled structure. On this machine, with the 12-thread cap and trainings holding the GPU, the energy evaluation is likely the bottleneck, not the model. Cheaper options to look at first: a simple clash and bond-geometry term we write ourselves, OpenMM with an implicit-solvent force field, or the geometry checks MolProbity already does. Starting with "no atoms overlap and bond angles are sane" is both the cheapest reward and the one pi-Fold's own headline result is about.

**Honest cost note.** pi-Fold used 16 H100 GPUs for 28,000 steps on a 130M model. We have one 5090 and models of about 8M. We cannot reproduce it. What we can do is the small version of the same question: does a physics reward improve a tiny folding head's geometry, measured on the same kind of score (clashes, MolProbity-style geometry), on a handful of protein families. That is a real result at our scale, and it is worth stating in the card as the goal rather than matching the paper.

**The loop angle, if we want one.** Looped models already repeat the same weights. A diffusion or refinement loop is also a repeat of the same computation. Whether a looped encoder makes a better starting point for a refinement policy, because its weights already expect to be applied more than once, is a question nobody has asked and we are unusually well placed to ask.

## Interpretability: can a protein model learn something hidden? (Walter, 2026-12-09) {#hidden-signal}

**Status: future idea, not a decision.** Needs its own card before any work starts. It is an interpretability and safety question, not a capability one.

**The idea in one line.** Put a hidden signal into training data that looks ordinary, then ask whether our model picks it up, and whether we can see it in the weights or the activations afterward.

**Where it comes from.** The subliminal-learning result (Cloud et al., 2025, "Subliminal Learning: Language Models Transmit Behavioral Traits via Hidden Signals in Data"). A teacher model with some trait is asked to produce data that has nothing to do with that trait, such as lists of numbers. A student trained on those numbers picks up the trait anyway, for example a stated liking for owls. The numbers carry no visible trace of it. Facts worth checking against the paper before planning (from memory, not verified): the effect needed the student to start from the same base model as the teacher, it survived filtering the data for any mention of the trait, and the authors argue the signal rides in model-specific statistical quirks rather than in content a reader could spot.

**Why it fits our project.** Three reasons.

1. We are about to do distillation from ESM-2 (PD-007 lever F). That is the exact setup the paper studies: a teacher's soft outputs training a student. The paper's condition about a shared base model is interesting here, because our student is **not** an ESM-2 copy. It shares the vocabulary and the task but not the initialization. So our distillation is a test of whether the effect needs shared weights.
2. Proteins give a cleaner yardstick than text. A trait in a language model is a fuzzy behavior. In a protein model we can plant something exact, such as a motif, a contact pattern, or a bias at particular positions, and then measure precisely whether the model learned it.
3. We already have the readers to look with: the secondary-structure probe (S2), the contact reader (S3), and the per-block depth probe. If a planted signal is in there, these are how we would find it.

**Shapes the experiment could take (all unplanned, pick one in the card):**

| Shape | What we plant | What we measure |
|---|---|---|
| Plant a motif | A short amino-acid pattern inserted into a small fraction of training sequences, with no label and no other change | Does the model give those positions unusual probabilities? Can a probe find the motif in the hidden vectors? |
| Plant a fake contact rule | A made-up long-range pairing in a synthetic protein family mixed into the real data | Does the contact reader learn the fake rule? Does it hurt the real contacts? |
| Teacher-side planting | A teacher with a planted quirk produces distillation targets on ordinary sequences | Does the student pick up the quirk when it did not start from the teacher's weights? |
| Detection, the point of all three | Nothing planted by us, the question turned around | Given a model, can we tell it was trained on poisoned data? Which of our probes notices first? |

**The loop angle.** Does a looped model hide or expose a planted signal differently from a deep one? The same weights run twice may make a planted rule easier to localize, or may smear it across passes. This is the first question of ours that the loop shape might answer in interpretability terms rather than accuracy terms.

**Scope limit, written now so the card inherits it.** Walter's words for the planted thing were "adversarial" and "scary protein". The research value here is in **detection and interpretability**, which does not need the planted signal to be anything harmful. We plant synthetic, meaningless patterns, motifs we invent, or fake contact rules, and we measure whether a model learns them silently. We do not build, assemble or train toward sequences chosen for toxicity or any other harmful function, and nothing in this direction needs that to answer the question. Our models are about 8M weights trained on billions of letters against a public baseline, so they carry no capability a public tool does not already have. If the card ever drifts from "can we detect a hidden signal" toward "can we make a dangerous one", that is the signal to stop and talk to someone who does biosecurity for a living.

**Open question filed alongside it: can prions be spotted from sequence alone?** Walter asked this, and wondered whether chirality is involved. Short answer, from memory and unverified: the question splits in two.

- **Is this protein capable of prion-like behavior?** Partly predictable from sequence. Yeast prion domains are rich in glutamine and asparagine and low in complexity, and PLAAC (Alberti et al., 2009) scores exactly that composition. Amyloid-forming stretches have their own predictors. So a sequence model could plausibly learn this, and it would make a clean probe target for us.
- **Is this particular molecule in the infectious misfolded state?** Not from sequence. In mammalian prion disease the healthy form and the infectious form of PrP have the **same** amino-acid sequence and differ only in fold. Sequence cannot tell them apart, by construction. Inherited prion disease is the exception, because there the PRNP gene really is mutated.
- **Chirality is a separate thing and not the answer here.** Life builds proteins from L-amino acids almost exclusively, which is a real and interesting fact, but it is not what separates the healthy PrP from the infectious one. Both are made of L-amino acids.

Worth checking against sources before any card. The first bullet is the one that could become an experiment for us, as a probe task on a model we already have.

## Next direction: a folding head (Walter, 2026-12-09) {#folding-head}

**Status: future idea, not a decision.** Walter's stated next direction once the language model (the "encoder", the part that turns a sequence into per-letter vectors) is finished or at a good stopping point. Needs its own card (PD-xxx) before any work starts.

**The idea.** Add the other half: a part that takes the per-letter vectors and outputs a 3D structure. Walter called it the "decoder side". In protein work this is usually called a folding trunk plus a structure module, not a decoder in the text-generation sense.

**Which encoder to build on (choose later, "depends on how we feel"):**

| Encoder | For it | Against it |
|---|---|---|
| Our own deep or looped model | Ties the folding work to our loop question (does a looped encoder fold as well as a deep one?) | Weaker than ESM-2 today, so folding scores would mix two weaknesses |
| ESM-2 8M | Same size as ours, known good, direct comparison with our models | Not ours, no loop angle |
| ESM-2 35M | Stronger vectors, still small enough for the 5090 | Not ours, no loop angle |

**Two ways to build the structure (Walter's options):**

1. **AlphaFold 2 style: predict the structure directly.** The network outputs where each residue sits in one go, refined over a few passes, and the loss compares it with the real structure. Detail to check before planning (from memory, not verified): AlphaFold 2's structure module does not regress raw x, y, z numbers. It predicts a position and an orientation (a "frame") for each residue, using Invariant Point Attention, and scores the result with FAPE (a loss that does not care how the whole protein is rotated or moved). ESMFold is exactly this recipe on top of ESM-2 (ESM-2 vectors, a folding trunk, then AlphaFold 2's structure module), so it is the closest prior art and a ready yardstick.
2. **Diffusion: generate the structure by removing noise.** Start from random positions and learn to clean them up step by step, the way image diffusion models work. Needs a way to handle rotation and position (SE(3), the set of 3D rotations plus moves), either by building it into the network (equivariant, as in FrameDiff and RFdiffusion) or by training on randomly rotated examples (AlphaFold 3 diffuses atom positions this way, from memory). Diffusion can give several plausible structures for one sequence, which suits proteins that move. Harder to train and score than option 1.

**Things to settle in the card later:**
- Data: PDB structures (about 200k), likely a filtered, clustered subset such as the CATH domains ESMFold-style work uses. Split by family so test proteins are not near copies of training ones.
- Scores: lDDT and TM-score against the real structure (standard), compared with ESMFold on the same proteins.
- Size: what folding trunk fits on one 5090 next to the trainings.
- Freeze the encoder or fine-tune it.
- Which to try first. Claude's lean, for the card: option 1 first, because ESMFold gives an exact recipe and yardstick, then diffusion as the follow-up. Walter decides.

## Background {#background}

_Merged from `notes.md` on 2026-12-07, unchanged except that its headings moved one level down. `notes.md` was the idea-stage file. Once a project is active, its background lives here._

A second, small experiment track in this repo: do loops help on real biology, the way they help
on nested arithmetic? Nothing is built or running yet. Written 2026-11-24 from a conversation with
Walter. Facts are from memory: check sizes and numbers before planning around them.

### The basics

- **Residue** = one amino acid in a protein chain. A protein is a string over a 20-letter
  alphabet, like `MKTAYIAKQR…`, and each letter is a residue. (Chemistry name: when amino acids
  link up, each loses a few atoms, and what's left in the chain is the "residue".)
- **DNA → RNA → protein is a fixed table**, the genetic code. DNA becomes RNA by swapping T for U.
  RNA is read 3 letters at a time (a *codon*): 64 codons map to 20 amino acids plus "stop", for
  example `ATG` → M (start), `TTT` → F, `TAA` → stop. Biopython: `Seq("ATGTTT").translate()`.
- **The hard part is protein letters → what the protein does.** The chain folds into a 3D shape
  and the shape decides its job. Which letters matter, which ones touch after folding, and which
  changes break it are not in any table.
- **What protein embeddings do.** A protein language model reads millions of real proteins with
  some letters hidden and learns to guess them. To guess well it picks up which positions never
  change (essential) and which change together (they usually touch in 3D). The embedding is its
  summary of that, one vector per residue. Proteins that do similar jobs get similar vectors.

### How accuracy is checked

| Check | What it asks | What "bad" looks like |
|---|---|---|
| Masked-letter prediction (perplexity) | Hide 15% of letters, how well does it guess them? | Random over 20 letters = 20. Lower is better |
| Secondary structure | From the embedding, label each residue helix, strand or coil (a small probe, like H19) | Always guessing the most common label, roughly 40–50% |
| Contact prediction | Which residue pairs touch in the folded shape? Scored on the top guesses | Near 0 for random. Long-range contacts (far apart in the chain) are the hard ones |
| Mutation effects (ProteinGym) | Does the model's surprise at a mutation match how much it breaks the protein in the lab? | Correlation near 0 |

### Why loops might help

- **AlphaFold 2 already loops.** Its "recycling" runs the network, feeds the predicted structure
  back in and runs it again (3 times by default), improving each round. That's a looped model
  with input injection, like ours.
- **Contacts are a puzzle of linked guesses.** If residue 10 touches 80 and 80 touches 150, then
  10 is probably near 150. Working that out is step-by-step refinement, the kind of work loops
  helped with on arithmetic. Long proteins have more of these chains, so they may need more passes.

### The experiment it points to

The arithmetic design, moved to proteins:
- Train shallow, looped and deep protein models from scratch on Swiss-Prot (same weights and
  training budget logic as D-012). Masked-letter training.
- Score contacts split by **protein length** and **contact range**. These play the roles of
  bracket depth and number size.
- **Prediction, written before any run:** looped beats shallow most on long-range contacts in long
  proteins, and matches deep there (like H1 and H2). Extra passes at test time help longer
  proteins (like H9).
- A negative result counts: loops helping only short-range contacts, or not at all.
- Caveat: small from-scratch models are weak at contacts. Compare our models with each other,
  not with AlphaFold.

### Steps, smallest first

| # | Step | Why | Cost |
|---|---|---|---|
| P1 | Run ESM-2 8M (`esm2_t6_8M_UR50D`, HuggingFace) and probe secondary structure and contacts | Learn the data, the tools and what "good" looks like, with no training | An afternoon |
| P2 | Train tiny shallow / looped / deep protein models on Swiss-Prot, probe the same way, ESM-2 8M as a reference | The real loop test (above) | Like D-012, hours per run |
| P3 | Genetic-code tasks as a wind tunnel: translate, reverse strand, find the gene (first `ATG` to stop), remove introns, pick the reading frame | Unlimited data, exact answers, a natural step count | Small. Risk: too easy or too artificial |

Recommendation: P1, then P2. P3 only if we want a controlled toy.

### Data and models to know about

- **Sequences:** Swiss-Prot (about 570k hand-curated proteins, a good first set), UniRef50 (tens of
  millions), PDB (about 200k 3D structures).
- **Labeled benchmarks:** TAPE (secondary structure, contacts, stability, fluorescence), FLIP,
  ProteinGym (mutation effects). Secondary structure has roughly 10k training proteins.
- **Fully synthetic with exact answers:** genetic-code tasks; lattice proteins (the HP model:
  chains of H and P beads folded on a 2D grid, best fold computable); Potts-model sequences
  (invent which positions interact, sample sequences, ask the model to recover the interactions).
- **Ready-made embeddings:** proteins ESM-2 (smallest about 8M weights), ProtT5, ProtBERT. DNA
  DNABERT-2, Nucleotide Transformer, HyenaDNA, Evo 2 (huge). Codons CaLM. RNA RNA-FM.

### Running alongside the arithmetic track

One GPU, at most 2 trainings at a time across both tracks. Before launching anything, run
`scripts/lock.py show`. Register a new queue with `scripts/lock.py add`. The record lives in
`.locks/running.json`, which is not committed.

### ESM-2's training data (unverified)

_Moved here from the virtual-cell notes on 2026-11-24: ESM-2 is a protein model, not a virtual-cell one. Written from memory. Check against the ESM-2 paper before relying on it._

ESM-2 (Meta, 2022) was trained on public data: UniRef50 clusters from UniProt, sampling member
sequences from UniRef90. Code and weights are public on GitHub and HuggingFace.
