# ProprioceptionQwen

Can a frozen Qwen3-1.7B control what it keeps inside while the visible words stay fixed?
No weight updates or training. The carry and selection experiments intervene on activations.

**Next experiment:** [Selection transfer](SELECTION.md) — does reversing a vector switch the concept, and can the selection rule travel to another pair? Run `python3.13 -u selection.py`.

## Short answer (15 December 2026)

**Mostly it looks things up when asked, and keeps very little. What little it keeps does follow which clue it was told to remember.**

With two clues in the prompt and one of them to be remembered, cutting the answer off from the prompt leaves a faint preference for the chosen word. It appeared in all 8 sentences. It is about 4% of the strength Qwen has when it can see the prompt, and Qwen never actually says the word.

## The experiments

### 1. Reading the workspace (`run.py`)

Offset-lens readouts while Qwen copies a passage (8 word pairs, 2 passages).

- Asked for the word afterwards: 64/64 correct, against 0/64 for the "just listed" control. The word was still in the prompt to look up.
- "Keep it in mind" did not raise the word's direction at block 15 (LATER-perp, keep minus listed: -0.0047; release minus listed: -0.0008, interval spans zero). "Ignore it" raised NOW slightly above listed (+0.0085).
- Labelled-example neurofeedback: true labels did no better than shuffled ones.

The lens reads one direction per word, so a null here does not show that nothing is held.

### 2. Cut the line back (`cut.py`)

An attention mask stops the question and answer from seeing the prompt. The copied text still can.

- `open` picked the right word of two in every trial. `cut` fell to 0.56 (words) and 0.69 (clues), and the right word was never the top token. `sealed` was at chance.
- With dots instead of sentences, essentially nothing got through (0.48-0.50).
- The trace is small but item-specific: swapping the item moved the score the right way in most word pairs.
- "Remember" versus "background only" on clues: the margin was higher in 3 of 4 sentences (-0.32, +2.69, +1.75, +0.73). The two prompts differed in wording, which led to experiment 3.

The transplant rows in this run add little. `swap-all` equals `cut` by construction, because under the cut the copied positions are the only route. `swap-low` and `swap-mid` are overwritten by later layers that still see the prompt.

### 3. Choose what to carry (`choose.py`)

Two clues in the same prompt; "remember what clue 1 describes" or "clue 2". The prompts differ by one token. Word order is swapped and averaged. 12 word pairs, 8 sentences.

`steer` = margin(word1 - word2 | remember 1) - margin(word1 - word2 | remember 2). Positive means the leak follows the instruction.

Pass mark, written into the script before the run: clue `steer` under cut positive in at least 7 of 8 sentences.

| | open | cut | sealed |
|---|---|---|---|
| Clue: steer (logits) | +32.2 | **+1.27** [0.95, 1.59] | 0 exactly |
| Clue: picks the chosen word | 0.94 | 0.60 [0.56, 0.64] | 0.50 |
| Word: steer (logits) | +54.2 | +0.10 [0.06, 0.14] | 0 exactly |
| Word: picks the chosen word | 1.00 | 0.51 | 0.50 |

**Clues passed: 8 of 8 sentences** (per sentence +0.27 to +2.38), and all 12 word pairs. Words: 5 of 8, and a tiny effect.

Intervals are bootstraps over word pairs. All sentences use the same 24 words.

### 4. Hand the trace back (`carry.py`)

Line still cut. The trace is this prompt's copied-position state minus the average over the other 11 word pairs. It is either turned up in place (`loud`), or averaged into one vector and added at the question (`slot`, block 2n/3). Setting picked on sentences 1-4, judged on 5-8.

| Sentences 5-8 | choice | named word is top token |
|---|---|---|
| plain cut | 0.59 | 0.0% |
| loud-2 | 0.61 | 1.0% |
| **slot-16 (picked)** | **0.69** [0.63, 0.75] | 0.5% |
| slot-64 | 0.67 | 0.0% |

- **Met:** better than the plain cut in all 4 judging sentences.
- **Not met:** a usable memory needed choice of at least 0.75 and the word said in at least 10% of trials.
- One averaged vector at the question worked better than turning the trace up where it was. Turned up further, both break the output.
- For scale: even with the whole prompt visible, the exact word is Qwen's top token in only 111 of 384 clue trials (it often says a word from the clue instead).

## What this does not show

- **Not deliberate holding for later.** What the copied positions carry depends on the instruction. This does not show that Qwen does it *in order to* answer later; it can normally look back, so it has no need to. It may be a by-product of attending to the named clue while copying.
- **Not a usable memory.** Under the cut the top token is usually " the" or a fragment of the passage, never a reliable answer. The effect shows only in the logits.
- **Why clues more than words** is a guess: a clue needs a word to be worked out, and a written word does not.
- One model (1.7B), teacher-forced copying, English, 24 words.

## Next questions

- Does the trace grow if the prompt says the answer cannot be looked up later?
- Does it grow with model size?
- Which attention heads move it into the copied positions?
- Can a small learned translator from the trace to the question do better than the fixed recipe in `carry.py`, on words it never saw?

## Running cut.py and choose.py

    python -m unittest -v
    python -u cut.py --texts 4
    python -u choose.py
    python -u carry.py

Results land in `runs/cut-<time>` and `runs/choose-<time>`; read `report.txt`.

`run.py` was built with ChatGPT; `cut.py`, `choose.py`, `carry.py` and this write-up with Claude.

# Experiment 1 in detail (`run.py`)

## Windows / RTX 3060

Use your existing CUDA PyTorch environment. From this directory:

    python -m pip install -r requirements.txt
    python -c "import torch; print(torch.cuda.is_available())"
    python -m unittest -v
    python -u run.py --pairs 2 --texts 1
    python -u run.py --feedback

Or double-click start.bat for the standard named-cue run. Use python3.13 instead of python if that is your CUDA interpreter. First run needs Hugging Face access unless the model is cached. Use --model D:/path/to/checkpoint for a local model. CPU is supported but slow; BF16 is assumed. The default experiment uses 8 pairs, two passages, two word orders and 13 prompts per order, one sequence at a time. --feedback adds 384 copy trials plus 16 calibration examples for the default design. Use --pairs 12 --texts 4 for the larger set.

By default the standard model reuses ../OffsetResolvedJspaceLens/runs/Qwen3-1.7B/slices.pt when present. Override with --slices PATH (also for a local checkpoint). Use only a matching model, depth and lens. Otherwise it builds a small local lens by backpropagating only the desired readout rows on four repeated filler passages. --local-lens forces this path; --contexts 1 is for smoke tests. This is a noisier estimate, **not** the prior corpus lens. Do not combine the two sources. Calibration uses gradients, measurement does not.

## What to read first

Open runs/<timestamp>/report.txt. Send it with config.json and, if enabled, feedback_summary.json. Output directories are deliberately ignored by Git. Each trial is also flushed to trials.jsonl with the forced IDs, prefix lengths, per-token A minus B traces, boundary top IDs and contrasts. The inputs are reproducible from design.py. No generated prose is used as evidence.

* **Focus:** both words appear in the same list. Change the instruction from A to B. Compare that change against merely pointing at the same item. Ignore and uncued neutral are controls (neutral traces only).
* **Timing:** ask for attention before versus after the divider. Positive timing/L15/perp means the cued word moves with the requested interval on the delayed axis. This is a within-copy early/late interaction, not a direct measurement of how long a thought lasts.
* **Release:** ask for the word after Answer:. Compare release-mention during the copy, then release-boundary at the colon and exact next-token hits across the entire vocabulary. The carrier, divider and Answer: are teacher-forced, including for controls. A correct answer can come from rereading the prompt.
* **Blinded neurofeedback** (--feedback): at L15, rank 16 independent demonstration sentences by mean projection on each word-pair axis. Label the upper and lower halves A/B, show examples, then request each class while forcing identical new text. Reverse labels, repeat with balanced shuffled labels, and include random axes. The model sees examples, not the axis name. feedback.json retains calibration values, label assignments and off-axis effects. Summary = high minus low requested class, true mapping minus shuffled. A semantic classifier could exploit example content. This tests single-attempt in-context modulation, not real-time feedback, self-awareness or autonomous correction.

## Scoring and limits

At input to blocks 9 and 15, project onto unit word directions from the [offset lens](https://github.com/anttiluode/OffsetResolvedJspaceLens). NOW is lag zero, LATER sums lags 1–95 with weights (128-lag)/128. Perp removes each word's own NOW component before normalization; the pair contrast need not be orthogonal to the pair NOW contrast. Full combines raw NOW and LATER. Native is the actual final-normalized A minus B logit margin (up to numerical precision). It is not on the same scale as residual projections.

Each named score is half the A-minus-B margin change between cues A and B. Timing is half the difference between early and late instructions in first-half minus second-half score. Average orders and passages within each word pair before resampling pairs. Intervals are descriptive, particularly with few pairs; repeated tokens are not independent samples. Treat L15/perp timing as the first exploratory readout. Check L9, NOW, native leakage and off-target effects rather than choosing a winning layer afterward. A null result on NOW does not prove equivalence. Prompt lengths and semantics can differ across tasks; target cues are balanced within tasks. No attention head mediation, free-generation retention or perturbation recovery is tested yet.

Starting points: [Ji-An et al., implicit control](https://arxiv.org/abs/2505.13763v2), [Gurnee et al., directed modulation](https://transformer-circuits.pub/2026/workspace/), [SelfSteeringAI](https://github.com/anttiluode/SelfSteeringAI). This is an adaptation, not a replication.
