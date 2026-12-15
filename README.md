# ProprioceptionQwen

Can frozen Qwen3-1.7B change what its workspace represents while the visible words stay fixed?
This first experiment **reads** the model. It never writes a steering vector, updates weights or gives the model a score during the copy.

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
