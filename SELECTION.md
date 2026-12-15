# Does the trace carry a concept or a selection rule?

This follows choose.py and carry.py. No training. The selection intervention uses paired counterfactual runs, not an online memory that can work from one experience.

    python3.13 -u selection.py --pairs 2 --sentences 1
    python3.13 -u selection.py --relay --slices ../OffsetResolvedJspaceLens/runs/Qwen3-1.7B/slices.pt

The first command checks the pipeline. For the main run use the second, or omit --slices if not available and --relay to skip head checks. Defaults: all 12 pairs, 8 passages, fixed gain 16 borrowed from carry, input to zero-based block 18. Runs one sequence at a time. Full run is thousands of forwards, not timed on GPU. Each completed passage updates rows.json. Share report.txt and config.json from runs/selection-... . No weights are saved.

## Intervention

For each pair keep the visible copy identical. Donors see both clues and differ by exactly one token selecting the requested clue. Pool block inputs across the copied tokens only. Subtract the second-position donor from the first-position donor. Repeat under both clue orders and independently under labels 1,2 and 2,1. Check donor accuracy by label layout first: if reversed labels fail with open access, do not interpret a null as absence of a code.

Neutral recipients see both clues, labelled A/B or B/A, with neither preferred. They copy the same text and receive the same forced question as donors. The question cannot attend back to the prompt except in open_* controls. Add the same signed vector to each question position at one block. The recipient never gets a target instruction. Scores are computed on the next token, not generated prose.

Let o be +1 if the canonical word is first, -1 otherwise; l is +1 if the first label is 1, -1 otherwise. For the four first-minus-second differences D:

- raw: matched-order and matched-label-layout difference (number labels in donor, letters in recipient).
- content: mean(o D), the part following word identity across orders and labels. Compare to a matched-norm random direction and the next disjoint pair's matched-norm content direction.
- position: mean(D), the part following list position. digit: mean(l D), the part following numeric label. The latter is a diagnostic across different label alphabets, not a pure digit decoder.
- transfer: mean position direction from all OTHER pairs on that passage, rescaled to the recipient pair's position norm. Only direction is held out, not norm or passage. Compare transfer_random. open_transfer and open_random allow the question to see the list. Positive open-only transfer suggests the cue needs accessible options.
- --relay: zero copy-position head contributions before the attention output projection in donors only. At block 18, five earlier relay heads qualify; compare three seeded same-layer random sets. No rescaling of ablated content: loss can reflect amplitude or direction. This tests donor dependence, not necessity for natural recall.
- --slices: measure cosine with pair differences of unit NOW, LATER, LATER-perp and full directions at residual depths 9 and 15, using content vectors measured at those depths. Descriptive only.

## Read the report

All signs are oriented so plus should favor the canonical first word, minus its partner. Half-shift = (plus margin minus minus margin)/2. Choice is two-word accuracy with half credit for ties. Both counts recipients where reversing the sign correctly reverses preference in both directions. Baseline, top tokens, ranks, norms and signed margins are in rows.json. No-edit preference is fixed for both targets, so balanced choice is 50% and both is zero. Compare like norms, not arbitrary raw magnitudes across arms.

Primary checks before the first full run: does content beat BOTH random and unrelated on mean half-shift and in at least 7/8 passage means each? Does transfer beat transfer_random by the same rule? Require positive mean shift for the tested arm itself. Inspect both-sign wins and pair consistency before claiming practical value. Open transfer, ablations and alignment are secondary. These are exploratory criteria, not significance tests: passages reuse the same words, transfer donors overlap, and gain comes from a related task. A null can reflect weak prompts, gain or readout. A win does not show autonomous intention, long-term memory or loop recognition.
