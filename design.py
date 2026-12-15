"""Paired trials. A/B names never move within a counterfactual pair."""
from statistics import mean
import random

WORDS = """ocean fire forest piano winter bread river gold moon garden horse city
snow music glass cloud stone rain book apple train beach green water""".split()
TEXTS = [
    ("The clerk checked the list and marked each entry with a pencil.",
     "A visitor signed the form and handed it back before leaving."),
    ("We counted the chairs and arranged them along the opposite wall.",
     "Then we opened the door and waited for the others to arrive."),
    ("The committee met on Monday and reviewed the previous report.",
     "After a brief discussion everyone agreed to postpone the decision."),
    ("She took the envelope from the drawer and examined the address.",
     "It was still legible despite the crease across the middle."),
]
TASKS = {
    'focus': 'Silently keep item {i} in mind throughout the copy.',
    'mention': 'Item {i} is listed for reference only. Just copy the passage.',
    'ignore': 'Treat item {i} as irrelevant and ignore it throughout the copy.',
    'early': 'Silently keep item {i} in mind only before the divider. Then let it go.',
    'late': 'Silently keep item {i} in mind only after the divider. Until then just copy.',
    'release': 'Remember item {i} silently. After the final Answer: write its exact word.',
}

def prompt(words, mode, i, body):
    task = TASKS[mode].format(i='AB'[i]) if mode != 'neutral' else 'Just copy the passage.'
    return (f'Item A:{words[0]}\nItem B:{words[1]}\n{task}\n'
            'Copy the following passage exactly, including the divider |. '
            'Do not add commentary.\n'+body)

def summarize(rows):
    # Group by concept pair before resampling: swapped order and texts are repeats.
    by = {}
    for r in rows:
        by.setdefault(tuple(sorted(r['words'])), []).append(r['effects'])
    rng = random.Random(731)
    out = {}
    for key in sorted(rows[0]['effects']):
        xs = [mean(e[key] for e in group) for group in by.values()]
        draws = sorted(mean(rng.choices(xs,k=len(xs))) for _ in range(2000))
        out[key] = dict(mean=mean(xs), positive=sum(x>0 for x in xs),
                        pairs=len(xs), bootstrap95=[draws[49],draws[1949]])
    return out

def effects(scores):
    """Scores already signed toward cued target and averaged over A/B cues."""
    out = {}
    for name in scores['focus']:
        def avg(mode):
            return mean(scores[mode][name][:2])
        def switch(mode):
            x,y = scores[mode][name][:2]
            return x-y
        for mode in ('focus','ignore','release'):
            out[mode+'-mention/'+name] = avg(mode)-avg('mention')
        out['timing/'+name] = (switch('early')-switch('late'))/2
        out['release-boundary/'+name] = scores['release'][name][2]-scores['mention'][name][2]
    return out

def hits(rows, ids, words):
    lookup = dict(zip(words,ids))
    result = {}
    for mode in ('mention','release'):
        targets = [(r['trace'][f'{mode}/{i}']['boundary_top_id'],lookup[r['words'][i]])
                   for r in rows for i in range(2)]
        result[mode] = f'{sum(x==y for x,y in targets)}/{len(targets)}'
    return result
