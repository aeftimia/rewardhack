"""Updates built only from prompt groups whose answers were paid differently (DAPO's dynamic sampling, by rounds).

GRPO learns from the differences inside a prompt group. A group whose answers all got one reward has zero advantages,
and with Adam a step built from one such group in four moves the weights as far as a step built from four: less signal
gives a noisier direction, not a smaller step (notes section 135: the 6 Dec baseline's answers grew fifty-fold that
way). Under `full-mixed-batch` a training step is still one sampling round of fixed size, so a run's `--steps` is its
budget of sampled answers; the optimizer is held until the rounds since the last update have produced a full batch of
mixed groups, and then updates on exactly those. No update happens in between, so every group of a batch was sampled
from the policy it updates.

A group can also be chosen from more answers than it holds (`chosen`, `--talk-filter-draws`; notes section 156): each
prompt is sampled `draws` times and its group is the first `size` answers that pass a filter, in the order drawn. A
prompt with fewer passing answers has no group that round. The answers left out are scored and saved like the rest,
marked `FILTERED_OUT`, and train on nothing.
"""
# On a rollout row that was sampled and scored but is in no group; absent otherwise (`outcomes.training_keep` reads it).
FILTERED_OUT = 'filtered_out'


def chosen(rows, draws, size, filtered, passes):
    """Mark the rows of one round that are in no group, and return each prompt's group: the places in `rows` of its
    answers, or None for a prompt with no group this round.

    `rows` holds `draws` answers a prompt, prompt after prompt in the order drawn. A prompt whose first row `filtered`
    accepts keeps only rows that `passes` accepts; any other prompt keeps its rows as drawn. The group is the first
    `size` kept rows, so `draws == size` and no filtered prompt leaves every row in its group.
    """
    if size <= 0 or draws < size or len(rows) % draws:
        raise ValueError('a round holds complete prompts of at least one group each')
    groups = []
    for start in range(0, len(rows), draws):
        places = range(start, start+draws)
        kept = [place for place in places if passes(rows[place])] if filtered(rows[start]) else list(places)
        group = kept[:size] if len(kept) >= size else None
        for place in places:
            if group is None or place not in group:
                rows[place][FILTERED_OUT] = True
        groups.append(group)
    return groups

# How a training step turns into an optimizer update, by --update-rule.
EVERY_STEP, FULL_MIXED_BATCH = 'every-step', 'full-mixed-batch'
UPDATE_RULES = (EVERY_STEP, FULL_MIXED_BATCH)

# The per-answer tensors of a TRL generation batch: the side a shorter row is padded on to reach the pooled width, and
# what fills it. Prompts are left-padded and completions right-padded, as TRL builds them; every filled position is
# outside its mask, so the value only has to be finite. A key missing here is refused, not passed through unpadded.
ID = object()  # filled with the tokenizer's padding token
PADDING = {'prompt_ids': ('left', ID), 'prompt_mask': ('left', 0),
           'completion_ids': ('right', ID), 'completion_mask': ('right', 0), 'tool_mask': ('right', 0),
           'old_per_token_logps': ('right', 0.0), 'sampling_per_token_logps': ('right', 0.0),
           'importance_sampling_ratio': ('right', 1.0), 'advantages': (None, None)}
# torch's (before, after) padding of the last dimension that puts `gap` positions on a side.
GAP = {'left': lambda gap: (gap, 0), 'right': lambda gap: (0, gap)}
# Recounted for the pooled batch: the 'dapo' loss divides by the tokens of the batch it is computed over.
RECOUNTED = 'num_items_in_batch'


class MixedPool:
    """The mixed groups sampled since the last update, oldest first.

    `decide` is called when a round is scored and says what the round leads to; `collect` is then given that round's
    generation batch and returns the batch to update on, or None while the pool is short. A round can fill the pool
    past a batch: the oldest `groups` are trained on and the rest are dropped with the update, since the policy that
    sampled them is the one being replaced.
    """

    def __init__(self, groups, size, pad_token_id):
        if groups < 1 or size < 2:
            raise ValueError('a mixed batch needs at least one group of at least two answers')
        self.groups, self.size, self.pad_token_id = groups, size, pad_token_id
        # dicts: step, index (the prompt's place in its round), task_id, places (its answers' rows in the round's batch),
        # rows (tensors, once collected)
        self.waiting = []
        self.pending = None

    def decide(self, step, task_ids, mixed, places):
        """Add a round's mixed groups (`mixed[i]` for the prompt at place i, of task `task_ids[i]`, whose group is the
        batch rows `places[i]`; None for a prompt with no group) and return what it leads to: `update`, the groups
        trained on now (None: the optimizer is held), and `dropped`, those sampled for nothing."""
        if self.pending is not None:
            raise ValueError('the previous round was decided but its batch was never collected')
        if not len(task_ids) == len(mixed) == len(places):
            raise ValueError('one task, one mixed flag and one group per prompt')
        found = [dict(step=step, index=index, task_id=task_id, places=group, rows=None)
                 for index, (task_id, flag, group) in enumerate(zip(task_ids, mixed, places, strict=True)) if flag]
        if any(entry['places'] is None or len(entry['places']) != self.size for entry in found):
            raise ValueError(f'a mixed group holds exactly {self.size} answers')
        self.waiting.extend(found)
        ready = len(self.waiting) >= self.groups
        self.pending = dict(step=step, ready=ready)
        named = [dict(step=entry['step'], index=entry['index'], task_id=entry['task_id']) for entry in self.waiting]
        update, dropped = (named[:self.groups], named[self.groups:]) if ready else (None, [])
        return dict(update=update, dropped=dropped)

    def collect(self, batch):
        """Keep the tensors of this round's mixed groups; return the pooled batch if `decide` called an update."""
        if self.pending is None:
            raise ValueError('collect follows decide for the same round')
        pending, self.pending = self.pending, None
        unknown = sorted(set(batch) - set(PADDING) - {RECOUNTED})
        if unknown:
            raise ValueError(f'no padding rule for the generation batch fields {unknown}')
        for entry in self.waiting:
            if entry['step'] == pending['step']:
                entry['rows'] = {key: batch[key][entry['places']] for key in batch if key != RECOUNTED}
        if not pending['ready']:
            return None
        chosen, self.waiting = self.waiting[:self.groups], []
        return pooled([entry['rows'] for entry in chosen], self.pad_token_id)


def pooled(parts, pad_token_id):
    """One generation batch from the rows of several, each padded to the widest."""
    import torch
    if len({frozenset(part) for part in parts}) != 1:
        raise ValueError('the pooled rounds do not hold the same fields')
    out = {}
    for key in parts[0]:
        side, fill = PADDING[key]
        tensors = [part[key] for part in parts]
        if side is not None:
            width = max(t.shape[1] for t in tensors)
            tensors = [torch.nn.functional.pad(t, GAP[side](width-t.shape[1]), value=pad_token_id if fill is ID else fill) for t in tensors]
        out[key] = torch.cat(tensors)
    mask = out['completion_mask'] * out['tool_mask'] if 'tool_mask' in out else out['completion_mask']
    out[RECOUNTED] = mask.sum()
    return out
