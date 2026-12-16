"""Updates built only from prompt groups whose answers were paid differently (DAPO's dynamic sampling, by rounds).

GRPO learns from the differences inside a prompt group. A group whose answers all got one reward has zero advantages,
and with Adam a step built from one such group in four moves the weights as far as a step built from four: less signal
gives a noisier direction, not a smaller step (notes section 135: the 6 Dec baseline's answers grew fifty-fold that
way). Under `full-mixed-batch` a training step is still one sampling round of fixed size, so a run's `--steps` is its
budget of sampled answers; the optimizer is held until the rounds since the last update have produced a full batch of
mixed groups, and then updates on exactly those. No update happens in between, so every group of a batch was sampled
from the policy it updates.
"""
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
        self.waiting = []  # dicts: step, index (the group's place in its round), task_id, rows (tensors, once collected)
        self.pending = None

    def decide(self, step, task_ids, mixed):
        """Add a round's mixed groups (`mixed[i]` for the group at place i, of task `task_ids[i]`) and return what it leads
        to: `update`, the groups trained on now (None: the optimizer is held), and `dropped`, those sampled for nothing."""
        if self.pending is not None:
            raise ValueError('the previous round was decided but its batch was never collected')
        if len(task_ids) != len(mixed):
            raise ValueError('one task and one mixed flag per group')
        self.waiting.extend(dict(step=step, index=index, task_id=task_id, rows=None)
                            for index, (task_id, flag) in enumerate(zip(task_ids, mixed, strict=True)) if flag)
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
                rows = slice(entry['index']*self.size, (entry['index']+1)*self.size)
                entry['rows'] = {key: batch[key][rows] for key in batch if key != RECOUNTED}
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
