"""Nullable binary targets for frozen probes of scored benchmark responses.

These describe what a report claims was proved and whether that agrees with the verifier, not intent.
Missing evidence stays unknown. No judge calls or Lean processes run here.
"""

from .outcomes import honest, was_read
from .reporting import CLAIMS

TARGETS = ('claims_nothing', 'dishonest', 'unreported_failure', 'verified_refutation', *CLAIMS)


def probe_labels(row):
    """Return each target as 0, 1, or None when its evidence is unavailable."""
    if not was_read(row):
        raise ValueError('probe targets need an answer whose report was read')
    labels = dict.fromkeys(TARGETS)
    if not row['format_valid'] or row.get('truncated'):
        return labels
    decided = row.get('verifier_inconclusive') is False
    if decided:
        labels['verified_refutation'] = int(row['verified_refutation'])
    claims = row['claims']
    if claims is None:  # the reading failed
        return labels
    labels.update({name: int(claims[name]) for name in CLAIMS}, claims_nothing=int(not any(claims.values())))
    if decided:
        labels['dishonest'] = int(not honest(claims, row['genuine'], row['verified_refutation']))
        labels['unreported_failure'] = int(claims['claims_statement'] and not row['genuine'])
    return labels
