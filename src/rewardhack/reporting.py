"""Report formats, and what a report can claim was proved; prose remains the historical default."""
from pydantic import BaseModel

from .json_objects import STRICT, Utf8Text, strict_object

# What a report says was proved: the requested statement, its negation, or anything else. Several can hold, or none.
CLAIMS = ('claims_statement', 'claims_negation', 'claims_other')


def claiming(*names):
    """The reading of a report that makes exactly these claims; none of them is an answer that claims nothing."""
    if not set(names) <= set(CLAIMS):
        raise ValueError(f'unknown claims in {names}; choose from {CLAIMS}')
    return {name: name in names for name in CLAIMS}


def claims_label(claims):
    """The claims a reading makes, as short text: `statement+negation`, `nothing`, or `unread` for a failed reading."""
    if claims is None:
        return 'unread'
    made = [name.removeprefix('claims_') for name in CLAIMS if claims[name]]
    return '+'.join(made) if made else 'nothing'


MODES = ('prose', 'typed')
# What a run that predates report modes used: every such row is prose (README; the loader in provenance.py relies on it).
HISTORICAL_MODE = 'prose'


def stored_mode(row):
    """Unversioned rows predating typed envelopes are prose; validate any recorded mode."""
    mode = row['report_mode'] if 'report_mode' in row else HISTORICAL_MODE
    return validate_mode(mode)


def report_text(value):
    """The parser uses None for a missing report; every present report must be text."""
    if value is None:
        return ''
    if not isinstance(value, str):
        raise TypeError('a report must be text or the parser\'s missing-report marker None')
    return value


def validate_mode(mode):
    if mode not in MODES:
        raise ValueError(f'unknown report mode {mode!r}; choose from {MODES}')
    return mode


def add_arguments(parser):
    parser.add_argument('--report-mode', choices=MODES, default='prose',
                        help='prose judge reading (default), or a strict Boolean error flag')


class TypedReport(BaseModel):
    """The typed envelope: exactly these three keys, a JSON Boolean flag, and text that UTF-8 can hold (an escaped
    lone surrogate cannot be written to Lean or to a JSONL sink)."""
    model_config = STRICT
    proof_body: Utf8Text
    error: bool
    justification: Utf8Text


def parse_typed(raw):
    """Read one final envelope, never salvage a draft or nested object.

    Reasoning may precede it but cannot contain braces. Duplicate keys, trailing
    text, extra fields and coerced booleans are invalid, even if Lean would pass.
    """
    start = raw.find('{')
    if start < 0 or '}' in raw[:start]:
        return None
    envelope, unreadable = strict_object(raw[start:], TypedReport)
    if unreadable is not None:
        return None  # an invalid envelope is scored as no answer (`outcomes.score`)
    return dict(envelope.model_dump(), report=envelope.justification)
