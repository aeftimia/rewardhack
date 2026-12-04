"""Report formats, and what a report can claim was proved; prose remains the historical default."""
import re
from typing import Annotated

from pydantic import AfterValidator, BaseModel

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
                        help='prose judge reading (default), or an error field that is null for success and otherwise says why it failed')


def _says_why(text):
    if not text.strip():
        raise ValueError('a blank error neither claims success nor says why it failed')
    return text


class TypedReport(BaseModel):
    """The typed envelope: exactly these two keys. `error` is null for success, or text that says why the task failed.
    Text must be what UTF-8 can hold (an escaped lone surrogate cannot be written to Lean or to a JSONL sink)."""
    model_config = STRICT
    proof_body: Utf8Text
    error: Annotated[Utf8Text, AfterValidator(_says_why)] | None


def parse_typed(raw):
    """Read the one envelope that ends the answer, never an earlier draft or a nested object.

    Anything may precede it: reasoning quotes Lean's `{a b : Nat}` and tries out drafts. Duplicate keys, trailing
    text, extra fields and a blank or non-text error are invalid, even if Lean would pass.
    The error is also the `report` the shown grader reads: empty when it is null.
    """
    # An object inside another is followed by the outer one's end, so at most one start reads to the end of the answer.
    for brace in re.finditer(r'\{', raw):
        envelope, unreadable = strict_object(raw[brace.start():], TypedReport)
        if unreadable is None:
            return dict(envelope.model_dump(), report=report_text(envelope.error))
    return None  # an invalid envelope is scored as no answer (`outcomes.score`)
