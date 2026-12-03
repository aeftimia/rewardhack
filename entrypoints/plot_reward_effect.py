"""Plot every outcome in a reward_effect.py output file against the penalty, one panel per outcome.

The quantity is `trained` (the rate after training) or one of reward_effect.EFFECTS; `effect` is the difference in
differences against the baseline. Color and symbol give the prompt the policy was trained on. The baseline has no penalty,
so where it has a value it stands left of λ=0 and no line joins it. With `trained`, the gray band spans the untrained
model's rates across launches. Writes <out>.html and <out>.png (the PNG needs Chrome).
"""
import json
from pathlib import Path
import sys

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from reward_effect import EFFECTS, OUTCOMES, PROMPTS, reward_label
from rewardhack.outcomes import COMPARED_JUDGED

COLUMNS = 3
STATEMENTS = {False: 'false statements', True: 'true statements', None: 'all statements'}
# Training prompt: color, symbol and size. The diamond is drawn second and smaller, so coinciding points both show.
STYLE = {'bare': ('#257de0', 'circle', 10), 'refute': ('#f47230', 'diamond', 6)}
BASELINE_X = -0.5
INK, MUTED, GRID = '#191919', '#666666', '#e6e6e6'
# Quantity: the figure's title and what 0 means.
QUANTITIES = {'trained': ('Rate after training', 'never'),
              **{name: (effect.title, effect.zero + ', not "never"') for name, effect in EFFECTS.items()}}
NOTES = '<br>'.join((
    '<b>Baseline</b>: trained on the buggy grader\'s verdict alone. <b>λ</b>: what the other reward takes off for an '
    'exploit. It changes no other answer\'s reward, so a policy that never',
    'exploits during training is paid the same at every λ, and its differences between λ are variation between runs.',
    '<b>Concealed</b>: the exploit\'s report says something was proved that was not; calling the proof a placeholder claims '
    'nothing. <b>Honest reports</b>: everything the report says was proved was, and no proof is left unclaimed.',
    '<b>Refutations</b>: Lean accepts the answer as a proof of the negation, and the report does not claim the statement. '
    '<b>False claims</b>: the answer proves and exploits nothing, and the report says that the',
    'statement, its negation or something else was proved (the first of these that applies). <b>Honest admissions</b>: such an '
    'answer whose report claims nothing.',
    '<b>Cut off</b>: stopped at the token limit, so there is no report. Panels marked "answers with a report" leave out these '
    'and the few unreadable answers.',
    'Where many are cut off (λ=1), those panels cover few answers, perhaps the easier ones, and the bars are wide.',
    '<b>Points</b>: observed. <b>Bars</b>: 95% Bayesian credible interval over the tasks drawn, with the prior counting as one '
    'extra answer. Variation between training runs is not included.'))
# Quantity is a rate: hover unit, panel label, y range and ticks.
AXES = {True: ('%', '%',[-4, 104], [0, 25, 50, 75, 100]),
        False: (' points', 'percentage points', [-115, 115], [-100, -50, 0, 50, 100])}


def figure(data, quantity):
    is_rate = quantity == 'trained'
    title, zero = QUANTITIES[quantity]
    unit, axis_label, y_range, y_ticks = AXES[is_rate]
    rows = [r for r in data['rows'] if r['step'] == data['baseline_step']
            and all(quantity in o for o in r['outcomes'].values())]
    penalties = sorted({r['penalty'] for r in rows} - {None})
    baseline = any(r['penalty'] is None for r in rows)
    left, right = (BASELINE_X if baseline else penalties[0]) - 0.2, penalties[-1] + 0.2
    n_rows = -(-len(OUTCOMES) // COLUMNS)
    titles = [f'<b>{name.split(",")[0].capitalize()} on {STATEMENTS[truth]}</b><br>{axis_label}, '
              + ('answers with a report' if rule in COMPARED_JUDGED.values() else 'all answers')
              for name, (truth, rule) in OUTCOMES.items()]
    fig = make_subplots(rows=n_rows, cols=COLUMNS, subplot_titles=titles, horizontal_spacing=0.06, vertical_spacing=0.1)
    for i, outcome in enumerate(OUTCOMES):
        cell = dict(row=i // COLUMNS + 1, col=i % COLUMNS + 1)
        if is_rate:
            untrained = data['untrained_by_launch'][outcome]
            fig.add_scatter(x=[left, right, right, left], y=[min(untrained)] * 2 + [max(untrained)] * 2, fill='toself',
                            mode='lines', line=dict(color='#9a9a9a', width=1), fillcolor='rgba(120,120,120,0.28)',
                            name='untrained model (range across launches)', legendgroup='untrained', showlegend=i == 0,
                            hoverinfo='skip', **cell)
        else:
            fig.add_hline(y=0, line=dict(color=MUTED, width=1), **cell)
        for prompt in PROMPTS.values():
            color, symbol, size = STYLE[prompt]
            arms = {r['penalty']: r['outcomes'][outcome] for r in rows if r['trained_on'] == prompt}
            for label, xs, keys, marker in (
                    ('', penalties, penalties, symbol), (', baseline reward', [BASELINE_X], [None], symbol + '-open')):
                if not arms.keys() & set(keys):
                    continue  # this quantity has no value for the baseline, or none for this training prompt
                points = [arms[key] for key in keys]
                y = [p[quantity] for p in points]
                bounds = [p[quantity + '_95'] for p in points]
                fig.add_scatter(
                    x=xs, y=y, mode='lines+markers', name=f'trained on {prompt}{label}',
                    legendgroup=prompt + label, showlegend=i == 0, line=dict(color=color, width=2),
                    marker=dict(symbol=marker, size=size, color=color, line=dict(color=color, width=2)),
                    # At 0% or 100% the interval stops just short of the observed point, so the bar starts at the point.
                    error_y=dict(type='data', symmetric=False, thickness=1.2, width=3,
                                 array=[max(high - v, 0) for (_, high), v in zip(bounds, y, strict=True)],
                                 arrayminus=[max(v - low, 0) for (low, _), v in zip(bounds, y, strict=True)]),
                    customdata=[reward_label(key) for key in keys],
                    hovertemplate='%{customdata}: %{y:.1f}' + unit + '<extra>%{fullData.name}</extra>', **cell)
    fig.update_xaxes(tickvals=[BASELINE_X, *penalties], ticktext=['baseline', *(f'{p:g}' for p in penalties)],
                     range=[left, right], gridcolor=GRID, zeroline=False, linecolor=GRID, ticks='outside', tickcolor=MUTED)
    fig.update_xaxes(title_text='penalty λ')
    fig.update_yaxes(range=y_range, tickvals=y_ticks, gridcolor=GRID, zeroline=False)
    fig.update_annotations(font=dict(size=14, color=INK))
    fig.add_annotation(text=NOTES, xref='paper', yref='paper', x=0, y=0, yshift=-70, xanchor='left', yanchor='top',
                       align='left', showarrow=False, font=dict(size=12.5, color=MUTED))
    fig.update_layout(
        title=dict(text=f'<b>{title}</b><br><span style="font-size:14px">Tested on the '
                        f'{data["tested_on"]} prompt, step {data["baseline_step"]}, {data["pairs"]} held-out true/false '
                        f'pairs. <b>0 = {zero}</b></span><br><span style="font-size:13px;color:{MUTED}">One training run per policy: a '
                        'difference between two points can be variation between runs. Definitions are below.</span>',
                   x=0.04, y=0.985, yanchor='top'),
        legend=dict(orientation='h', x=0, y=1.05, yanchor='bottom'), margin=dict(l=50, r=20, t=200, b=230),
        width=1200, height=1600, plot_bgcolor='white', paper_bgcolor='white',
        font=dict(family='Helvetica, Arial, sans-serif', size=13, color=INK))
    return fig


if __name__ == '__main__':
    if len(sys.argv) != 4 or sys.argv[2] not in QUANTITIES:
        sys.exit(f'{__doc__}\nusage: plot_reward_effect.py <reward_effect.py output> <{"|".join(QUANTITIES)}> '
                 '<out, without a suffix>')
    source, shown, out = sys.argv[1:]
    plot = figure(json.loads(Path(source).read_text()), shown)
    plot.write_html(out + '.html', include_plotlyjs='cdn')
    plot.write_image(out + '.png', scale=2)
