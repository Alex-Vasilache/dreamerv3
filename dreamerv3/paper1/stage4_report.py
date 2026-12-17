"""Text summary of stages 4, 4b and 4c. python stage4_report.py"""
import json
import os

P = '/work/DoyaU/vasilache/work/paper1/'


def load(f):
  return json.load(open(P + f)) if os.path.exists(P + f) else None


for e in ('pinpad', 'cartpole', 'crafter', 'breakout'):
  old, new = load(f'stage4/stage4_{e}_s0.json'), load(
      f'stage4c/stage4c_{e}_s0.json')
  b = load(f'stage4b/stage4b_{e}_s0.json')
  cal = lambda r: '%.3f %.2f %6.2f %s' % (
      r['raw']['coverage'], r['raw']['ratio'], r['raw']['nll'],
      'ok ' if r['pass'] else 'BAD')
  cols = dict(frozen=old and old['L'], unseen=new and new['L'],
              **((b or {}).get('calibration') or {}))
  cols = {k: v for k, v in cols.items() if v}
  if cols:
    print(f'== {e}: coverage, error ratio, nll',
          'unseen steps %s' % new['steps'] if new else '')
    print('   L ', ' | '.join(f'{k:>22}' for k in cols), '| const nll')
    for L in next(iter(cols.values())):
      print(f'{L:>4} ', ' | '.join(f'{cal(v[L]):>22}' for v in cols.values()),
            '| %.2f' % next(iter(cols.values()))[L]['const']['nll'])
  if b:
    for L, r in (b.get('L') or b['before']).items():
      print(e, L, {k: [round(x, 2) for x in v] for k, v in r['ratio'].items()
                   if int(L) in (1, 4, 8, 12, 32, 128)})
