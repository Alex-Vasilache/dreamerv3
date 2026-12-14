"""Return curves + normalized scores for arms that are still running (matched steps).

Finished-run comparisons (compare_late.py, make_arm_curves.py) score the 3-4M
window. While some arms are mid-run that would compare different stages of
training, so here every arm is scored over the SAME window per task: the 0.5M
env steps ending at the step the least-advanced arm with data has reached on
that task (capped at 4M). An arm with no data at that step is left out of the
task. Scores are normalized by the maximum achievable return (DMC 1000; pin pad
411 / 352 / 292, shortest-path policy), averaged over its seeds, then over tasks.
The legend gives each arm's overall normalized score and its change relative to
OG on the same tasks and windows.

  /work/DoyaU/vasilache/work/plotenv/bin/python tools/collapse_study/compare_matched.py [set]
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_late import TASKS, runs, scores, binned, style, OUT, XMAX, BW, perm_p, B, FULL  # noqa: E402
from figs import figdir  # noqa: E402

MAXRET = {'pinpad_four': 411, 'pinpad_five': 352, 'pinpad_six': 292,
          'dmc_cartpole_swingup': 1000, 'dmc_cheetah_run': 1000, 'dmc_hopper_hop': 1000}
WINDOW = 5e5
MIN_REACH = 1e6
SETS = {
    'base3': [
        ('og', 'Director (OG)', '#E69F00', 'e12[3-8]?_{t}_director-director_og-pubmatch_s*'),
        ('dv3', 'DreamerV3 (flat)', '#000000', 'e12[3-8]?_{t}_dreamerv3-pubmatch_s*'),
        ('ent', 'OG + fixed worker entropy', '#0072B2',
         'e1[89][089]?_{t}_director-director_og-wkr_ent_fixed-pubmatch_s*'),
    ],
    'ucbimag': [
        ('og', 'Director (OG)', '#E69F00', 'e12[3-8]?_{t}_director-director_og-pubmatch_s*'),
        ('som', 'OG + SOM', '#CC79A7', 'e1[34]??_{t}_director-director_og-goal_som_line-pubmatch_s*'),
        ('env', 'OG + SOM + UCB (env)', '#000000', 'e14[3-5]?_{t}_director-director_og-goal_som_line-mgr_ucb-pubmatch_s*'),
        ('A', 'OG + SOM + UCB imag A', '#0072B2', 'e18[2-4]?_{t}_director-director_og-goal_som_line-ucb_imag_a-ucb_imag_c3-pubmatch_s*'),
        ('B', 'OG + SOM + UCB imag B', '#56B4E9', 'e18[5-7]?_{t}_director-director_og-goal_som_line-ucb_imag_b-ucb_imag_c3-pubmatch_s*'),
    ],
    'wkrv3': [
        ('og', 'Director (OG)', '#E69F00', 'e12[3-8]?_{t}_director-director_og-pubmatch_s*'),
        ('dv3', 'DreamerV3 (flat)', '#000000', 'e12[3-8]?_{t}_dreamerv3-pubmatch_s*'),
        ('ent', 'OG + fixed worker entropy', '#999999',
         'e1[89][089]?_{t}_director-director_og-wkr_ent_fixed-pubmatch_s*'),
        ('R', '+ worker v3 return norm (R)', '#0072B2',
         'e19[1-6]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3_retnorm-pubmatch_s*'),
        ('V', '+ worker v3, all (V)', '#009E73',
         'e19[1-6]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-pubmatch_s*'),
    ],
    'ogv': [
        ('og', 'Director (OG)', '#E69F00', 'e12[3-8]?_{t}_director-director_og-pubmatch_s*'),
        ('dv3', 'DreamerV3 (flat)', '#000000', 'e12[3-8]?_{t}_dreamerv3-pubmatch_s*'),
        ('ent', 'OG + fixed worker entropy', '#999999',
         'e1[89][089]?_{t}_director-director_og-wkr_ent_fixed-pubmatch_s*'),
        ('V', 'V = OG + fixed ent. + worker v3', '#009E73',
         'e19[1-6]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-pubmatch_s*'),
    ],
    'ogdv3v': [   # meeting 11-10: Director vs flat DreamerV3 vs the V base
        ('og', 'Director (OG)', '#E69F00', 'e12[3-8]?_{t}_director-director_og-pubmatch_s*'),
        ('dv3', 'DreamerV3 (flat)', '#000000', 'e12[3-8]?_{t}_dreamerv3-pubmatch_s*'),
        ('V', 'V = OG + fixed worker ent. + worker v3', '#009E73',
         'e19[1-6]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-pubmatch_s*'),
    ],
    'family': [   # 11-10: the whole line OG -> V -> US-SOM -> TCE variants, 5 seeds each (s0-s4)
        ('og', 'Director (OG)', '#E69F00', 'e12[3-8]?_{t}_director-director_og-pubmatch_s*'),
        ('V', 'V = OG + fixed wkr ent. + wkr v3', '#56B4E9', 'e19[1-6]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-pubmatch_s*'),
        ('even', 'V + US-SOM', '#000000', 'e20[0-5]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-pubmatch_s*'),
        ('ft', '+ TCE, codebook start', '#0072B2', 'e62[0-2]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-fromto_dir-pubmatch_s*'),
        ('hash', '+ TCE sqrt, 1x16 hash', '#009E73',
         'e95[0-2]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-fromto_dir-tce_hash-pubmatch_s*'),
        ('kl10f', '+ TCE-KL c=10 + floor', '#D55E00',
         'h0???_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-fromto_dir-tce_kl-tce_kl_c10-tce_kl_floor-pubmatch_s[0-4]_*'),
    ],
    'ogustce': [   # 11-10 meeting: OG vs V + US-SOM vs V + US-SOM + TCE sqrt (1x16 hash), 5 seeds
        ('og', 'Director (OG)', '#E69F00', 'e12[3-8]?_{t}_director-director_og-pubmatch_s*'),
        ('even', 'V + US-SOM', '#000000', 'e20[0-5]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-pubmatch_s*'),
        ('hash', 'V + US-SOM + TCE sqrt (1x16 hash)', '#009E73',
         'e95[0-2]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-fromto_dir-tce_hash-pubmatch_s*'),
    ],
    'ogustce_all': [   # same as ogustce, plus every FINISHED extra seed (array 4807344, h-series)
        ('og', 'Director (OG)', '#E69F00', 'e12[3-8]?_{t}_director-director_og-pubmatch_s*'),
        ('V', 'V = OG + fixed wkr ent. + wkr v3', '#56B4E9', 'e19[1-6]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-pubmatch_s*'),
        ('even', 'V + US-SOM', '#000000', '[eh]????_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-pubmatch_s*'),
        ('hash', 'V + US-SOM + TCE sqrt', '#009E73',
         '[eh]????_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-fromto_dir-tce_hash-pubmatch_s*'),
    ],
    'tcecrit': [   # 11-11: TCE as reward + own critic on V (h0314-h0343) vs V, OG, and TCE sqrt (direct, on US-SOM)
        ('og', 'Director (OG)', '#E69F00', 'e12[3-8]?_{t}_director-director_og-pubmatch_s*'),
        ('V', 'V', '#56B4E9', 'e19[1-6]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-pubmatch_s*'),
        ('hash', 'V + US-SOM + TCE sqrt (direct)', '#009E73',
         'e95[0-2]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-fromto_dir-tce_hash-pubmatch_s*'),
        ('crit', 'V + TCE critic', '#0072B2',
         'h0[3][1-4]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-fromto_dir-tce_hash-tce_critic-pubmatch_s*'),
    ],
    'goalhold': [   # 11-21: goal-hold panel array A (4831340) vs V; V = e19xx at old worker lr 4e-5
        ('og', 'Director (OG)', '#E69F00', 'e12[3-8]?_{t}_director-director_og-pubmatch_s*'),
        ('V', 'V (fixed 8-step goals)', '#000000', 'e19[1-6]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-pubmatch_s*'),
        ('c8', 'V + hold: reach 0.8, cap 8', '#0072B2', 'h0[4-6]??_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_hold_reach-goal_hold_cap8-goal_hold_realsw-pubmatch_s*'),
        ('d32', 'V + hold: worker done, cap 32', '#009E73', 'h0[4-6]??_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_hold_reach-goal_hold_done-goal_hold_realsw-pubmatch_s*'),
        ('d8', 'V + hold: worker done, cap 8', '#CC79A7', 'h06[0-3]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_hold_reach-goal_hold_done-goal_hold_cap8-goal_hold_realsw-pubmatch_s*'),
        ('dv3', 'DreamerV3 (flat)', '#999999', 'e12[3-8]?_{t}_dreamerv3-pubmatch_s*'),
    ],
    'goalsur': [   # 11-24: surprise array C (4831342) on top of done cap 8
        ('og', 'Director (OG)', '#E69F00', 'e12[3-8]?_{t}_director-director_og-pubmatch_s*'),
        ('V', 'V (fixed 8-step goals)', '#000000', 'e19[1-6]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-pubmatch_s*'),
        ('d8', 'V + hold: worker done, cap 8', '#CC79A7', 'h06[0-3]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_hold_reach-goal_hold_done-goal_hold_cap8-goal_hold_realsw-pubmatch_s*'),
        ('sur', 'done cap 8 + surprise', '#0072B2', 'h06[3-6]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_hold_reach-goal_hold_done-goal_hold_cap8-goal_hold_realsw-mgr_surprise-mgr_surprise_k2-pubmatch_s*'),
        ('dv3', 'DreamerV3 (flat)', '#999999', 'e12[3-8]?_{t}_dreamerv3-pubmatch_s*'),
    ],
    'ussom': [   # 11-25: array D (4831343) US-SOM on top of done cap 8 + surprise
        ('og', 'Director (OG)', '#E69F00', 'e12[3-8]?_{t}_director-director_og-pubmatch_s*'),
        ('V', 'V (fixed 8-step goals)', '#000000', 'e19[1-6]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-pubmatch_s*'),
        ('sur', 'done cap 8 + surprise', '#0072B2', 'h06[3-6]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_hold_reach-goal_hold_done-goal_hold_cap8-goal_hold_realsw-mgr_surprise-mgr_surprise_k2-pubmatch_s*'),
        ('us', 'done cap 8 + surprise + US-SOM', '#009E73', 'h0[68]??_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-goal_hold_reach-goal_hold_done-goal_hold_cap8-goal_hold_realsw-mgr_surprise-mgr_surprise_k2-pubmatch_s*'),
        ('dv3', 'DreamerV3 (flat)', '#999999', 'e12[3-8]?_{t}_dreamerv3-pubmatch_s*'),
        ('usn', 'done cap 8 + US-SOM (no surprise)', '#56B4E9', 'h0[78]??_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-goal_hold_reach-goal_hold_done-goal_hold_cap8-goal_hold_realsw-pubmatch_s*'),
    ],
    'td': [   # 12-11: b40 (4865534) recipe + TD replay priority vs the recipe; pin pad six from b39 (4858359); b41 cartpole rerun of the recipe
        ('rec', 'our agent', '#0072B2', 'h0[78]??_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-goal_hold_reach-goal_hold_done-goal_hold_cap8-goal_hold_realsw-pubmatch_s*|h11[5-9]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-goal_hold_reach-goal_hold_done-goal_hold_cap8-goal_hold_realsw-pubmatch_s*'),
        ('td', 'our agent + TD replay priority', '#D55E00', 'h1[12]??_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-goal_hold_reach-goal_hold_done-goal_hold_cap8-goal_hold_realsw-pubmatch-replay_mgrtd_s*'),
        ('tdis', 'our agent + TD priority + importance weights', '#009E73', 'h12[2-7]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-goal_hold_reach-goal_hold_done-goal_hold_cap8-goal_hold_realsw-pubmatch-replay_mgrtd-replay_is06_s*'),
        # ('ctl', 'our agent, rerun on current code', '#009E73', 'h12[12]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-goal_hold_reach-goal_hold_done-goal_hold_cap8-goal_hold_realsw-pubmatch_s*'),
    ],
    'dv3m': [   # 11-30: array 4841620, DreamerV3 with our lr/horizon (dv3_lrh) vs the recipe
        ('og', 'Director (OG)', '#E69F00', 'e12[3-8]?_{t}_director-director_og-pubmatch_s*'),
        ('dv3', 'DreamerV3 (flat)', '#999999', 'e12[3-8]?_{t}_dreamerv3-pubmatch_s*'),
        ('usn', 'done cap 8 + US-SOM', '#56B4E9', 'h0[78]??_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-goal_hold_reach-goal_hold_done-goal_hold_cap8-goal_hold_realsw-pubmatch_s*'),
        ('dv3m', 'DreamerV3 (matched lr/horizon)', '#D55E00', 'h08[1-4]?_{t}_dreamerv3-pubmatch-dv3_lrh_s*'),
    ],
    'h800': [   # 11-27: array 4841664, done cap 8 with manager horizon 800 (per-step discount scaled so an 8-step hold = 0.99)
        ('og', 'Director (OG)', '#E69F00', 'e12[3-8]?_{t}_director-director_og-pubmatch_s*'),
        ('d8', 'done cap 8', '#CC79A7', 'h06[0-3]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_hold_reach-goal_hold_done-goal_hold_cap8-goal_hold_realsw-pubmatch_s*'),
        ('h8', 'done cap 8 + manager horizon 800', '#0072B2', 'h08[4-7]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_hold_reach-goal_hold_done-goal_hold_cap8-goal_hold_realsw-mgr_h800-pubmatch_s*'),
        ('dv3', 'DreamerV3 (flat)', '#999999', 'e12[3-8]?_{t}_dreamerv3-pubmatch_s*'),
    ],
    'hits': [   # 11-25: array 4837438 HiTS timed goals on V
        ('og', 'Director (OG)', '#E69F00', 'e12[3-8]?_{t}_director-director_og-pubmatch_s*'),
        ('V', 'V (fixed 8-step goals)', '#000000', 'e19[1-6]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-pubmatch_s*'),
        ('d8', 'V + hold: worker done, cap 8', '#CC79A7', 'h06[0-3]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_hold_reach-goal_hold_done-goal_hold_cap8-goal_hold_realsw-pubmatch_s*'),
        ('hits', 'timed goals, graded (HiTS-cos)', '#D55E00', 'h07[6-9]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3*goal_hits-goal_hits_cos-goal_hold_realsw-pubmatch_s*'),
        ('dv3', 'DreamerV3 (flat)', '#999999', 'e12[3-8]?_{t}_dreamerv3-pubmatch_s*'),
    ],
    'ogdv3': [   # meeting 11-10: the starting point
        ('og', 'Director (OG)', '#E69F00', 'e12[3-8]?_{t}_director-director_og-pubmatch_s*'),
        ('dv3', 'DreamerV3 (flat)', '#000000', 'e12[3-8]?_{t}_dreamerv3-pubmatch_s*'),
    ],
    'wkrstory': [   # meeting 11-10: OG -> fixed worker entropy -> R -> V, flat DreamerV3 for reference
        ('og', 'Director (OG)', '#E69F00', 'e12[3-8]?_{t}_director-director_og-pubmatch_s*'),
        ('ent', 'OG + fixed worker entropy', '#0072B2', 'e1[89][089]?_{t}_director-director_og-wkr_ent_fixed-pubmatch_s*'),
        ('R', '+ v3 return norm (R)', '#009E73', 'e19[1-6]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3_retnorm-pubmatch_s*'),
        ('V', '+ all worker v3 settings (V)', '#56B4E9', 'e19[1-6]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-pubmatch_s*'),
        ('dv3', 'DreamerV3 (flat)', '#000000', 'e12[3-8]?_{t}_dreamerv3-pubmatch_s*'),
    ],
    'ucbkde': [
        ('og', 'Director (OG)', '#E69F00', 'e12[3-8]?_{t}_director-director_og-pubmatch_s*'),
        ('V', 'V (OG + fixed ent. + worker v3)', '#000000',
         'e19[1-6]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-pubmatch_s*'),
        ('som', 'V + SOM', '#D55E00',
         'e20[0-5]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-pubmatch_s*'),
        ('kde', 'V + SOM + UCB-B full res.', '#0072B2',
         'e26[3-5]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-ucb_imag_kde-pubmatch_s*'),
    ],
    'ucbtab': [
        ('og', 'Director (OG)', '#E69F00', 'e12[3-8]?_{t}_director-director_og-pubmatch_s*'),
        ('som', 'V + SOM', '#D55E00',
         'e20[0-5]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-pubmatch_s*'),
        ('even', 'V + US-SOM', '#009E73',
         'e20[0-5]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-pubmatch_s*'),
        ('tab', 'V + US-SOM + UCB-B table', '#0072B2',
         'e28[0-2]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-ucb_imag_btab-pubmatch_s*'),
    ],
    'fromto': [
        ('og', 'Director (OG)', '#E69F00', 'e12[3-8]?_{t}_director-director_og-pubmatch_s*'),
        ('som', 'V + SOM', '#D55E00',
         'e20[0-5]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-pubmatch_s*'),
        ('even', 'V + US-SOM', '#009E73',
         'e20[0-5]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-pubmatch_s*'),
        ('ft', 'V + US-SOM + TCE', '#0072B2',
         'e62[0-2]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-fromto_dir-pubmatch_s*'),
    ],
    'tceanneal': [
        ('og', 'Director (OG)', '#E69F00', 'e12[3-8]?_{t}_director-director_og-pubmatch_s*'),
        ('even', 'V + US-SOM', '#009E73',
         'e20[0-5]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-pubmatch_s*'),
        ('ft', 'V + US-SOM + TCE', '#0072B2',
         'e62[0-2]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-fromto_dir-pubmatch_s*'),
        ('fta', 'V + US-SOM + TCE-anneal', '#CC79A7',
         'e70[0-2]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-fromto_dir-fromto_anneal-pubmatch_s*'),
    ],
    'tcegrow': [
        ('og', 'Director (OG)', '#E69F00', 'e12[3-8]?_{t}_director-director_og-pubmatch_s*'),
        ('even', 'V + US-SOM', '#009E73',
         'e20[0-5]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-pubmatch_s*'),
        ('ft', 'V + US-SOM + TCE', '#0072B2',
         'e62[0-2]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-fromto_dir-pubmatch_s*'),
        ('ftg', 'V + US-SOM + TCE-grow', '#CC79A7',
         'e80[0-2]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-fromto_dir-tce_grow-pubmatch_s*'),
    ],
    'somtce': [
        ('og', 'Director (OG)', '#E69F00', 'e12[3-8]?_{t}_director-director_og-pubmatch_s*'),
        ('som', 'V + SOM', '#D55E00',
         'e20[0-5]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-pubmatch_s*'),
        ('ft', 'V + US-SOM + TCE', '#0072B2',
         'e62[0-2]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-fromto_dir-pubmatch_s*'),
        ('fts', 'V + SOM + TCE', '#CC79A7',
         'e86[0-2]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-fromto_dir-pubmatch_s*'),
    ],
    'hash16': [
        ('og', 'Director (OG)', '#E69F00', 'e12[3-8]?_{t}_director-director_og-pubmatch_s*'),
        ('even', 'V + US-SOM', '#009E73',
         'e20[0-5]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-pubmatch_s*'),
        ('ft', 'V + US-SOM + TCE (codebook start)', '#0072B2',
         'e62[0-2]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-fromto_dir-pubmatch_s*'),
        ('hash', 'V + US-SOM + TCE (1x16-bit WM hash start)', '#CC79A7',
         'e95[0-2]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-fromto_dir-tce_hash-pubmatch_s*'),
    ],
    'hash4e': [
        ('og', 'Director (OG)', '#E69F00', 'e12[3-8]?_{t}_director-director_og-pubmatch_s*'),
        ('ft', 'TCE (codebook start)', '#0072B2',
         'e62[0-2]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-fromto_dir-pubmatch_s*'),
        ('hash', 'TCE, 1x16 hash', '#009E73',
         'e95[0-2]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-fromto_dir-tce_hash-pubmatch_s*'),
        ('h4e', 'TCE, 4x12 hash, smoothed w (US-SOM)', '#CC79A7',
         'h00[0-3]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-fromto_dir-tce_hash4e-pubmatch_s*'),
        ('h4es', 'TCE, 4x12 hash, smoothed w (plain SOM)', '#D55E00',
         'h00[3-7]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-fromto_dir-tce_hash4e-pubmatch_s*'),
    ],
    'weekend': [
        ('og', 'Director (OG)', '#E69F00', 'e12[3-8]?_{t}_director-director_og-pubmatch_s*'),
        ('ft', 'V + US-SOM + TCE', '#0072B2',
         'e62[0-2]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-fromto_dir-pubmatch_s*'),
        ('hash', 'TCE, world-model hash start', '#009E73',
         'e95[0-2]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-fromto_dir-tce_hash-pubmatch_s*'),
        ('hash4', 'TCE, 4x12-bit hash, w=2', '#CC79A7',
         'e1[09]0[0-3]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-fromto_dir-tce_hash4-pubmatch_s*'),
        ('hash4a', 'TCE, 4x12-bit hash, adaptive w', '#000000',
         'e191[0-3]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-fromto_dir-tce_hash4a-pubmatch_s*'),
        ('noexpl', 'TCE w=2, Director expl reward off', '#D55E00',
         'e96[3-5]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-fromto_dir-no_gae_expl-tce_wfix2-pubmatch_s*'),
    ],
    'final4x12': [
        ('og', 'Director (OG)', '#E69F00', 'e12[3-8]?_{t}_director-director_og-pubmatch_s*'),
        ('even', 'V + US-SOM (no TCE)', '#000000',
         'e20[0-5]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-pubmatch_s*'),
        ('hash', 'TCE, 1x16 hash, adaptive w', '#009E73',
         'e95[0-2]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-fromto_dir-tce_hash-pubmatch_s*'),
        ('hash4a', 'TCE, 4x12 hash, adaptive w', '#56B4E9',
         'e191[0-2]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-fromto_dir-tce_hash4a-pubmatch_s*'),
        ('h4e', 'TCE, 4x12 hash, smoothed w (US-SOM)', '#CC79A7',
         'h00[0-3]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-fromto_dir-tce_hash4e-pubmatch_s*'),
        ('h4es', 'TCE, 4x12 hash, smoothed w (plain SOM)', '#D55E00',
         'h00[3-7]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-fromto_dir-tce_hash4e-pubmatch_s*'),
    ],
    'tcekl': [
        ('og', 'Director (OG)', '#E69F00', 'e12[3-8]?_{t}_director-director_og-pubmatch_s*'),
        ('even', 'V + US-SOM (no TCE)', '#000000',
         'e20[0-5]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-pubmatch_s*'),
        ('hash', 'TCE sqrt bonus, adaptive w (1x16)', '#009E73',
         'e95[0-2]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-fromto_dir-tce_hash-pubmatch_s*'),
        ('kl10', 'TCE-KL c=10', '#0072B2',
         'h01??_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-fromto_dir-tce_kl-tce_kl_c10-pubmatch_s*'),
        ('kl10x4', 'TCE-KL c=10, 4x12 hash', '#56B4E9',
         'h0[12]??_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-fromto_dir-tce_kl4-tce_kl_c10-pubmatch_s*'),
        ('kl10f', 'TCE-KL c=10, alpha floor 0.04', '#D55E00',
         'h02??_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-fromto_dir-tce_kl-tce_kl_c10-tce_kl_floor-pubmatch_s[0-4]_*'),
    ],
    'someven': [
        ('og', 'Director (OG)', '#E69F00', 'e12[3-8]?_{t}_director-director_og-pubmatch_s*'),
        ('V', 'V (OG + fixed ent. + worker v3)', '#000000',
         'e19[1-6]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-pubmatch_s*'),
        ('som', 'V + SOM', '#D55E00',
         'e20[0-5]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-pubmatch_s*'),
        ('even', 'V + US-SOM', '#0072B2',
         'e20[0-5]?_{t}_director-director_og-wkr_ent_fixed-wkr_v3-goal_som_line-goal_even-pubmatch_s*'),
    ],
}


def window_mean(a, lo, hi):
  m = (a[:, 0] >= lo) & (a[:, 0] < hi)
  return a[m, 1].mean() if m.sum() > 3 else np.nan


# Line style as a second cue besides colour (reference arms).
STYLE = {('td', 'og'): ':', ('td', 'dv3'): '--', ('td', 'ctl'): '-.', ('dv3m', 'dv3'): '--', ('dv3m', 'og'): ':', ('h800', 'dv3'): '--', ('h800', 'og'): ':', ('ussom', 'dv3'): '--', ('ussom', 'og'): ':', ('hits', 'dv3'): '--', ('hits', 'og'): ':', ('goalhold', 'dv3'): '--', ('goalsur', 'dv3'): '--', ('goalsur', 'og'): ':', ('goalhold', 'og'): ':', ('wkrstory', 'dv3'): '--', ('wkrstory', 'R'): '-.', ('family', 'og'): ':', ('family', 'V'): '-', ('family', 'even'): '-.', ('family', 'ft'): (0, (8, 3)), ('family', 'hash'): '--', ('family', 'kl10f'): (0, (6, 2, 1, 2, 1, 2)), ('someven', 'V'): '--', ('someven', 'og'): ':', ('ucbkde', 'V'): '--', ('ucbkde', 'og'): ':', ('ucbtab', 'og'): ':', ('fromto', 'og'): ':', ('tceanneal', 'og'): ':', ('tceanneal', 'fta'): '-.', ('tcegrow', 'og'): ':', ('tcegrow', 'ftg'): '-.', ('somtce', 'og'): ':', ('somtce', 'som'): '--', ('somtce', 'fts'): '-.', ('weekend', 'og'): ':', ('weekend', 'hash'): '-.', ('weekend', 'noexpl'): '--', ('hash4e', 'og'): ':', ('hash4e', 'hash'): '--', ('hash4e', 'h4es'): '-.', ('hash16', 'og'): ':', ('hash16', 'even'): '--', ('hash16', 'hash'): '-.', ('weekend', 'hash4'): (0, (5, 1, 1, 1)), ('final4x12', 'og'): ':', ('final4x12', 'hash'): '--', ('final4x12', 'h4es'): '-.', ('tcekl', 'og'): ':', ('tcekl', 'even'): '-.', ('tcekl', 'kl10x4'): (0, (8, 3)), ('tcekl', 'kl10f'): (0, (6, 2, 1, 2, 1, 2)), ('final4x12', 'even'): (0, (1, 1)), ('tcekl', 'hash'): '--', ('tcekl', 'kl1'): '-.'}
# Colour-blind check per figure (deuteranopia, OKLab x100): OG/US-SOM/TCE and OG/DV3/V
# min pair 19.7 -> solid lines + markers; 'family' (6 arms, min 11.0) keeps dash patterns.
MARKERS = {('td', 'rec'): 'o', ('td', 'td'): 's', ('td', 'tdis'): '^', ('ogdv3', 'og'): 'o', ('ogdv3', 'dv3'): 's', ('wkrstory', 'og'): 'o', ('wkrstory', 'ent'): 's', ('wkrstory', 'R'): '^', ('wkrstory', 'V'): 'D',
           ('ogustce_all', 'V'): 'D', ('ogustce_all', 'og'): 'o', ('ogustce_all', 'even'): 's', ('ogustce_all', 'hash'): '^',
           ('ogustce', 'og'): 'o', ('ogustce', 'even'): 's', ('ogustce', 'hash'): '^',
           ('tcecrit', 'og'): 'o', ('tcecrit', 'V'): 'D', ('tcecrit', 'hash'): '^', ('tcecrit', 'crit'): 's',
           ('ogdv3v', 'og'): 'o', ('ogdv3v', 'dv3'): 's', ('ogdv3v', 'V'): '^'}
FINISHED_ONLY = {'ogustce_all', 'goalhold', 'goalsur'}
REF = {'td': 'rec', 'dv3m': 'usn', 'h800': 'd8', 'goalhold': 'V', 'goalsur': 'd8', 'ussom': 'sur', 'hits': 'd8'}   # baseline for p and % change (default OG)
LATE = {'goalhold': 1e6, 'goalsur': 1e6, 'ogdv3': 1e6, 'wkrstory': 1e6, 'ogustce_all': 1e6, 'ogustce': 1e6, 'family': 1e6, 'ogdv3v': 1e6, 'final4x12': 1e6, 'base3': 1e6, 'someven': 1e6, 'ogv': 1e6}   # window length for sets whose runs are all finished


def main(which):
  arms = SETS[which]
  ref = REF.get(which, 'og'); refname = {'V': 'V', 'rec': 'our agent', 'd8': 'done cap 8', 'sur': 'done cap 8 + surprise'}.get(ref, 'OG')
  window = LATE.get(which, WINDOW)
  paths = {(k, t): sorted(set(sum((runs(q) for q in p.format(t=t).split('|')), []))) for k, _, _, p in arms for t, _, _ in TASKS}
  data = {key: [scores(d) for d in v] for key, v in paths.items()}
  # A stopped arm (every run archived in the bucket, none reached 4M) is drawn but does
  # not set the shared window; otherwise one cancelled arm drags every arm back to its last step.
  stopped = {key for key, v in paths.items()
             if v and all(d.startswith(B) for d in v) and max(len(a) and a[:, 0].max() for a in data[key]) < FULL}
  data = {key: [a for a in v if len(a)] for key, v in data.items()}
  if which in FINISHED_ONLY:   # pooled extra seeds: only runs that reached 4M, so curves and table use the same seeds
    data = {key: [a for a in v if a[:, 0].max() >= FULL] for key, v in data.items()}
  fig, axes = plt.subplots(2, 3, figsize=(13, 8.2))
  x = (np.arange(0, XMAX, BW) + BW / 2) / 1e6
  norm = {k: {} for k, *_ in arms}          # arm -> task -> list of normalized seed scores
  rows = []
  for ax, (task, title, _) in zip(axes.ravel(), TASKS):
    # An arm counts on a task once its most advanced run passes MIN_REACH;
    # earlier than that it would drag the shared window back to the first steps.
    reach = {k: min(max(a[:, 0].max() for a in data[k, task]), XMAX) for k, *_ in arms if data[k, task]}
    counted = {k for k, r in reach.items() if r >= MIN_REACH and (k, task) not in stopped}
    hi = min(reach[k] for k in counted); lo = hi - window
    cells = []
    for key, label, color, _ in arms:
      seeds = data[key, task]
      if seeds:
        st = np.stack([binned(a) for a in seeds])
        with np.errstate(all='ignore'):
          n_ok = (~np.isnan(st)).sum(0)
          m = np.where(n_ok >= 1, np.nanmean(st, 0), np.nan)
          sd = np.where(n_ok >= 2, np.nanstd(st, 0, ddof=1), np.nan)
        ax.fill_between(x, m - sd, m + sd, color=color, lw=0, alpha=0.13)
        ls = STYLE.get((which, key), '-')
        mk = MARKERS.get((which, key))
        ax.plot(x, m, color=color, lw=2.4, ls=ls, label=label,
                **({} if mk is None else dict(marker=mk, markevery=5, ms=7, mec='white', mew=0.8)))
      w = [window_mean(a, lo, hi) for a in seeds] if key in counted else []
      w = [v for v in w if not np.isnan(v)]
      if w:
        norm[key][task] = [v / MAXRET[task] for v in w]
        p = '' if key == ref or len(w) < 2 or task not in norm[ref] else f', p={perm_p(norm[ref][task], norm[key][task]):.2f}'
        cells.append(f'{np.mean(w):.0f} ± {np.std(w, ddof=1) if len(w) > 1 else 0:.0f} (n={len(w)}{p})')
      else:
        cells.append('-')
    ax.axvspan(lo / 1e6, hi / 1e6, color='#d5d5d2', alpha=0.35, lw=0)
    ax.set_xlim(0, 4); ax.set_ylim(bottom=0)
    style(ax, title)
    rows.append(f'| {title} | {lo / 1e6:.1f}-{hi / 1e6:.1f}M | ' + ' | '.join(cells) + ' |')
  for ax in axes[:, 0]:
    ax.set_ylabel('episode return', fontsize=15)
  # Legend: overall normalized score and change vs OG on the same tasks/windows.
  h, l = axes[0, 0].get_legend_handles_labels()
  labels = []
  for key, label, *_ in arms:
    tasks = [t for t in norm[key] if t in norm[ref]]
    if not tasks:
      labels.append(f'{label}\nno data in a scored window'); continue
    a = np.mean([np.mean(norm[key][t]) for t in tasks])
    b = np.mean([np.mean(norm[ref][t]) for t in tasks])
    ntask = '' if len(tasks) == len(TASKS) else f', {len(tasks)} tasks'
    ns = [len(data[key, t]) for t, *_ in TASKS if data[key, t]]
    label = f'{label} ({min(ns)}-{max(ns)} seeds)' if min(ns) != max(ns) else f'{label} ({ns[0]} seed{"s" * (ns[0] > 1)})'
    labels.append(f'{label}\n{100 * a:.0f}%' if key == ref else
                  f'{label}\n{100 * a:.0f}% ({100 * (a - b) / b:+.0f}% vs {refname}{ntask})')
  order = [l.index(lab) for _, lab, *_ in arms if lab in l]
  leg = fig.legend([h[i] for i in order], labels, loc='lower center', ncol=3, fontsize=14,
                   frameon=False, bbox_to_anchor=(0.5, 0.0), handlelength=3.5)
  # Reserve exactly the legend's height (it grows with the number of arms), then the x label above it.
  fig.set_size_inches(13, 6.6 + 0.5 * -(-len(labels) // 3) * 2)
  fig.canvas.draw()
  lh = leg.get_window_extent().height / fig.bbox.height
  fig.text(0.5, lh + 0.012, 'environment steps (M)' + (
      '   (shaded: scoring window, ending where the least-advanced live arm is)' if which not in LATE else
      '   (scores: mean over 3-4M, % of max achievable)'), ha='center', fontsize=15)
  fig.tight_layout(rect=(0, lh + 0.045, 1, 1), h_pad=2.0)
  out = f'{figdir(which)}/{which}_matched'
  fig.savefig(out + '.png', dpi=200, facecolor='white'); fig.savefig(out + '.pdf')
  head = '| task | window | ' + ' | '.join(label for _, label, *_ in arms) + ' |'
  table = '\n'.join([head, '|---' * (len(arms) + 2) + '|'] + rows)
  open(out + '_table.md', 'w').write(table + '\n')
  print(out + '.png'); print(table)
  for key, label, *_ in arms:
    if norm[key]:
      print(f'{label:32s} ' + '  '.join(f'{t[:10]} {100 * np.mean(v):.0f}%' for t, v in norm[key].items()))


if __name__ == '__main__':
  main(sys.argv[1] if len(sys.argv) > 1 else 'wkrv3')
