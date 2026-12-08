"""Causal response-target selection and explicitly offline backward annotation.

Selection is not physical mode certification. Never promote rejected candidates.
"""
import copy
import numpy as np


def vector(candidate):
    a = np.asarray(candidate['modal_vector'], dtype=float)
    return a[:, 0] + 1j*a[:, 1]


def compatible(a, b, mac_min=.9, drift_max=.08):
    from .gate_core import complex_mac
    drift = abs(b['f_hz']/a['f_hz']-1)
    mac = complex_mac(vector(a), vector(b))
    return drift <= drift_max and mac >= mac_min, mac, drift


def global_links(previous, current):
    """Maximum-cardinality, then maximum-weight one-to-one assignment.

    Bounded bitmask DP; on candidate explosion decline association, never greedy.
    """
    if len(previous) > 12 or len(current) > 12:
        return []
    states = {0: (0., [])}
    for i, c in enumerate(current):
        next_states = dict(states)
        for mask, (score, links) in states.items():
            for j, old in enumerate(previous):
                ok, mac, drift = compatible(old, c)
                if not ok or mask & (1 << j):
                    continue
                new = mask | (1 << j)
                value = score + 2 + mac - drift
                if new not in next_states or value > next_states[new][0]:
                    next_states[new] = (value, links + [(i, j, mac, drift)])
        states = next_states
    return max(states.values(), key=lambda item: (len(item[1]), item[0]))[1]


def unique_candidates(joint):
    # Exactly the same half-bin grouping as the FDD output.
    f = joint.get('freq', [])
    tolerance = (f[1]-f[0])/2 if len(f) > 1 else 1e-6
    unique = []
    for c in sorted(joint.get('credible_vibration_candidates', []), key=lambda c: c['f_hz']):
        if not unique or abs(c['f_hz']-unique[-1]['f_hz']) > tolerance:
            unique.append(c)
    return unique


def select(joint, candidate, basis):
    joint.update(valid=True, f1_hz=candidate['f_hz'],
                 selected_frequency_hz=candidate['f_hz'],
                 selected_modal_vector=candidate['modal_vector'],
                 selected_phase_deg=candidate.get('phase_deg'),
                 selected_phase_kind=candidate.get('mode_kind'),
                 target_frequency_hz=candidate['f_hz'],
                 target_branch_id=candidate.get('diagnostic_branch_id'),
                 selection_status='tracking', selection_basis=basis,
                 mode_status='response_branch_order_unconfirmed',
                 physical_mode_verified=False,
                 reason='target_branch_selected', frequency_status='credible_joint')


class TargetBranchSelector:
    def __init__(self, reference=None, params=None):
        self.reference = reference or {}
        self.params = params or {}
        self.anchor = None
        self.initial_anchor = None
        self.last_seg = None

    def update(self, joint, seg):
        joint['single_window_valid'] = bool(joint.get('valid'))
        joint['single_window_f1_hz'] = joint.get('f1_hz')
        joint.update(target_frequency_hz=None, target_branch_id=None,
                     selection_status='waiting', selection_basis=None,
                     physical_mode_verified=False)
        if not joint.get('complete_window', True):
            self.anchor = self.initial_anchor = None
            self.last_seg = None
            joint['selection_status'] = 'incomplete'
            return
        candidates = unique_candidates(joint)
        # One intervening missing complete window is allowed; no force is invented.
        if self.last_seg is not None and not 0 < seg-self.last_seg <= 2:
            self.anchor = self.initial_anchor = None
            self.last_seg = None
        matches = []
        basis = None
        if self.reference:
            ref = dict(f_hz=self.reference['f1_hz'], modal_vector=self.reference['vector'])
            matches = [c for c in candidates if compatible(
                ref, c, self.params.get('reference_mac_min', .9),
                self.params.get('reference_frequency_tolerance', .2))[0]]
            basis = 'configured_reference'
        elif self.anchor is not None:
            matches = [c for c in candidates if compatible(self.anchor, c)[0]
                       and compatible(self.initial_anchor, c, .9, .2)[0]]
            basis = 'causal_continuity'
        elif len(candidates) == 1:
            matches = candidates
            basis = 'provisional_single_candidate'
        if len(matches) == 1:
            chosen = matches[0]
            select(joint, chosen, basis)
            self.anchor = copy.deepcopy(chosen)
            if self.initial_anchor is None:
                self.initial_anchor = copy.deepcopy(chosen)
            self.last_seg = seg
        else:
            joint.update(valid=False, f1_hz=None, selected_frequency_hz=None)
            joint.pop('selected_modal_vector', None)
            joint['selection_status'] = ('conflict' if len(matches) > 1 else
                                         'temporarily_lost' if self.anchor is not None else 'waiting')
            if len(matches) > 1:
                joint['reason'] = 'target_match_conflict'
            elif candidates and (self.anchor is not None or self.reference):
                joint['reason'] = 'target_not_matched'


def offline_backtrack(rows):
    """Return a copy; annotate only unique predecessor paths from causal targets.

    Never alter online f1/force; callers may explicitly replay the model offline.
    """
    result = copy.deepcopy(rows)
    groups = {}
    for r in result:
        if r.get('axis') == 'joint':
            groups.setdefault((r.get('cam_id'), r['pid']), []).append(r)
    for windows in groups.values():
        windows.sort(key=lambda r: r['t0'])
        for index, anchor in enumerate(windows):
            if not anchor.get('valid') or not anchor.get('complete_window'):
                continue
            target = dict(f_hz=anchor['f1_hz'], modal_vector=anchor['selected_modal_vector'])
            later = anchor
            for old in reversed(windows[:index]):
                if not old.get('complete_window') or abs(old['t1']-later['t0']) > 1e-6:
                    break
                candidates = unique_candidates(old)
                matches = [c for c in candidates if compatible(c, target)[0]]
                if len(matches) != 1:
                    break
                chosen = matches[0]
                # A unique predecessor must also have exactly one compatible successor.
                successors = [c for c in unique_candidates(later) if compatible(chosen, c)[0]]
                if len(successors) != 1:
                    break
                if not old.get('valid'):
                    prior = old.get('offline_target_frequency_hz')
                    if prior is not None and abs(prior-chosen['f_hz']) > 1e-6:
                        old.update(offline_selection_status='conflict', offline_target_frequency_hz=None)
                        break
                    old.update(offline_selection_status='retrospective_response_target',
                               offline_target_frequency_hz=chosen['f_hz'],
                               offline_selected_candidate=copy.deepcopy(chosen),
                               offline_anchor_t0=anchor['t0'],
                               offline_uses_future=True)
                target, later = chosen, old
    return result
