import json
from dataclasses import replace
import subprocess
import sys
import types

import numpy as np
import pytest
import torch

from experiments.mode_probe.data import convert_raw, episode_split, save_data
from experiments.mode_probe.evaluate import D4RLEnv
from experiments.mode_probe.models import Behavior
from experiments.mode_probe.planner import METHODS, PlanConfig, Planner, group_scores, proposals, score_candidates, rank_diagnostic
from experiments.mode_probe.summarize import summarize
from experiments.mode_probe.toy import OracleDynamics, RouteBehavior, generate
from experiments.mode_probe.train import TrainConfig, train_bundle


@pytest.fixture(autouse=True)
def threads():
    torch.set_num_threads(1)


def raw_dataset():
    return dict(observations=np.array([[0.], [1.], [100.], [101.], [200.], [201.]], np.float32),
                actions=np.zeros((6, 1), np.float32), rewards=np.arange(6, dtype=np.float32),
                terminals=np.array([0, 1, 0, 0, 0, 1]), timeouts=np.array([0, 0, 0, 1, 0, 0]))


def test_reset_and_timeout_are_not_next_states():
    data, info = convert_raw(raw_dataset())
    assert data['observations'].ravel().tolist() == [0, 1, 100, 200, 201]
    assert data['next_observations'].ravel().tolist() == [1, 1, 101, 201, 201]
    assert data['dynamics_valid'].tolist() == [True, False, True, True, False]
    assert data['terminals'].tolist() == [False, True, False, False, True]
    assert info['dropped_missing_timeout_or_final_next'] == 1
    assert info['missing_terminal_next'] == 2


def test_explicit_timeout_final_observation_bootstraps():
    raw = raw_dataset()
    raw['next_observations'] = raw['observations'] + 1
    data, _ = convert_raw(raw)
    assert len(data['rewards']) == 6
    assert data['timeouts'][3] and not data['terminals'][3]
    assert data['next_observations'][3, 0] == 102
    assert data['dynamics_valid'].all()


def test_ambiguous_episode_boundaries_fail_closed():
    raw = raw_dataset()
    del raw['timeouts']
    with pytest.raises(ValueError, match='episode boundaries'):
        convert_raw(raw)


def test_action_scaling_and_episode_holdout():
    raw = raw_dataset()
    raw['actions'][:] = 3
    data, _ = convert_raw(raw, action_low=1, action_high=5)
    np.testing.assert_allclose(data['actions'], 0)
    tr, va = episode_split(data['episode_ids'])
    assert set(data['episode_ids'][tr]).isdisjoint(data['episode_ids'][va])


class ZeroCritic(torch.nn.Module):
    def forward(self, states, actions):
        return torch.zeros(len(states), device=states.device)


def test_matched_candidates_scores_and_allocated_budgets():
    states = torch.tensor([[0., 0.], [.05, 0.]])
    behavior = RouteBehavior(.1)
    cfg = PlanConfig(candidates=12, particles=3, horizon=4)
    planner = Planner(behavior, OracleDynamics(), ZeroCritic(), cfg)
    arms = {m: planner.decide(states, m, 71)[1] for m in METHODS}
    assert all(x['budget'] == arms['mixture_action']['budget'] for x in arms.values())
    assert arms['mode_average']['budget']['transition_calls'] == 2 * 12 * 3 * 4
    for m in ('mode_average', 'mode_lcb'):
        torch.testing.assert_close(arms[m]['actions'], arms['stratified_action']['actions'], rtol=0, atol=0)
        torch.testing.assert_close(arms[m]['scores'], arms['stratified_action']['scores'], rtol=0, atol=0)


def test_rare_active_modes_receive_candidates():
    cfg = PlanConfig(candidates=12)
    a, ids, active = proposals(RouteBehavior(.01), torch.zeros(8, 2), 'stratified', cfg, 0)
    assert a.abs().max() <= 1
    assert active.all()
    assert (ids == 0).sum(1).tolist() == [6] * 8
    assert (ids == 1).sum(1).tolist() == [6] * 8


def test_single_component_collapses_action_sampling_controls():
    class OneMode(RouteBehavior):
        modes = 1
        def components(self, states):
            _, mu, std = super().components(states)
            return torch.ones(len(states), 1), mu[:, :1], std[:, :1]
    b, s, cfg = OneMode(), torch.zeros(4, 2), PlanConfig(candidates=10)
    # Different proposal RNG consumption need not yield identical samples, but
    # every candidate must have the only available ID and same parameter law.
    for family in ('mixture', 'stratified'):
        _, ids, _ = proposals(b, s, family, cfg, 3)
        assert (ids == 0).all()


def test_mode_sem_respects_shared_first_action_particles():
    # 100 identical transition particles per action do not make 2 first actions
    # into 200 independent first-action draws.
    scores = torch.tensor([[[0.] * 100, [2.] * 100]])
    means, ses, counts = group_scores(scores, torch.tensor([[0, 0]]), 1)
    assert means.item() == pytest.approx(1)
    assert ses.item() == pytest.approx(1)
    assert counts.item() == 2


def test_lcb_requires_estimable_action_groups():
    p = Planner(RouteBehavior(), OracleDynamics(), ZeroCritic(), PlanConfig(candidates=2))
    with pytest.raises(ValueError, match='2 first actions'):
        p.decide(torch.zeros(1, 2), 'mode_lcb', 0)


def test_terminal_rollout_does_not_bootstrap_or_accumulate_again():
    class Terminal:
        def step(self, s, a, generator, member_ids):
            one = torch.ones(len(s))
            return s, 3 * one, one.bool(), 0 * one, 0 * one
    class HugeCritic(ZeroCritic):
        def forward(self, s, a):
            return torch.full((len(s),), 10000.)
    scores, _ = score_candidates(torch.zeros(1, 2), torch.zeros(1, 6, 2), Terminal(),
                                 RouteBehavior(), HugeCritic(), PlanConfig(candidates=6, horizon=8), 1)
    torch.testing.assert_close(scores, torch.full_like(scores, 3))


def test_exact_h1_equals_exact_q_for_same_continuation():
    gamma, fixed_value = .9, 2.
    class ConstantBehavior(RouteBehavior):
        def sample(self, s, generator):
            return torch.zeros_like(s)
    class SimpleDynamics:
        def step(self, s, a, generator, member_ids):
            z = torch.zeros(len(s))
            return s, a[:, 0], z.bool(), z, z
    class ConsistentQ(ZeroCritic):
        def forward(self, s, a):
            # Baseline zero action receives fixed_value only at s'=1.
            return torch.where(s[:, 0] == 1, torch.full_like(a[:, 0], fixed_value), a[:, 0] + gamma * fixed_value)
    class GoToOne(SimpleDynamics):
        def step(self, s, a, generator, member_ids):
            nxt, r, d, u, v = super().step(s, a, generator, member_ids)
            return torch.ones_like(nxt), r, d, u, v
    states = torch.zeros(1, 2)
    actions = torch.tensor([[[-.8, 0.], [.2, 0.]]])
    cfg = PlanConfig(candidates=2, particles=3, horizon=1, gamma=gamma)
    h1, _ = score_candidates(states, actions, GoToOne(), ConstantBehavior(), ConsistentQ(), cfg, 3)
    h0, _ = score_candidates(states, actions, GoToOne(), ConstantBehavior(), ConsistentQ(), replace(cfg, horizon=0), 3)
    torch.testing.assert_close(h1, h0)


def test_tanh_mixture_density_integrates_and_actions_are_bounded():
    model = Behavior(1, 1, 2, 8, [0.], [1.])
    for p in model.parameters():
        p.data.zero_()
    actions = torch.linspace(-.99999, .99999, 20000)[:, None]
    density = model.log_prob(torch.zeros_like(actions), actions).exp()
    assert torch.trapezoid(density, actions[:, 0]).item() == pytest.approx(1., abs=.002)
    sampled = model.sample(torch.zeros(1000, 1), torch.Generator().manual_seed(0))
    assert sampled.abs().max() <= 1


def test_tiny_training_checkpoint_and_frozen_evaluation(tmp_path):
    data = generate(8, 42)
    path = tmp_path / 'data.npz'
    save_data(path, data, {'source_env': 'toy'})
    cfg = TrainConfig(modes=2, hidden=16, members=2, batch_size=16,
                      behavior_steps=3, dynamics_steps=3, critic_steps=3)
    behavior, dynamics, critic, checkpoint = train_bundle(path, tmp_path / 'bundle.pt', 'toy', cfg)
    planner = Planner(behavior, dynamics, critic, PlanConfig(candidates=4, particles=2, horizon=1))
    before = {k: v.clone() for k, v in dynamics.state_dict().items()}
    actions, _ = planner.decide(torch.zeros(2, 2), 'mode_average', 1)
    assert torch.isfinite(actions).all()
    assert all(not p.requires_grad for p in critic.parameters())
    for k, v in dynamics.state_dict().items():
        torch.testing.assert_close(v, before[k], rtol=0, atol=0)
    assert checkpoint['data_sha256']


def test_summary_pairs_seeds_not_episodes_and_rejects_duplicates(tmp_path):
    rows = []
    for seed in (0, 1):
        for ep in range(3):
            for method, delta in (('mixture_action', 0), ('mode_average', 2)):
                rows.append(dict(cohort='x', model='oracle', horizon=3, method=method, seed=seed,
                                 episode=ep, evaluation_seed=ep + 100, **{'return': seed + ep + delta},
                                 normalized_score=None, success=True))
    path = tmp_path / 'episodes.jsonl'
    path.write_text('\n'.join(json.dumps(r) for r in rows))
    result = summarize([path], tmp_path / 'summary', plot=False)
    diff = result['paired'][0]
    assert diff['pipeline_seeds'] == 2
    assert diff['mean_return_difference'] == pytest.approx(2)
    with pytest.raises(ValueError, match='Duplicate'):
        summarize([path, path], tmp_path / 'duplicates', plot=False)


def test_h0_does_not_claim_oracle_ranking():
    planner = Planner(RouteBehavior(), OracleDynamics(), ZeroCritic(), PlanConfig(horizon=0))
    with pytest.raises(ValueError, match='vacuous'):
        rank_diagnostic(torch.zeros(1, 2), planner, 'mode_average', 0)


def test_raw_hdf5_cli_import(tmp_path):
    import h5py
    source, destination = tmp_path / 'raw.hdf5', tmp_path / 'prepared.npz'
    with h5py.File(source, 'w') as f:
        for k, v in raw_dataset().items():
            f[k] = v
    process = subprocess.run([sys.executable, '-m', 'experiments.mode_probe', 'prepare',
                              '--raw', str(source), '--output', str(destination)],
                             capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    with np.load(destination) as f:
        assert len(f['observations']) == 5
        metadata = json.loads(str(f['metadata']))
        assert metadata['source_sha256']
        assert metadata['source_file'] == 'raw.hdf5'


def test_legacy_gym_timeout_and_action_adapter(monkeypatch):
    class FakeEnv:
        action_space = types.SimpleNamespace(low=np.array([-2., 0.]), high=np.array([2., 4.]))
        spec = types.SimpleNamespace(max_episode_steps=1000)
        def seed(self, seed):
            self.last_seed = seed
        def reset(self):
            return np.zeros(2)
        def step(self, action):
            self.last_action = action
            return np.ones(2), 1., True, {'TimeLimit.truncated': True}
        def get_normalized_score(self, score):
            return score / 10
        def close(self):
            pass
    fake = FakeEnv()
    monkeypatch.setitem(sys.modules, 'gym', types.SimpleNamespace(make=lambda _: fake))
    monkeypatch.setitem(sys.modules, 'd4rl', types.SimpleNamespace())
    wrapper = D4RLEnv('test')
    wrapper.reset(42)
    assert fake.last_seed == 42
    _, _, terminal, timeout, _ = wrapper.step(np.array([-.5, .5]))
    np.testing.assert_allclose(fake.last_action, [-1., 3.])
    assert timeout and not terminal
    assert wrapper.normalized_score(1.) == 10.
