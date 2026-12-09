import json
import os
from types import SimpleNamespace

import pytest

from vlmeval.dataset.utils import sganalog_sizing as sizing


def make_root(tmp_path, count=2):
    root = tmp_path / 'benchmark'
    (root / 'scripts').mkdir(parents=True)
    (root / 'env').mkdir()
    (root / 'data').mkdir()
    (root / 'eval' / 'sizing').mkdir(parents=True)
    (root / 'scripts' / 'sizing_eval.py').write_text('# pinned harness\n')
    wrapper = root / 'scripts' / '_in_container.sh'
    wrapper.write_text('#!/bin/sh\n')
    wrapper.chmod(0o755)
    (root / 'env' / 'Dockerfile').write_text('FROM pinned\n')
    (root / 'env' / 'docker-compose.yml').write_text('services: {}\n')
    (root / 'data' / 'sim_ui_tasks.json').write_text('[]\n')
    (root / 'data' / 'commit_dates.csv').write_text(
        'shuttle,repo,commit,commit_date\ntt10,acme/one,deadbeef,2025-02-01\n'
    )
    tasks = []
    for index in range(count):
        task_id = f'sz{index:03d}'
        slug = f'acme__one__xschem__tb_{task_id}'
        relative = f'out/sim_ui/netlists/{slug}/tb_{task_id}.cir'
        deck = root / 'circuits' / slug / f'tb_{task_id}.cir'
        deck.parent.mkdir(parents=True)
        deck.write_text(
            f'.subckt dut IN OUT\nXM1 OUT IN VSS VSS nfet W=1 L=0.15 nf=1\n.ends\n'
        )
        tasks.append({
            'task_id': task_id,
            'repo': 'acme__one',
            'dut': 'dut',
            'title': task_id,
            'klass': 'amp',
            'tb_cir': relative,
            'n_devices': 1,
            'reference': {'XM1': {'L': 0.15, 'W': 1.0, 'nf': 1.0}},
        })
    (root / 'eval' / 'sizing' / 'tasks.jsonl').write_text(
        '\n'.join(json.dumps(task) for task in tasks) + '\n'
    )
    return root, tasks


def test_remap_applies_pinned_deck_erratum():
    assert sizing.remap_tb_cir('out/sim_ui/netlists/a/b.cir') == 'circuits/a/b.cir'
    assert sizing.remap_tb_cir('circuits/a/b.cir') == 'circuits/a/b.cir'


def test_stage_workdir_preserves_bytes_and_materializes_runtime_files(tmp_path):
    root, tasks = make_root(tmp_path)
    work = tmp_path / 'work'
    tasks_path = sizing.stage_workdir(str(work), str(root), tasks)
    staged = sizing.load_sizing_tasks(tasks_path, expected_count=2)
    assert [row['task_id'] for row in staged] == ['sz000', 'sz001']
    for row in staged:
        assert row['tb_cir'].startswith('circuits/')
        assert not row['tb_cir'].startswith('out/')
        assert (work / row['tb_cir']).read_bytes() == (root / row['tb_cir']).read_bytes()
        assert row['reference'] == tasks[int(row['task_id'][-3:])]['reference']
    for relative in (
        'data/sim_ui_tasks.json',
        'data/commit_dates.csv',
        'env/Dockerfile',
        'env/docker-compose.yml',
        'scripts/_in_container.sh',
    ):
        assert (work / relative).is_file()
    assert os.access(work / 'scripts' / '_in_container.sh', os.X_OK)
    assert (work / 'scripts' / '_in_container.sh').read_bytes() == (
        root / 'scripts' / '_in_container.sh'
    ).read_bytes()
    with open(work / 'eval' / 'sizing' / 'tasks.jsonl', encoding='utf-8') as handle:
        raw = [json.loads(line) for line in handle if line.strip()]
    assert len(raw) == 2


def test_export_scored_rows_uses_literal_official_columns(tmp_path):
    path = tmp_path / 'sizing_eval_model.csv'
    path.write_text(
        'task_id,klass,repo,sized,n_devices,ref_ok,model_ok,out_vector,'
        'swing_ratio,gain_delta_db,score\n'
        'sz000,amp,acme__one,8,8,True,True,v(out),0.9,1.5,0.75\n'
        'sz001,amp,acme__one,0,2,True,False,(no sizes provided),,,0.0\n'
    )
    rows = sizing.export_scored_rows(str(path))
    assert rows[0] == {
        'task_id': 'sz000', 'klass': 'amp', 'repo': 'acme__one', 'sized': 8,
        'n_devices': 8, 'ref_ok': True, 'model_ok': True, 'out_vector': 'v(out)',
        'swing_ratio': 0.9, 'gain_delta_db': 1.5, 'score': 0.75,
    }
    assert rows[1]['swing_ratio'] is None
    assert rows[1]['score'] == 0.0
    metrics = sizing.aggregate_sizing(rows)
    assert metrics['sizing_score'] == 37.5
    assert metrics['scored_tasks'] == 2
    assert metrics['converged_tasks'] == 1
    assert metrics['no_sizes_tasks'] == 1
    assert sizing.sizing_klass_summary(rows) == {'klass=amp|sizing_score': 37.5}
    assert sizing.aggregate_sizing([])['sizing_score'] is None


def test_run_requests_writes_native_response_files_and_is_resumable(tmp_path):
    calls = []

    def chat(base, key, model, image, prompt, provider):
        calls.append((base, key, model, image, prompt, provider))
        return '```spice\nXM1 OUT IN VSS VSS nfet W=1 L=0.15 nf=1\n```', 'stop', 3, 4

    tasks = [{'task_id': 'sz000'}, {'task_id': 'sz001'}]
    outdir = tmp_path / 'responses'
    payloads = sizing.run_requests(
        tasks,
        lambda task: f"prompt for {task['task_id']}",
        chat,
        'http://mock.invalid/v1',
        'secret',
        'gpt-5-test',
        'openai',
        str(outdir),
        workers=2,
    )
    assert len(payloads) == 2
    assert len(calls) == 2
    assert all(call[3] is None for call in calls)
    assert all(call[5] == 'openai' for call in calls)
    payload = json.loads((outdir / 'sz000.json').read_text())
    assert payload['task_id'] == 'sz000'
    assert payload['prompt'] == 'PROMPT_S1'
    assert payload['model'] == 'gpt-5-test'
    assert payload['stop_reason'] == 'stop'
    assert 'XM1' in payload['text']
    refreshed = sizing.run_requests(
        tasks, lambda task: 'ignored', chat, '', '', '', '',
        str(outdir), workers=2,
    )
    assert refreshed == []
    assert len(calls) == 2


def test_run_requests_delegates_failures_to_the_native_transport(tmp_path):
    calls = []

    def chat(*args, **kwargs):
        calls.append(1)
        raise ConnectionError('reset')

    with pytest.raises(ConnectionError):
        sizing.run_requests(
            [{'task_id': 'sz000'}],
            lambda task: 'prompt',
            chat,
            '',
            '',
            'model',
            'openrouter',
            str(tmp_path / 'responses'),
            workers=1,
        )
    assert len(calls) == 1


def test_anthropic_base_strips_resource_then_version_root():
    assert sizing.normalize_anthropic_base(
        'https://api.example.test/v1/messages'
    ) == 'https://api.example.test'
    assert sizing.normalize_anthropic_base(
        'https://api.example.test/v1/chat/completions'
    ) == 'https://api.example.test'
    assert sizing.normalize_anthropic_base(
        'https://api.example.test/v1'
    ) == 'https://api.example.test'


def test_relative_work_dir_is_resolved_once(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = SimpleNamespace(work_dir='relative-work')
    first = sizing.resolve_work_dir(args, str(tmp_path))
    (tmp_path / 'nested').mkdir()
    monkeypatch.chdir(tmp_path / 'nested')
    assert sizing.resolve_work_dir(args, str(tmp_path)) == first == str(
        tmp_path / 'relative-work'
    )




def test_simulation_boundary_rejects_runtime_failures_only(tmp_path):
    completed = SimpleNamespace(returncode=1, stdout='', stderr='')
    assert 'reference simulation exited' in sizing.simulation_failure(
        'ref.cir', str(tmp_path), completed
    )
    assert sizing.simulation_failure(
        'model.cir', str(tmp_path), completed
    ) is None
    stopped = SimpleNamespace(
        returncode=1,
        stdout='',
        stderr='service "bench" is not running',
    )
    assert 'infrastructure failed' in sizing.simulation_failure(
        'model.cir', str(tmp_path), stopped
    )


def test_score_without_requested_model_simulations_is_unscorable(tmp_path):
    work = tmp_path / 'work'
    stale = work / 'data' / 'sizing_eval_other.csv'
    stale.parent.mkdir(parents=True)
    stale.write_text('task_id,klass,repo,sized,n_devices,ref_ok,model_ok,'
                     'out_vector,swing_ratio,gain_delta_db,score\n')
    report_path = tmp_path / 'report.json'
    report = sizing.unscorable_simulation_report(
        str(work), 'requested/model', str(report_path)
    )
    assert report['status'] == 'unscorable'
    assert report['dataset_ids'] == ['sga_sizing_tasks']
    assert report['metrics']['sizing_score'] is None
    assert report['sample_results'] == []
    assert stale.is_file()
    assert json.loads(report_path.read_text()) == report


def test_resolve_deck_uses_manifest_when_checkout_lacks_file(tmp_path):
    root, tasks = make_root(tmp_path)
    manifest_deck = tmp_path / 'materialized.cir'
    manifest_deck.write_text('.subckt dut IN OUT\n.ends\n')
    (root / 'circuits' / 'acme__one__xschem__tb_sz000' / 'tb_sz000.cir').unlink()
    resolved = sizing.resolve_deck(
        tasks[0], str(root), {'sga_sz000_deck': str(manifest_deck)}
    )
    assert resolved == str(manifest_deck)
    with pytest.raises(FileNotFoundError):
        sizing.resolve_deck(tasks[0], str(root), {})
