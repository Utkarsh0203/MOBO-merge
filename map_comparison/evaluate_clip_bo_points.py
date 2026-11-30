#!/usr/bin/env python3
"""Test every saved BO coefficient vector, including initialization/pending points.

Search artifacts stay untouched. Results live in bo/test_all_points and resume
per task. Rerunning after further search appends new coefficient vectors.
"""
from copy import copy, deepcopy
import fcntl
import hashlib
import os
from pathlib import Path
import platform
import sys
import run_clip_task_vector as runner


def sync_records(state, source, tasks):
    by_id = {r['id']: r for r in state['records']}
    for item in source['records']:
        if item.get('coefficients') is None:
            continue
        runner.coefficients(item['coefficients'], len(tasks))
        old = by_id.get(item['id'])
        if old is None:
            state['records'].append(deepcopy(item))
        else:
            if old['coefficients'] != item['coefficients']:
                raise ValueError('Saved coefficient vector changed: ' + item['id'])
            old['measurements']['validation'] = deepcopy(item.get('measurements', {}).get('validation', {}))


def score(output, state, backend, tasks, hv):
    path = output / 'state.json'
    state['status'] = 'running'
    runner.write_json(path, state)
    reference = state['reference']
    try:
        for task in tasks:
            runner.measure_task(path, state, backend, reference, task, 'test', 'bo_test_all')
        for i, item in enumerate(state['records']):
            print(f'[test {i+1}/{len(state["records"])}] {item["id"]}', flush=True)
            for task in tasks:
                runner.measure_task(path, state, backend, item, task, 'test', 'bo_test_all')
            export(output, state, tasks, hv)
        state['status'] = 'complete'
    except BaseException as error:
        state['status'] = 'failed' if isinstance(error, Exception) else 'interrupted'
        raise
    finally:
        runner.write_json(path, state)
        export(output, state, tasks, hv)


def export(output, state, tasks, hv):
    complete = [r for r in state['records'] if runner.vector(r, tasks, 'test') is not None]
    ref = runner.vector(state['reference'], tasks, 'test')
    rows = []
    for item in complete:
        rows.append({'id': item['id'], 'coefficients': item['coefficients'],
                     **dict(zip(tasks, runner.vector(item, tasks, 'test')))})
    runner.write_csv(output / 'test_accuracies.csv', rows, ['id', 'coefficients', *tasks])
    runner.write_json(output / 'summary.json', {
        'status': state['status'], 'source': state['source'],
        'candidate_count': len(state['records']), 'complete_test_vectors': len(complete),
        'test_reference': ref,
        'test_all_points_hypervolume_diagnostic': hv([runner.vector(r, tasks, 'test') for r in complete], ref) if ref else None,
        'note': 'All saved coefficients, not the original validation-Pareto-only final protocol. '
                'Search completion and original metrics are unchanged; HV is diagnostic.'})


def main(argv=None):
    p = runner.parser()
    p.description = __doc__
    args = p.parse_args(['--method', 'bo', *(sys.argv[1:] if argv is None else argv)])
    if args.method != 'bo':
        p.error('Only BO is supported')
    source_dir = args.results_root.expanduser().resolve() / args.model / f'{args.task_setup}tasks' / f'seed_{args.seed}' / 'bo'
    source = runner.read_json(source_dir / 'state.json')
    config = runner.read_json(source_dir / 'configuration.json')
    tasks = list(runner.TASKS[:args.task_setup])
    output = source_dir / 'test_all_points'
    print(f'Source: {source_dir}\nOutput: {output}\nSaved candidates: {len(source["records"])}', flush=True)
    if args.dry_run:
        return 0
    if args.batch_size < 1 or args.num_workers < 0 or args.threads < 1:
        p.error('Invalid resource setting')
    # Read-only lock acquisition: do not create or write a search artifact.
    with (source_dir / '.lock').open('r') as source_lock:
        try:
            fcntl.flock(source_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.error('BO is still running for this seed. Stop it before scoring.')
        source = runner.read_json(source_dir / 'state.json')
        for name in ('clip_map_backend.py', 'clip_task_vector_backend.py'):
            expected = config['code']['sources']['map/' + name]
            actual = hashlib.sha256((args.map_root / name).read_bytes()).hexdigest()
            if expected != actual:
                raise ValueError(f'Evaluator code changed since search: {name}')
        with runner.locked(output):
            os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
            for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
                os.environ[name] = str(args.threads)
            import torch
            torch.set_num_threads(args.threads)
            runner.import_map(args.map_root)
            from clip_task_vector_backend import TaskVectorBackend
            from clip_map_surrogate import hypervolume
            args.checkpoints_dir = args.checkpoints_dir or args.checkpoints_root / args.model
            for key, value in vars(args).items():
                if isinstance(value, Path):
                    setattr(args, key, value.expanduser().resolve())
            backend_args = copy(args)
            backend_args.seed = args.evaluation_seed
            backend = TaskVectorBackend(backend_args, tasks)
            try:
                backend.provenance['execution'].update(cpu_threads=args.threads,
                    python=platform.python_version(), cublas_workspace_config=os.environ['CUBLAS_WORKSPACE_CONFIG'])
                if runner.digest(backend.provenance) != config['input_identity']:
                    raise ValueError('Evaluator inputs/settings differ from the search. Use the original data, checkpoints, batch size, workers and threads.')
                path = output / 'state.json'
                if path.exists():
                    state = runner.read_json(path)
                    if state['configuration_id'] != source['configuration_id']:
                        raise ValueError('Search configuration changed; refusing to reuse test scores')
                else:
                    runner.require_clean_start(output)
                    state = {'configuration_id': source['configuration_id'], 'source': str(source_dir),
                             'records': [], 'attempts': [], 'status': 'created',
                             'reference': deepcopy(source.get('references', {}).get('test') or
                                runner.record('reference-test', None, 'reference', tasks))}
                sync_records(state, source, tasks)
                score(output, state, backend, tasks, hypervolume)
            finally:
                backend.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
