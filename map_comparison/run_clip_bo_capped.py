#!/usr/bin/env python3
"""Stop BO cleanly at an update boundary without changing its saved protocol."""
import argparse
import sys
import run_clip_task_vector as runner


class SearchLimitReached(BaseException):
    """Intentional interruption, handled after the original runner saves state."""


def capped_experiment(limit):
    class CappedExperiment(runner.Experiment):
        def run_bo(self):
            for step in range(self.protocol.iterations):
                if step >= limit:
                    raise SearchLimitReached()
                identifier = f"bo-{step:04d}"
                item = next((r for r in self.state['records'] if r['id'] == identifier), None)
                if item is None:
                    rows = self.state['records']
                    point, metadata = runner.algorithms.propose_bo(
                        [r['coefficients'] for r in rows],
                        [runner.vector(r, self.tasks) for r in rows],
                        runner.vector(self.state['references']['validation'], self.tasks),
                        runner.step_seed(self.protocol.seed, 'bo', step), self.excluded(),
                        batch_limit=self.options['batch_limit'],
                        partition_workers=self.options['partition_workers'])
                    item = self.new_record(identifier, point, 'bo', self.tasks, metadata)
                self.measure(item)
    return CappedExperiment


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, add_help=False)
    p.add_argument('--stop-after-updates', type=int, default=10)
    cap, remaining = p.parse_known_args(argv)
    if cap.stop_after_updates < 1:
        p.error('--stop-after-updates must be positive')
    args = runner.parser().parse_args(['--method', 'bo', *remaining])
    if args.method != 'bo':
        p.error('This entry point supports BO only')
    if cap.stop_after_updates >= args.iterations:
        p.error('The cap must be smaller than --iterations; use the original runner for a full run')
    original = runner.Experiment
    runner.Experiment = capped_experiment(cap.stop_after_updates)
    try:
        return runner.main(['--method', 'bo', *remaining])
    except SearchLimitReached:
        print(f'[capped] Stopped at {cap.stop_after_updates} BO updates after initialization. '
              'Search remains incomplete (saved status: interrupted); no final testing was started. '
              'Use evaluate_clip_bo_points.py for test scoring.', flush=True)
        return 0
    finally:
        runner.Experiment = original


if __name__ == '__main__':
    sys.exit(main())
