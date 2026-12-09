"""Train and evaluate SparCross from the release root."""
import argparse
from contextlib import nullcontext
import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
TRAINING_STAGES = ('detector', 'b1', 'b2', 'b3', 'motion')
STAGES = {
    'opv2v': TRAINING_STAGES + ('evidence',),
    'v2v4real': TRAINING_STAGES,
}
ALIGNMENT = 'shared_modules.spatial_alignment.'
MOTION = 'shared_modules.temporal_fusion.temporal_reliability.'


def read_config(dataset, stage):
    path = ROOT / 'configs' / dataset / (stage + '.yaml')
    return yaml.safe_load(path.read_text())


def epoch_offset(dataset, stage):
    stages = STAGES[dataset]
    return sum(read_config(dataset, name)['TRAIN']['max_epoch']
               for name in stages[:stages.index(stage)])


def transfer(model, weights, stage):
    """Load every inherited tensor and permit only the documented new branch."""
    if stage == 'evidence':
        weights = {k: v for k, v in weights.items() if not k.startswith(ALIGNMENT)}
    missing, unexpected = model.load_state_dict(weights, strict=False)
    prefix = {'b1': ALIGNMENT, 'motion': MOTION, 'evidence': ALIGNMENT}.get(stage)
    if unexpected or any(prefix is None or not key.startswith(prefix) for key in missing):
        raise ValueError(f'Incompatible {stage} checkpoint: missing={missing}, extra={unexpected}')


def check_source(path, dataset, stage, epochs):
    import torch
    ckpt = torch.load(path, map_location='cpu')
    if (ckpt.get('dataset'), ckpt.get('stage'), ckpt.get('epoch')) != (dataset, stage, epochs):
        raise ValueError(f'{path} must contain the completed {dataset}/{stage} checkpoint')
    return ckpt['model']


def run_stage(args, stage, parent, folder):
    import torch
    from sparcross.agents.center_controller import CenterController
    from sparcross.agents.core.train_runner import TrainRunner
    from sparcross.agents.core.hooks import BaseHook
    from sparcross.dataset import get_dataloader
    from sparcross.noise import FramewiseRelativeNoise, learning_rate
    from sparcross.utils.train_utils import seed_everything

    cfg = read_config(args.dataset, stage)
    ds, train = cfg['DATASET'], cfg['TRAIN']
    ds.update(data_path=str(args.data), meta_path=str(args.meta))
    if args.workers is not None:
        ds['n_workers'] = args.workers
    seed = args.seed if args.seed is not None else (1234 if args.dataset == 'v2v4real' and stage != 'detector' else 20260722)
    seed_everything(seed)
    noise = FramewiseRelativeNoise(seed) if stage == 'evidence' else None
    with noise if noise is not None else nullcontext():
        loader = get_dataloader(ds, 'train')
        controller = CenterController(cfg['CONTROLLER'], loader)
        model = controller.forward_runner
        if parent:
            name, checkpoint = parent
            epochs = read_config(args.dataset, name)['TRAIN']['max_epoch']
            if stage == 'evidence':
                # Initialize the replacement gate with the preparation experiment's seed.
                from sparcross.modules import build_module
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(20261027)
                    model.shared_modules['spatial_alignment'] = build_module(
                        cfg['CONTROLLER']['shared_modules']['spatial_alignment'])
            transfer(model, check_source(checkpoint, args.dataset, name, epochs), stage)

        runner = TrainRunner(dataloader=loader, controller=controller, run_name=stage,
                             log_dir=str(folder), **train)
        runner.dataset_name, runner.stage_name = args.dataset, stage
        runner.epoch_offset = epoch_offset(args.dataset, stage)
        try:
            # TrainRunner iterates the loader afresh for each epoch.
            del runner.data_iter
            if stage == 'motion':
                model.eval()
                model.shared_modules['temporal_fusion'].temporal_reliability.train()
            if noise is not None:
                class GateSchedule(BaseHook):
                    def pre_epoch(self, current, **kwargs):
                        noise.epoch = current.epoch
                        rate = learning_rate(current.epoch)
                        for group in current.optimizer.param_groups:
                            group['lr'] = rate
                        current.lr_scheduler.lr_scheduler._last_lr = [rate] * len(current.optimizer.param_groups)
                runner.hooks.hooks.append(GateSchedule())
            runner.run()
            checkpoint = Path(runner.logdir) / f"epoch{train['max_epoch']}.pth"
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            (folder / (stage + '.pth')).symlink_to(checkpoint.relative_to(folder))
        finally:
            runner.logger.close()


def evaluate(args, stage, folder):
    import torch
    from sparcross.agents.center_controller import CenterController
    from sparcross.agents.core.test_runner import TestRunner
    from sparcross.dataset import get_dataloader
    from sparcross.spatial_gate import apply_g033
    from sparcross.utils.train_utils import seed_everything

    cfg = read_config(args.dataset, stage)
    ds = cfg['DATASET']
    seed = args.seed if args.seed is not None else (20260724 if args.dataset == 'opv2v' else 3407)
    seed_everything(seed)
    ds.update(data_path=str(args.data), meta_path=str(args.meta), n_workers=4 if args.workers is None else args.workers,
              loc_err=[0., 0., 0.], loc_err_mix_ratio=0.)
    if args.dataset == 'opv2v':
        ds.update(subset_size=2122, subset_seed=20260722, subset_mode='random')
    for pipeline in ('test_pipeline', 'inf_pipeline'):
        for entry in ds.get(pipeline, []):
            if 'LoadAnnotations' in entry:
                entry['LoadAnnotations'].update(loc_err=[args.noise, args.noise, math.radians(args.noise)],
                                               loc_err_mode=args.distribution, loc_err_mix_ratio=0.)
    checkpoint = args.checkpoint or (folder / (stage + '.pth'))
    state = check_source(checkpoint, args.dataset, stage, cfg['TRAIN']['max_epoch'])
    loader = get_dataloader(ds, 'test')
    controller = CenterController(cfg['CONTROLLER'], loader)
    controller.forward_runner.load_state_dict(state, strict=True)
    del state
    if stage == 'motion' or (args.dataset == 'v2v4real' and stage == 'b1'):
        apply_g033(controller.forward_runner.shared_modules['spatial_alignment'])
    runner = TestRunner(dataloader=loader, controller=controller, load_from=str(checkpoint),
                        log_dir=str(folder / 'evaluation'),
                        run_name=f'{stage}_{args.distribution}_{args.noise:g}_s{seed}', **cfg['TEST'])
    try:
        with torch.no_grad():
            runner.run()
    finally:
        runner.logger.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['plan', 'train', 'test'])
    parser.add_argument('dataset', choices=STAGES)
    parser.add_argument('--data', type=Path, help='point-cloud root containing train/ and test/')
    parser.add_argument('--meta', type=Path, help='directory with split lists and scenario JSON')
    parser.add_argument('--output', type=Path, default=Path('runs'))
    parser.add_argument('--stage', help='last stage to train, or stage to evaluate')
    parser.add_argument('--start-at', help='restart from this stage using its completed predecessor')
    parser.add_argument('--checkpoint', type=Path, help='completed stage checkpoint for evaluation')
    parser.add_argument('--workers', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--noise', type=float, default=0., help='test standard deviation in metres and degrees')
    parser.add_argument('--distribution', choices=['gaussian', 'laplace'], default='gaussian')
    args = parser.parse_args()
    stages = STAGES[args.dataset]
    stage = args.stage or ('evidence' if args.start_at == 'evidence' else TRAINING_STAGES[-1])
    start = args.start_at or stages[0]
    if stage not in stages or start not in stages or stages.index(start) > stages.index(stage):
        parser.error('valid stages in order: ' + ', '.join(stages))
    if args.workers is not None and args.workers < 0:
        parser.error('--workers must be nonnegative')
    if not math.isfinite(args.noise) or args.noise < 0:
        parser.error('--noise must be finite and nonnegative')
    last_epoch = epoch_offset(args.dataset, stage) + read_config(args.dataset, stage)['TRAIN']['max_epoch']
    if args.mode == 'plan':
        print(f'SparCross ({args.dataset}): epochs {epoch_offset(args.dataset, start) + 1}–{last_epoch}')
        return
    if (args.data is None or not (args.data / args.mode).is_dir() or args.meta is None
            or not (args.meta / (args.mode + '.txt')).is_file()):
        parser.error(f'provide --data with {args.mode}/ and --meta with {args.mode}.txt')
    if args.mode == 'train' and args.checkpoint is not None:
        parser.error('--checkpoint is for evaluation; use --start-at to continue training')
    import torch
    if not torch.cuda.is_available():
        parser.error('training and evaluation require a CUDA-enabled GPU')
    folder = args.output.resolve() / args.dataset
    folder.mkdir(parents=True, exist_ok=True)
    if args.mode == 'test':
        evaluate(args, stage, folder)
        return
    for index in range(stages.index(start), stages.index(stage) + 1):
        name = stages[index]
        target = folder / (name + '.pth')
        if target.exists() or target.is_symlink():
            raise FileExistsError(f'{target} exists; continue with --start-at or use a new --output')
        previous = stages[index-1] if index else None
        parent = (previous, folder / (previous + '.pth')) if previous else None
        run_stage(args, name, parent, folder)
        current_epoch = epoch_offset(args.dataset, name) + read_config(args.dataset, name)['TRAIN']['max_epoch']
        print(f'SparCross ({args.dataset}): epoch {current_epoch}/{last_epoch} complete', flush=True)


if __name__ == '__main__':
    main()
