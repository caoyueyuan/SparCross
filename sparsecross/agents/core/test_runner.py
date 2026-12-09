
import os, glob, logging
from tqdm import tqdm

from sparsecross.utils.train_utils import *
from sparsecross.utils.logger import TestLogger
from sparsecross.agents.core.base_runner import BaseRunner


class TestRunner(BaseRunner):
    def __init__(self,
                 load_from=None,
                 logdir=None,
                 log_dir=None,
                 run_name=None,
                 **kwargs
                 ):
        super().__init__(**kwargs)
        ckpt = self.load(load_from)
        self.progress_bar = tqdm(total=self.total_iter)
        if logdir is None:
            logdir = log_dir
        self.setup_logger(ckpt, logdir, run_name)
        self.forward_runner.eval()

    def setup_logger(self, ckpt, logdir, run_name=None):
        if logdir is None:
            logdir = ckpt[:-4]
        else:
            if run_name is not None and run_name != "":
                logdir = os.path.join(logdir, run_name, f'test_{os.path.basename(ckpt)[:-4]}')
            else:
                logdir = os.path.join(logdir, f'test_{os.path.basename(ckpt)[:-4]}')
        self.logger = TestLogger(logdir)
        self.hooks.set_logger(self.logger)

    def load(self, load_from):
        assert load_from is not None, "load path not given."
        assert os.path.exists(load_from), f'resume path does not exist: {load_from}.'
        if os.path.isfile(load_from):
            ckpt = load_from
        else:
            ckpts = glob.glob(os.path.join(load_from, 'epoch*.pth'))
            if len(ckpts) > 0:
                epochs = [int(os.path.basename(ckpt)[5:-4]) for ckpt in ckpts]
                max_idx = epochs.index(max(epochs))
                ckpt = ckpts[max_idx]
            elif os.path.exists(os.path.join(load_from, 'last.pth')):
                ckpt = os.path.join(load_from, 'last.pth')
            else:
                raise IOError('No checkpoint found.')
        logging.info(f"Resuming the model from checkpoint: {ckpt}")
        ckpt_dict = torch.load(ckpt)
        load_model_dict(self.forward_runner, ckpt_dict['model'])
        return ckpt

    def run(self):
        self.hooks(self, 'pre_epoch')
        for data in self.dataloader:
            self.run_itr(data)
        self.progress_bar.close()
        self.hooks(self, 'post_epoch')

    def step(self):
        data = self.next_batch()
        self.run_itr(data)
        if self.iter == self.total_iter:
            self.hooks(self, 'post_epoch')

    def run_itr(self, data):
        # if self.iter > 140:
        #     print('d')
        self.hooks(self, 'pre_iter')
        load_tensors_to_gpu(data)
        self.controller.test_forward(data)
        self.hooks(self, 'post_iter')
        self.iter += 1
        self.progress_bar.update(1)
