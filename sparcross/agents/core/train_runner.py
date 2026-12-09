import os, glob, logging
import time
from datetime import datetime
from itertools import islice

from torch.nn.parallel import DistributedDataParallel as DDP

from sparcross.agents.core.gradient_accumulation import (
    build_accumulation_schedule,
)
from sparcross.utils.train_utils import *
from sparcross.utils.lr_scheduler import build_lr_scheduler
from sparcross.utils.logger import LogMeter
from sparcross.utils.misc import ensure_dir
from sparcross.agents.core.base_runner import BaseRunner
from sparcross.agents.utils.deco import save_ckpt_on_error

import torch
import torch.multiprocessing as mp

try:
    mp.set_sharing_strategy('file_system')
except RuntimeError:
    pass

class TrainRunner(BaseRunner):
    def __init__(self,
                 max_epoch,
                 optimizer,
                 lr_scheduler,
                 grad_accum_steps=1,
                 gpus=0,
                 resume_from=None,
                 load_from=None,
                 run_name='default',
                 log_dir='work_dir',
                 use_wandb=False,
                 debug=False,
                 **kwargs
                 ):
        super().__init__(**kwargs)
        accumulation = build_accumulation_schedule(
            len(self.dataloader), grad_accum_steps
        )
        self.grad_accum_steps = accumulation.grad_accum_steps
        self.raw_total_iter = accumulation.raw_micro_batches
        self.total_iter = accumulation.usable_micro_batches
        self.optimizer_steps_per_epoch = accumulation.optimizer_steps
        self.optimizer_updates = 0
        self.optimizer_step = 0
        self.gpus = gpus
        self.gpu_id = 0
        self.dist = False
        self.debug = debug
        if gpus > 0:
            self.gpu_id = int(os.environ.get("LOCAL_RANK", 0))
            self.forward_runner.to_gpu(self.gpu_id)

            import torch.distributed as dist
            # 只有当确实启动了分布式环境时，才使用 DDP
            if dist.is_available() and dist.is_initialized():
                self.dist = True
                self.forward_runner = DDP(self.forward_runner, device_ids=[self.gpu_id])
            else:
                # 单卡模式：不设为分布式，不包裹 DDP
                self.dist = False
                print(f"检测到单显卡运行，已跳过 DDP 初始化。使用 GPU: {self.gpu_id}")
        self.optimizer = build_optimizer(self.forward_runner, optimizer)
        self.lr_scheduler = build_lr_scheduler(
            self.optimizer,
            lr_scheduler,
            self.optimizer_steps_per_epoch,
        )
        self.total_epochs = max_epoch
        self.epoch_offset = 0
        self.start_epoch = 1

        self.resume(resume_from, load_from)
        self.optimizer_step = (
            (self.start_epoch - 1) * self.optimizer_steps_per_epoch
        )
        self.setup_logger(resume_from, run_name, log_dir, use_wandb)

    def setup_logger(self, resume_from, run_name, log_dir, use_wandb):
        if resume_from is not None:
            if os.path.isfile(resume_from):
                log_path = os.path.dirname(resume_from)
            else:
                log_path = resume_from
        else:
            now = datetime.now().strftime('%m-%d-%H-%M-%S')
            run_name = run_name + '_' + now
            log_path = os.path.join(log_dir, run_name)
            ensure_dir(log_path)
        wandb_project_name = run_name if use_wandb else None
        self.logger = LogMeter(self.total_iter, log_path, log_every=self.log_every,
                               wandb_project=wandb_project_name)

    def _restore_resume_training_state(self, checkpoint):
        required_keys = ("epoch", "optimizer", "lr_scheduler")
        missing_keys = [
            key for key in required_keys if key not in checkpoint
        ]
        if missing_keys:
            missing = ", ".join(missing_keys)
            raise KeyError(
                f"Strict resume checkpoint is missing: {missing}"
            )

        try:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
        except Exception as exc:
            raise RuntimeError(
                "Failed to restore optimizer state for strict resume"
            ) from exc

        try:
            self.lr_scheduler.load_state_dict(
                checkpoint["lr_scheduler"]
            )
        except Exception as exc:
            raise RuntimeError(
                "Failed to restore lr_scheduler state for strict resume"
            ) from exc

        self.start_epoch = checkpoint["epoch"] + 1
        self.epoch = self.start_epoch

    def resume(self, resume_from, load_from):
        if resume_from is not None or load_from is not None:
            load_path = resume_from if resume_from is not None else load_from
            assert os.path.exists(load_path), f'resume/load path does not exist: {resume_from}.'
            if os.path.isdir(load_path):
                ckpts = glob.glob(os.path.join(load_path, 'epoch*.pth'))
                if len(ckpts) > 0:
                    epochs = [int(os.path.basename(ckpt)[5:-4]) for ckpt in ckpts]
                    max_idx = epochs.index(max(epochs))
                    ckpt = ckpts[max_idx]
                elif os.path.exists(os.path.join(load_path, 'last.pth')):
                    ckpt = os.path.join(load_path, 'last.pth')
                else:
                    raise IOError(f'No checkpoint found in directory {load_path}.')
            elif os.path.isfile(load_path):
                ckpt = load_path
            else:
                raise IOError(f'Failed to load checkpoint from {load_path}.')
            logging.info(f"Resuming the model from checkpoint: {ckpt}")
            ckpt = torch.load(ckpt)
            load_model_dict(self.forward_runner, ckpt['model'], self.dist)
            if resume_from is not None:
                self._restore_resume_training_state(ckpt)

    def run(self):
        with torch.autograd.set_detect_anomaly(self.debug):
            for i in range(self.start_epoch, self.total_epochs + 1):
                self.hooks(self, 'pre_epoch')
                self.run_epoch()
                self.hooks(self, 'post_epoch')
                self.lr_scheduler.step_epoch(i)
                self.epoch += 1
                self.iter = 1

    def step(self):
        data = self.next_batch()
        self.run_itr(data)

    def run_epoch(self):
        if self.dist:
            self.dataloader.sampler.set_epoch(self.epoch)

        end = time.time()

        for i, data in enumerate(
                islice(self.dataloader, self.total_iter)):
            data_time = time.time() - end

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            iter_start = time.time()

            self.hooks(self, 'pre_iter')
            self.run_itr(data)
            self.hooks(self, 'post_iter')

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            train_time = time.time() - iter_start

            if i < 20:
                print(f"[iter {i}] data_time={data_time:.4f}s, train_time={train_time:.4f}s")

            end = time.time()

    @save_ckpt_on_error
    def run_itr(self, data):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.time()

        load_tensors_to_gpu(data, self.gpu_id)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.time()

        is_window_start = (
            (self.iter - 1) % self.grad_accum_steps == 0
        )
        is_update_boundary = (
            self.iter % self.grad_accum_steps == 0
        )
        if is_window_start:
            self.optimizer.zero_grad()

        total_loss, loss_dict = self.controller.train_forward(
            data, epoch=self.epoch, itr=self.iter, gpu_id=self.gpu_id)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t2 = time.time()

        (total_loss / self.grad_accum_steps).backward()

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t3 = time.time()

        if is_update_boundary:
            grad_norm = clip_grads(self.controller.parameters)
            loss_dict['grad_norm'] = grad_norm
            self.optimizer.step()
            self.optimizer_updates += 1
            self.optimizer_step += 1
            self.lr_scheduler.step_itr(self.optimizer_step)
            loss_dict['optimizer_step'] = self.optimizer_step

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t4 = time.time()

        if self.iter <= 20:
            print(
                f"[itr {self.iter}] "
                f"to_gpu={t1 - t0:.4f}s, "
                f"forward={t2 - t1:.4f}s, "
                f"backward={t3 - t2:.4f}s, "
                f"opt_step={t4 - t3:.4f}s"
                f", optimizer_update={is_update_boundary}"
            )

        if self.logger is not None and self.gpu_id == 0:
            rec_lr = self.lr_scheduler.get_last_lr()[0]
            self.logger.log(self.epoch_offset + self.epoch, self.iter, rec_lr, **loss_dict)

        del data
        self.iter += 1
