import hashlib
import json
import math

import numpy as np


class FramewiseRelativeNoise:
    """One mixture draw per window, independent original-protocol frame errors.

    This context must enclose DataLoader construction and iteration. Workers
    are recreated each epoch, inheriting the updated epoch before __getitem__.
    The native loader composes T_coop_to_ego @ Delta and keeps ego unchanged.
    """
    def __init__(self, seed):
        self.seed, self.epoch, self.endpoint = int(seed), 1, 0

    def _seed(self, *parts):
        token = json.dumps([self.seed, self.epoch, *parts]).encode()
        return int.from_bytes(hashlib.sha256(token).digest()[:8], 'little')

    def window_is_clean(self, endpoint):
        return self._seed(int(endpoint), 'clean-window') / 2**64 < .5

    def error(self, endpoint, scene, frame, agent):
        if self.window_is_clean(endpoint):
            return np.zeros(3, dtype=np.float64)
        rng = np.random.default_rng(self._seed(int(endpoint), str(scene), str(frame), str(agent), 'relative-noise'))
        return rng.normal(size=3) * np.array([.5, .5, math.radians(.5)])

    def __enter__(self):
        from sparsecross.dataset.temporal_cosense_dataset import TemporalCosenseDataset
        from sparsecross.dataset.pipeline.loading import LoadAnnotations
        self.original_item = TemporalCosenseDataset.__getitem__
        self.original_load = LoadAnnotations._load_essential
        def item(dataset, index):
            if dataset.mode != 'train':
                raise ValueError('training noise cannot handle evaluation data')
            self.endpoint = int(index)
            return self.original_item(dataset, index)
        def load(loader, data):
            if loader.loc_err is not None or loader.loc_err_mix_ratio != 0:
                raise ValueError('disable loader noise/mixing to prevent double sampling')
            saved = data['loc_err']
            errors = np.zeros((len(data['valid_agent_ids']), 3))
            for i, agent in enumerate(data['valid_agent_ids']):
                if i:
                    errors[i] = self.error(self.endpoint, data.get('scenario', ''), data['frame'], agent)
            data['loc_err'] = errors
            try:
                return self.original_load(loader, data)
            finally:
                data['loc_err'] = saved
        TemporalCosenseDataset.__getitem__, LoadAnnotations._load_essential = item, load
        return self

    def __exit__(self, *exception):
        from sparsecross.dataset.temporal_cosense_dataset import TemporalCosenseDataset
        from sparsecross.dataset.pipeline.loading import LoadAnnotations
        TemporalCosenseDataset.__getitem__ = self.original_item
        LoadAnnotations._load_essential = self.original_load


def learning_rate(epoch):
    if not 1 <= epoch <= 9:
        raise ValueError('training budget is nine epochs')
    return 1e-4 if epoch <= 5 else 3e-5 if epoch <= 8 else 1e-5


