"""Data order of the cloth_sim runs (train_core.py).

The order of one epoch is a function of (data seed, epoch) only: torch.randperm(n) from a generator seeded with seed * 1,000,003 + epoch. It does not depend on any other
random number draw, on the number of processes, or on whether the run was stopped and resumed. The permutation is cut into global batches of G = per_rank_batch * world_size
indices (the last n % G indices of the epoch are dropped, as drop_last); rank r takes the slice [r * B, (r + 1) * B) of every global batch (B = per_rank_batch). So a run with
2 processes of batch B and a run with 1 process of batch 2B see the same global batch in every step, and a resumed epoch skips the first `skip` global batches of the same order.
"""
import torch
from torch.utils.data import Sampler


def epoch_permutation(n, seed, epoch):
    g = torch.Generator()
    g.manual_seed(int(seed) * 1_000_003 + int(epoch))
    return torch.randperm(n, generator=g)


class ShardedEpochBatches(Sampler):
    """batch sampler: yields the dataset indices (a list of per_rank_batch ints) of this rank for the steps skip .. batches_per_epoch - 1 of the epoch set by set_epoch"""

    def __init__(self, n, per_rank_batch, world_size=1, rank=0, seed=0):
        super().__init__()
        assert 0 <= rank < world_size
        self.n, self.B, self.world, self.rank, self.seed = n, per_rank_batch, world_size, rank, seed
        self.global_batch = per_rank_batch * world_size
        self.batches_per_epoch = n // self.global_batch
        if self.batches_per_epoch == 0:
            raise ValueError(f"{n} sequences are fewer than one global batch ({self.global_batch})")
        self.epoch, self.skip = 0, 0
        self._perm = {}

    def set_epoch(self, epoch, skip=0):
        assert 0 <= skip <= self.batches_per_epoch
        self.epoch, self.skip = int(epoch), int(skip)

    def permutation(self, epoch):
        if epoch not in self._perm:
            self._perm = {epoch: epoch_permutation(self.n, self.seed, epoch)}      # one epoch kept
        return self._perm[epoch]

    def batch_indices(self, epoch, step, rank=None):
        """the dataset indices of `rank` (default this rank) in step `step` of `epoch`"""
        r = self.rank if rank is None else rank
        lo = step * self.global_batch + r * self.B
        return self.permutation(epoch)[lo:lo + self.B].tolist()

    def __iter__(self):
        perm = self.permutation(self.epoch)
        for step in range(self.skip, self.batches_per_epoch):
            lo = step * self.global_batch + self.rank * self.B
            yield perm[lo:lo + self.B].tolist()

    def __len__(self):
        return self.batches_per_epoch - self.skip
