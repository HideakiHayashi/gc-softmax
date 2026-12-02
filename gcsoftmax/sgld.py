"""Stochastic gradient Langevin dynamics (SGLD) with a replay buffer.

Used to draw samples from the generative part of the model (Eq. 15-16 in the
paper).  The implementation follows JEM (Grathwohl et al., ICLR 2020).
"""

import torch


class SGLDSampler:
    """Short-run SGLD sampler with persistent replay buffer.

    Args:
        img_shape: ``(C, H, W)`` of the input images.
        n_classes: Number of classes (used for class-conditional sampling).
        buffer_size: Number of persistent samples.
        n_steps: Number of Langevin steps per call.
        step_size: Step size of the gradient term (``alpha / 2`` in Eq. 16).
        noise_std: Standard deviation of the injected noise (``epsilon``).
        reinit_freq: Probability of re-initializing a buffer sample from noise.
        device: Device on which the sampling chain runs.
    """

    def __init__(self, img_shape, n_classes, buffer_size=10000, n_steps=20, step_size=0.1,
                 noise_std=0.01, reinit_freq=0.05, device="cpu"):
        self.img_shape = tuple(img_shape)
        self.n_classes = n_classes
        self.buffer_size = buffer_size
        self.n_steps = n_steps
        self.step_size = step_size
        self.noise_std = noise_std
        self.reinit_freq = reinit_freq
        self.device = device
        self.buffer = self.init_random(buffer_size)

    # ------------------------------------------------------------------
    def init_random(self, n):
        return torch.FloatTensor(n, *self.img_shape).uniform_(-1, 1)

    def _sample_init(self, batch_size, y=None):
        """Draw initial points from the buffer (or from noise)."""
        if self.buffer_size == 0:
            return self.init_random(batch_size).to(self.device), None
        if y is None:
            inds = torch.randint(0, self.buffer_size, (batch_size,))
        else:
            # Class-conditional: the buffer is split into n_classes slices.
            per_class = self.buffer_size // self.n_classes
            inds = y.cpu() * per_class + torch.randint(0, per_class, (batch_size,))
        buffer_samples = self.buffer[inds]
        random_samples = self.init_random(batch_size)
        choose_random = (torch.rand(batch_size) < self.reinit_freq).float()
        choose_random = choose_random.view(-1, *([1] * len(self.img_shape)))
        samples = choose_random * random_samples + (1 - choose_random) * buffer_samples
        return samples.to(self.device), inds

    def sample(self, model, batch_size=None, y=None, n_steps=None, update_buffer=True):
        """Run SGLD starting from the replay buffer.

        Args:
            model: A :class:`gcsoftmax.classifier.Classifier` with ``log_px``.
            batch_size: Number of samples (ignored when ``y`` is given).
            y: Optional labels for class-conditional sampling.
            n_steps: Overrides the default number of steps.
            update_buffer: Whether to write the final samples back.
        Returns:
            Detached tensor of samples on ``self.device``.
        """
        n_steps = self.n_steps if n_steps is None else n_steps
        if y is not None:
            batch_size = y.size(0)
        was_training = model.training
        model.eval()
        x_k, inds = self._sample_init(batch_size, y)
        x_k = x_k.requires_grad_(True)
        for _ in range(n_steps):
            grad = torch.autograd.grad(model.log_px(x_k, y=y).sum(), [x_k])[0]
            x_k.data += self.step_size * grad + self.noise_std * torch.randn_like(x_k)
        model.train(was_training)
        samples = x_k.detach()
        if update_buffer and inds is not None:
            self.buffer[inds] = samples.cpu()
        return samples

    # ------------------------------------------------------------------
    def state_dict(self):
        return {"buffer": self.buffer}

    def load_state_dict(self, state):
        # The buffer always lives on the CPU, whatever ``map_location`` was
        # used to load the checkpoint.
        self.buffer = state["buffer"].detach().cpu()
        self.buffer_size = self.buffer.size(0)
