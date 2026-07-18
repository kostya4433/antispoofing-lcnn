import torch
from torch import nn


class LogSpectrogram(nn.Module):
    """
    STFT front-end (batch version, can be applied on GPU).

    Takes a batch of waveforms (B, L) and returns log-magnitude
    spectrograms (B, 1, n_fft // 2 + 1, n_frames). Each spectrogram
    is normalized to zero mean and unit variance.
    """

    def __init__(self, n_fft=1024, hop_length=256, eps=1e-6, normalize=True):
        """
        Args:
            n_fft (int): FFT size.
            hop_length (int): hop between STFT frames.
            eps (float): small value to avoid log(0).
            normalize (bool): if True, normalize each spectrogram
                to zero mean and unit variance.
        """
        super().__init__()

        self.n_fft = n_fft
        self.hop_length = hop_length
        self.eps = eps
        self.normalize = normalize

        # buffer moves to GPU together with the module
        self.register_buffer("window", torch.hann_window(n_fft))

    def forward(self, audio):
        """
        Args:
            audio (Tensor): batch of waveforms (B, L).
        Returns:
            log_spec (Tensor): log-spectrograms (B, 1, F, T).
        """
        spec = torch.stft(
            audio,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self.window,
            return_complex=True,
        )
        log_spec = torch.log(spec.abs() + self.eps)

        if self.normalize:
            mean = log_spec.mean(dim=(1, 2), keepdim=True)
            std = log_spec.std(dim=(1, 2), keepdim=True)
            log_spec = (log_spec - mean) / (std + self.eps)

        return log_spec.unsqueeze(1)
