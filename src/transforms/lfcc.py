import torch
import torchaudio
from torch import nn


class LFCCFeatures(nn.Module):
    """
    LFCC front-end (batch version, can be applied on GPU).

    Computes Linear-Frequency Cepstral Coefficients from a batch of
    waveforms and stacks them with their first- and second-order deltas
    (static + delta + delta-delta). This static+delta+delta-delta LFCC
    is the standard front-end for LCNN on the ASVspoof LA task and
    generalizes to unseen attacks noticeably better than a raw
    log-magnitude spectrogram. Per-utterance CMVN (cepstral mean-variance
    normalization) is applied over time for each coefficient.

    Takes a batch of waveforms (B, L) and returns feature maps of shape
    (B, 1, F, T), where F = 3 * n_lfcc when deltas are used.
    """

    def __init__(
        self,
        sample_rate=16000,
        n_lfcc=20,
        n_fft=512,
        hop_length=256,
        deltas=True,
        eps=1e-6,
    ):
        """
        Args:
            sample_rate (int): audio sample rate (16 kHz for ASVspoof).
            n_lfcc (int): number of cepstral coefficients (static part).
            n_fft (int): FFT size of the internal spectrogram.
            hop_length (int): hop between frames of the internal spectrogram.
            deltas (bool): if True, append delta and delta-delta features,
                tripling the number of coefficients.
            eps (float): small value for numerical stability in CMVN.
        """
        super().__init__()

        self.deltas = deltas
        self.eps = eps

        # n_filter == n_lfcc: a 20-band linear filterbank with 20 kept
        # coefficients, following the ASVspoof LFCC recipe.
        self.lfcc = torchaudio.transforms.LFCC(
            sample_rate=sample_rate,
            n_filter=n_lfcc,
            n_lfcc=n_lfcc,
            speckwargs={"n_fft": n_fft, "hop_length": hop_length, "center": True},
        )

    def forward(self, audio):
        """
        Args:
            audio (Tensor): batch of waveforms (B, L).
        Returns:
            feats (Tensor): feature maps (B, 1, F, T).
        """
        feats = self.lfcc(audio)  # (B, n_lfcc, T)

        if self.deltas:
            d1 = torchaudio.functional.compute_deltas(feats)
            d2 = torchaudio.functional.compute_deltas(d1)
            feats = torch.cat([feats, d1, d2], dim=1)  # (B, 3 * n_lfcc, T)

        # per-utterance CMVN: normalize each coefficient over time
        mean = feats.mean(dim=2, keepdim=True)
        std = feats.std(dim=2, keepdim=True)
        feats = (feats - mean) / (std + self.eps)

        return feats.unsqueeze(1)  # (B, 1, F, T)
