import torch
from torch import nn


class MFM(nn.Module):
    """
    Max-Feature-Map activation.

    Splits the input into two halves along the given dim and takes
    an element-wise maximum. Acts like a learnable competitive
    activation and halves the number of channels/features.
    """

    def __init__(self, dim=1):
        """
        Args:
            dim (int): dimension to split (1 for both conv channels
                and linear features).
        """
        super().__init__()
        self.dim = dim

    def forward(self, x):
        first, second = torch.chunk(x, 2, dim=self.dim)
        return torch.max(first, second)


class LCNN(nn.Module):
    """
    LightCNN (LCNN) for voice anti-spoofing.

    Architecture follows the LCNN from the STC anti-spoofing system:
    conv layers with MFM activations, 1x1 NIN convolutions between them,
    max-pooling and batch normalization. The classifier head is
    FC -> MFM -> Dropout -> BatchNorm -> FC (dropout is placed before
    the final BatchNorm as required).

    The input is a log-magnitude STFT spectrogram of shape
    (batch, 1, n_freq, n_frames).
    """

    def __init__(self, n_class=2, dropout=0.5, input_shape=(1, 513, 251)):
        """
        Args:
            n_class (int): number of classes (2: spoof / bonafide).
            dropout (float): dropout probability in the classifier head.
            input_shape (tuple): shape of a single input spectrogram
                (channels, n_freq, n_frames). Used to infer the size
                of the flattened conv output.
        """
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=5, stride=1, padding=2),
            MFM(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # NIN block 1
            nn.Conv2d(32, 64, kernel_size=1),
            MFM(),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 96, kernel_size=3, padding=1),
            MFM(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(48),
            # NIN block 2
            nn.Conv2d(48, 96, kernel_size=1),
            MFM(),
            nn.BatchNorm2d(48),
            nn.Conv2d(48, 128, kernel_size=3, padding=1),
            MFM(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # NIN block 3
            nn.Conv2d(64, 128, kernel_size=1),
            MFM(),
            nn.BatchNorm2d(64),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            MFM(),
            nn.BatchNorm2d(32),
            # NIN block 4
            nn.Conv2d(32, 64, kernel_size=1),
            MFM(),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            MFM(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # infer the flattened size with a dummy forward pass
        with torch.no_grad():
            dummy = torch.zeros(1, *input_shape)
            n_flat = self.features(dummy).flatten(start_dim=1).shape[1]

        self.classifier = nn.Sequential(
            nn.Linear(n_flat, 160),
            MFM(),
            nn.Dropout(p=dropout),
            nn.BatchNorm1d(80),
            nn.Linear(80, n_class),
        )

    def forward(self, data_object, **batch):
        """
        Args:
            data_object (Tensor): log-spectrograms (B, 1, F, T).
        Returns:
            output (dict): output dict containing logits (B, n_class).
        """
        x = self.features(data_object)
        x = x.flatten(start_dim=1)
        return {"logits": self.classifier(x)}

    def __str__(self):
        """
        Model prints with the number of parameters.
        """
        all_parameters = sum([p.numel() for p in self.parameters()])
        trainable_parameters = sum(
            [p.numel() for p in self.parameters() if p.requires_grad]
        )

        result_info = super().__str__()
        result_info = result_info + f"\nAll parameters: {all_parameters}"
        result_info = result_info + f"\nTrainable parameters: {trainable_parameters}"

        return result_info
