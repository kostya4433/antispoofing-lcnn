import random
from pathlib import Path

import torchaudio

from src.datasets.base_dataset import BaseDataset

PROTOCOL_NAMES = {
    "train": "ASVspoof2019.LA.cm.train.trn.txt",
    "dev": "ASVspoof2019.LA.cm.dev.trl.txt",
    "eval": "ASVspoof2019.LA.cm.eval.trl.txt",
}


class ASVspoofLADataset(BaseDataset):
    """
    Logical Access (LA) partition of the ASVspoof 2019 dataset.

    The index is built from the official cm protocol files.
    Labels: 1 - bonafide, 0 - spoof. Audio is cropped / repeat-padded
    to a fixed length so that it can be stacked into a batch.
    """

    def __init__(
        self,
        data_dir,
        part="train",
        audio_len=64000,
        random_crop=True,
        *args,
        **kwargs,
    ):
        """
        Args:
            data_dir (str): path to the LA directory of the dataset
                (the one that contains ASVspoof2019_LA_train, ...,
                ASVspoof2019_LA_cm_protocols).
            part (str): partition name: train, dev or eval.
            audio_len (int): fixed length of audio in samples
                (64000 = 4 seconds at 16 kHz).
            random_crop (bool): if True, take a random crop of long audio
                (used for training). Otherwise take the beginning.
        """
        self.data_dir = Path(data_dir)
        self.audio_len = audio_len
        self.random_crop = random_crop

        index = self._create_index(part)

        super().__init__(index, *args, **kwargs)

    def _create_index(self, part):
        """
        Parse the protocol file and build the index.

        Each protocol line looks like:
            LA_0079 LA_T_1138215 - - bonafide
            LA_0079 LA_T_1271820 - A01 spoof

        Args:
            part (str): partition name: train, dev or eval.
        Returns:
            index (list[dict]): list, containing dict for each element of
                the dataset. The dict has the required metadata information.
        """
        protocol_path = (
            self.data_dir / "ASVspoof2019_LA_cm_protocols" / PROTOCOL_NAMES[part]
        )
        flac_dir = self.data_dir / f"ASVspoof2019_LA_{part}" / "flac"

        index = []
        with open(protocol_path) as f:
            for line in f:
                _, utt_id, _, _, label = line.strip().split()
                index.append(
                    {
                        "path": str(flac_dir / f"{utt_id}.flac"),
                        "utt_id": utt_id,
                        "label": 1 if label == "bonafide" else 0,
                    }
                )
        return index

    def __getitem__(self, ind):
        """
        Load audio and combine it with the metadata into a dict.

        Args:
            ind (int): index in the self.index list.
        Returns:
            instance_data (dict): dict, containing instance
                (a single dataset element).
        """
        entry = self._index[ind]
        audio = self.load_object(entry["path"])

        instance_data = {
            "data_object": audio,
            "labels": entry["label"],
            "utt_id": entry["utt_id"],
        }
        instance_data = self.preprocess_data(instance_data)

        return instance_data

    def load_object(self, path):
        """
        Load audio from disk and fix its length.

        Short recordings are repeated until they fit audio_len,
        long ones are cropped (randomly for train).

        Args:
            path (str): path to the flac file.
        Returns:
            audio (Tensor): 1D waveform of length audio_len.
        """
        audio, _ = torchaudio.load(path)
        audio = audio[0]  # mono

        if audio.shape[0] < self.audio_len:
            n_repeats = self.audio_len // audio.shape[0] + 1
            audio = audio.repeat(n_repeats)

        if audio.shape[0] > self.audio_len:
            if self.random_crop:
                start = random.randint(0, audio.shape[0] - self.audio_len)
            else:
                start = 0
            audio = audio[start : start + self.audio_len]

        return audio
