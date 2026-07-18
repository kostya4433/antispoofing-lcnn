import torch

from src.metrics.calculate_eer import compute_eer
from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer


class Trainer(BaseTrainer):
    """
    Trainer class. Defines the logic of batch logging and processing.
    """

    def process_batch(self, batch, metrics: MetricTracker):
        """
        Run batch through the model, compute metrics, compute loss,
        and do training step (during training stage).

        The function expects that criterion aggregates all losses
        (if there are many) into a single one defined in the 'loss' key.

        Args:
            batch (dict): dict-based batch containing the data from
                the dataloader.
            metrics (MetricTracker): MetricTracker object that computes
                and aggregates the metrics. The metrics depend on the type of
                the partition (train or inference).
        Returns:
            batch (dict): dict-based batch containing the data from
                the dataloader (possibly transformed via batch transform),
                model outputs, and losses.
        """
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)  # transform batch on device -- faster

        metric_funcs = self.metrics["inference"]
        if self.is_train:
            metric_funcs = self.metrics["train"]
            self.optimizer.zero_grad()

        outputs = self.model(**batch)
        batch.update(outputs)

        all_losses = self.criterion(**batch)
        batch.update(all_losses)

        if self.is_train:
            batch["loss"].backward()  # sum of all losses is always called loss
            self._clip_grad_norm()
            self.optimizer.step()
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()
        else:
            # accumulate scores over the whole partition:
            # EER cannot be averaged over batches, so we compute it
            # once per epoch over all scores (see _evaluation_epoch)
            scores = batch["logits"][:, 1] - batch["logits"][:, 0]
            self._eval_scores.append(scores.detach().cpu())
            self._eval_labels.append(batch["labels"].detach().cpu())

        # update metrics for each loss (in case of multiple losses)
        for loss_name in self.config.writer.loss_names:
            metrics.update(loss_name, batch[loss_name].item())

        for met in metric_funcs:
            metrics.update(met.name, met(**batch))
        return batch

    def _evaluation_epoch(self, epoch, part, dataloader):
        """
        Evaluate model on the partition after training for an epoch.
        In addition to the base method, computes EER over all scores
        of the partition and logs it.

        Args:
            epoch (int): current training epoch.
            part (str): partition to evaluate on
            dataloader (DataLoader): dataloader for the partition.
        Returns:
            logs (dict): logs that contain the information about evaluation.
        """
        self._eval_scores = []
        self._eval_labels = []

        logs = super()._evaluation_epoch(epoch, part, dataloader)

        scores = torch.cat(self._eval_scores).numpy()
        labels = torch.cat(self._eval_labels).numpy()
        eer, _ = compute_eer(scores[labels == 1], scores[labels == 0])

        logs["EER"] = eer * 100
        # the writer step is already set to the current epoch inside
        # the base method, so we can just log the scalar
        self.writer.add_scalar("EER", eer * 100)

        return logs

    def _log_batch(self, batch_idx, batch, mode="train"):
        """
        Log data from batch. Calls self.writer.add_* to log data
        to the experiment tracker.

        Args:
            batch_idx (int): index of the current batch.
            batch (dict): dict-based batch after going through
                the 'process_batch' function.
            mode (str): train or inference. Defines which logging
                rules to apply.
        """
        # log the spectrogram of the first object in the batch
        spectrogram = batch["data_object"][0].detach().cpu().squeeze(0).flip(0)
        # min-max normalization to get a valid grayscale image
        spectrogram = (spectrogram - spectrogram.min()) / (
            spectrogram.max() - spectrogram.min() + 1e-6
        )
        self.writer.add_image("spectrogram", spectrogram.numpy())
