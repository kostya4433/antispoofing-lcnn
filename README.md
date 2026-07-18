# Voice Anti-spoofing with LCNN (ASVspoof 2019 LA)

Homework solution for the Deep Learning mini-course: a countermeasure (CM)
system for voice anti-spoofing, trained on the Logical Access (LA) partition
of the [ASVspoof 2019 dataset](https://www.kaggle.com/datasets/awsaf49/asvpoof-2019-dataset).

The model is **LightCNN (LCNN)** with Max-Feature-Map activations,
following the STC anti-spoofing system. Front-end: log-magnitude STFT
spectrograms. Loss: Cross-Entropy with class weights (the train partition
is imbalanced ~1:9 bonafide to spoof). The main metric is **Equal Error
Rate (EER)**, computed over the whole partition once per epoch.

The code is based on the
[PyTorch Project Template](https://github.com/Blinorot/pytorch_project_template).

## Installation

```bash
# create env (optional)
conda create -n antispoofing python=3.11
conda activate antispoofing

pip install -r requirements.txt
```

On Kaggle, `torch` / `torchaudio` are preinstalled, so it is enough to run:

```bash
pip install hydra-core wandb comet_ml torchmetrics soundfile
```

## Data

Download the [ASVspoof 2019 dataset](https://www.kaggle.com/datasets/awsaf49/asvpoof-2019-dataset)
(or attach it as an input to the Kaggle notebook). Set the path to the `LA`
directory (the one containing `ASVspoof2019_LA_train`, `ASVspoof2019_LA_dev`,
`ASVspoof2019_LA_eval` and `ASVspoof2019_LA_cm_protocols`) via an
environment variable:

```bash
export ASVSPOOF_DATA_DIR=/kaggle/input/asvpoof-2019-dataset/LA/LA
```

(the value above is the default, so on Kaggle you can skip this step).

## How to train

Log in to WandB first (`wandb login`).

Start with the **one-batch test** to make sure the pipeline is correct
(the model should overfit a single batch to ~zero loss and EER):

```bash
python3 train.py -cn=lcnn_onebatch
```

Then run the full training (~30 epochs, about 4-5 hours on a Kaggle P100):

```bash
python3 train.py -cn=lcnn
```

The best checkpoint (by dev EER) is saved to `saved/lcnn/model_best.pth`.

## Inference

To score the eval partition and save the predictions in the grading format
(`utt_id,score` per line, higher score = bonafide):

```bash
python3 inference.py inferencer.csv_name=your_university_email.csv
```

The csv is saved to `data/saved/eval/`. The script also prints the EER
over the eval partition.

## Repository structure

- `src/model/lcnn.py` -- LCNN model with MFM activations
- `src/datasets/asvspoof.py` -- ASVspoof 2019 LA dataset (index from protocols)
- `src/transforms/spectrogram.py` -- STFT front-end (applied on GPU per batch)
- `src/loss/cross_entropy.py` -- weighted Cross-Entropy
- `src/metrics/calculate_eer.py` -- EER computation (provided by the course)
- `src/trainer/` -- training loop with per-epoch EER on dev
- `src/configs/` -- hydra configs (`lcnn`, `lcnn_onebatch`, `inference`)
- `notebooks/kaggle_train.ipynb` -- launcher notebook for Kaggle

## Credits

Based on the [PyTorch Project Template](https://github.com/Blinorot/pytorch_project_template).
EER calculation code is taken from the course repository.

## License

[MIT](LICENSE)
