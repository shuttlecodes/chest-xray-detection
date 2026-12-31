# Chest X-ray disease detection

This project compares logistic regression, an RBF-kernel SVM, a multi-layer perceptron (MLP) and a ResNet-18 at flagging 14 conditions in the [NIH ChestX-ray14 dataset](https://www.kaggle.com/datasets/nih-chest-xrays/data) (112,120 X-rays from 30,805 patients).

Results: Simpler models cannot keep up with a convolutional network at reading chest X-rays: the ResNet-18 scored highest on every condition. It started from ImageNet weights and saw larger images than the other models.

This was the final project for SYDE 522 at the University of Waterloo.

## Results

Test-set averages over the 14 conditions, as mean ± 95% confidence interval over 5 seeds:

| Model | Input | AUROC | PR-AUC | F1 | Specificity* |
|---|---|---|---|---|---|
| Logistic regression | 64×64, PCA | 0.634 ± 0.001 | 0.115 ± 0.000 | 0.167 ± 0.003 | 0.317 ± 0.019 |
| SVM (RBF) | 64×64, PCA | 0.632 ± 0.005 | 0.116 ± 0.001 | 0.167 ± 0.004 | 0.304 ± 0.011 |
| MLP | 64×64 | 0.657 ± 0.012 | 0.134 ± 0.004 | 0.185 ± 0.004 | 0.330 ± 0.034 |
| ResNet-18 | 224×224 | **0.767 ± 0.007** | **0.214 ± 0.006** | **0.264 ± 0.007** | **0.483 ± 0.034** |

\* At the threshold that reached 80% sensitivity on the validation set.

<img src="figures/auroc_by_finding.png" width="480" alt="Test AUROC of each model on each of the 14 conditions">

## Method

- **Splits:** the dataset's official test set (25,596 images) is used only for the final evaluation. The remaining images are split by patient into 90% training and 10% validation, with a new split for each seed.
- **Sweeps:** three parameters per model, varied one at a time. That gives 25 configurations, each run with 5 seeds (125 runs).
- **Selection:** the best configuration and all decision thresholds are chosen on validation data.

## Limitations

- The ResNet-18 differs from the other models in both architecture and image size, so the results don't separate the two effects.
- To fit a free Colab GPU, each ResNet-18 run used 25,000 training images and at most 6 epochs, and was still improving when it stopped. Each SVM used 20,000 images.
- The labels were extracted automatically from radiology reports and contain errors. The scores measure agreement with those labels, not diagnostic accuracy.

## Running it

You need Python 3.10+, Linux or macOS, and a GPU for the ResNet-18. On Colab, use [`notebooks/colab.ipynb`](notebooks/colab.ipynb).

```bash
pip install -r requirements.txt
python prepare_data.py          # downloads 42 GB, keeps about 6 GB of resized images
python train.py                 # all models, or name some: python train.py mlp cnn
python summarize.py             # tables and figures
```

Each run is saved as it finishes, so `train.py` picks up where it left off if interrupted. For a quick check, add `--budget smoke` to `train.py` and `summarize.py`.

The SVM uses [RAPIDS cuML](https://docs.rapids.ai/install) if it is installed. Without it, the SVM runs on the CPU with 5,000 training images, so its scores will differ from the table.

## Code

```
prepare_data.py      download and resize the images
train.py             run the parameter sweeps
summarize.py         pick the best configurations, make tables and figures
cxr/
  config.py          sweep values and run sizes
  preprocess.py      zip of PNGs to arrays
  data.py            labels and patient-level splits
  metrics.py         thresholds, test metrics, confidence intervals
  experiment.py      runs and saves each configuration
  results.py         loads runs and builds tables
  figures.py         plots
  models/            logistic regression, SVM, MLP, ResNet-18
```
