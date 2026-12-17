# Vegetable Image Classification (YZO 201 term project)

A model that recognizes 15 vegetable types from photos. I first designed my own CNN and trained it **from scratch**, with no pretrained weights. That model did not generalize to new conditions, so I moved on to transfer learning. I measured real-world performance on **four separate test sets** that the models never saw during training.

Every decision is based on the course slides (Stanford CS231n, Lectures 1–7) and was made using validation / development sets only. For each final test set, the rules were written to `data/*_esleme.json` with a timestamp before the data was downloaded, and each final test was evaluated **only once**.

📄 **Full report (in Turkish):** [PROJE_RAPORU.pdf](PROJE_RAPORU.pdf)

## Results

**On the dataset's own test split** (Vegetable Image Dataset, 3,000 images):

| Model | Test accuracy |
|---|---|
| SebzeCNN: my own CNN, trained from scratch, 2.4M parameters | 99.52% ± 0.04 (3 seeds) |
| H: ResNet50, backbone fully frozen, only the final layer trained | 99.80% |

**On external data never seen during training:**

| Test set | From-scratch CNN | Transfer learning |
|---|---|---|
| Kaggle, web photos (9 classes), overall accuracy | 41.7% | 67.8% (ResNet18) |
| Bangladesh market photos (15 classes), overall accuracy | 46.1% | 80.6% (H) |
| Swedish grocery store + BanglaVeg (8 + 7 classes), class-balanced | 22.9% | 72.7% (H) |

- 99% on the dataset's own test split says little about real-world performance. On external data, the biggest gain came from switching from training from scratch to transfer learning.
- I also tried deeper networks (ResNet101/152), VGG16, internet-scale pretraining, model ensembles and test-time augmentation. Under the selection rule written in advance, none of them beat H by a meaningful margin.
- The remaining errors come from the training data: it contains only one variety of each vegetable. The model is therefore weak on varieties it never saw, such as purple eggplant, plastic-wrapped long cucumber and short radish.

## Files

| File | Contents |
|---|---|
| `sebze_projesi.py` | All code (training, experiments, external tests, transfer learning, final tests) |
| `PROJE_RAPORU.pdf` / `.docx` / `.md` | Report (Turkish) |
| `sonuclar.json` | All numerical results |
| `data/*_esleme.json` | External test set sources, class mappings and the selection rules written in advance |
| `*.png` | Figures used in the report |
| `sebze_model.pth` | From-scratch SebzeCNN (seed 0) |

Code comments and variable names are in Turkish (*sebze* = vegetable, *sonuçlar* = results, *eşleme* = mapping).

## Running

```bash
pip install -r requirements.txt
python sebze_projesi.py
```

- The image data is not in the repository (13 GB in total). The training data, the Vegetable Image Dataset (searchable on Kaggle by that name; 15 classes, 21,000 images), must be downloaded and placed under `data/Vegetable Images/`. The sources of the external test sets are listed in the report and in the `data/*_esleme.json` files.
- The `CALISTIR` setting at the top of the code lets you run sections separately. Running everything takes about 4.5 hours on an RTX 4060.
- The transfer learning model files are too large for the repository; the code retrains them.

## Datasets

- **Training:** Vegetable Image Dataset (Kaggle)
- **External tests:**
  - Fruits-360 (CC BY-SA 4.0)
  - Kaggle "Fruits and Vegetables Image Recognition" (CC0)
  - "A Comprehensive Image Dataset of Vegetables Grown in Bangladesh" (Mendeley, DOI 10.17632/rtx9ngb68j.2, CC BY 4.0)
  - Grocery Store Dataset (Klasson et al., WACV 2019, MIT)
  - BanglaVeg (Mendeley, DOI 10.17632/b9rvg4f2st.4, CC BY 4.0)

All datasets belong to their respective owners; this repository contains only the code, results and report.
