<div align="center">

# A Comparative Analysis of Text and Vision-Language Models for Multimodal Fake News Detection

**RoBERTa · BLIP · CLIP · FLAVA · FakeNewsNet**

![Task](https://img.shields.io/badge/Task-Fake%20News%20Detection-blue)
![Models](https://img.shields.io/badge/Models-RoBERTa%20%7C%20BLIP%20%7C%20CLIP%20%7C%20FLAVA-purple)
![Dataset](https://img.shields.io/badge/Dataset-FakeNewsNet-orange)
![Framework](https://img.shields.io/badge/Framework-PyTorch-red)

</div>

---

## Overview

This repository contains the code and dataset used in a comparative study of four pretrained models for fake news detection: **RoBERTa, BLIP, CLIP, and FLAVA**. The task is binary classification of news as **Real** or **Fake**.

RoBERTa is used for text-based classification. BLIP, CLIP, and FLAVA are used to process textual and visual information. The experiments include data preparation, model training or feature extraction, and evaluation using classification metrics.

## Repository Structure

The following structure reflects the files included in this repository:

```text
Multimodal-Fake-News-Detection/
│
├── Codes/
│   ├── Blip Model.py
│   ├── FLava Model.zip
│   ├── clip-model.ipynb
│   └── robarta model.ipynb
│
├── Data/
│   └── valid_dataset.csv
│
└── README.md
```

### File descriptions

| File | Description |
|---|---|
| `Codes/Blip Model.py` | Colab-exported Python script for the BLIP experiment. It includes dataset handling, image retrieval, BLIP feature processing, training, and evaluation. |
| `Codes/FLava Model.zip` | Archive containing the FLAVA notebooks and a copy of `valid_dataset.csv`. |
| `Codes/clip-model.ipynb` | CLIP workflow, including article image scraping, image downloading, CLIP embedding extraction, and MLP classification. |
| `Codes/robarta model.ipynb` | RoBERTa text-classification notebook. The filename is kept as it appears in the repository. |
| `Data/valid_dataset.csv` | URL-validated FakeNewsNet dataset used as a project data file. |

The repository does not currently include the downloaded article-image collection or trained model checkpoint files. Some notebooks create or expect these files in Google Drive or a Kaggle working directory.

---

## Dataset

The project uses the FakeNewsNet dataset.

- **Hugging Face dataset:** https://huggingface.co/datasets/rickstello/FakeNewsNet
- **Original FakeNewsNet repository:** https://github.com/KaiDMML/FakeNewsNet

The repository's `Data/valid_dataset.csv` contains **10,251 rows** and the following columns:

| Column | Description |
|---|---|
| `title` | News headline |
| `news_url` | URL of the news article |
| `source_domain` | Domain of the news source |
| `tweet_num` | Associated tweet count |
| `real` | Binary class label |

The CSV currently contains the following label values:

| `real` value | Number of records |
|---|---:|
| `0` | 172 |
| `1` | 10,079 |
| **Total** | **10,251** |

**Important:** The exact semantic mapping of `0` and `1` should be checked consistently in each experiment before interpreting class-wise metrics. The BLIP script maps `0` to Real and `1` to Fake. Other notebooks contain their own label handling and should be checked before comparing results.

The dataset is strongly imbalanced. Therefore, accuracy should not be interpreted alone; class-wise precision, recall, F1-score, confusion matrices, and ROC-AUC are also important.

---

## Workflow

The project workflows vary by model and execution environment. In general, they involve:

1. Loading the prepared FakeNewsNet CSV.
2. Preparing text and, where required, retrieving article content and images.
3. Processing the inputs with the relevant pretrained model.
4. Training or evaluating a classification component.
5. Generating classification metrics and plots.

---

## Model Implementations

### 1. BLIP

**File:** `Codes/Blip Model.py`

The script uses the Hugging Face model `Salesforce/blip-itm-base-coco` through `BlipProcessor` and `BlipModel`.

The script:
- Installs its Python dependencies in the notebook environment.
- Loads a dataset file through a configured Google Drive download link.
- normalizes column names and converts labels into numeric values.
- Retrieves image URLs from article pages, including Open Graph and Twitter image metadata.
- Downloads and preprocesses images at a target size of 384 pixels.
- Uses a blank image as a fallback when an article image cannot be downloaded.
- Builds data loaders with a batch size of 4.
- Trains for up to 30 epochs.
- Evaluates predictions using classification reports, a confusion matrix, ROC-AUC, and text–image similarity analysis.
- Saves model checkpoints during training.

The script uses PyTorch and Transformers. It also uses libraries including pandas, NumPy, scikit-learn, Pillow, Beautiful Soup, requests, tqdm, matplotlib, and seaborn.

### 2. FLAVA

**File:** `Codes/FLava Model.zip`

The archive contains these notebooks:

```text
Thesis/
├── FakeNewsDT.ipynb
├── FakeNewsDT_Part1_Independent.ipynb
├── FakeNewsDT_Part2_Independent.ipynb
└── valid_dataset.csv
```

The FLAVA notebooks use the pretrained model `facebook/flava-full` with `FlavaProcessor` and `FlavaModel`.

The implementation:
- Loads the dataset and prepares article text and image inputs.
- Uses a stratified 70% / 15% / 15% train, validation, and test split.
- Creates data loaders with a batch size of 4.
- Uses FLAVA multimodal embeddings as input to a custom neural-network classifier.
- Includes training and validation loops, checkpoint saving, and test evaluation.
- Produces confusion-matrix, training/validation-curve, ROC, and regression-style metric outputs.

The archive includes both a main notebook and notebooks separated into independent parts. The notebooks use Google Drive paths for the dataset, images, processed data, and model checkpoints. These paths must be updated to match the user's own Google Drive folders before execution.

### 3. CLIP

**File:** `Codes/clip-model.ipynb`

The notebook uses `openai/clip-vit-base-patch32` through `CLIPModel` and `CLIPProcessor`.

The workflow includes:
- Loading `valid_dataset.csv` from a Kaggle input path.
- Retrieving article images and short text descriptions from web pages.
- Downloading images and recording their local paths and scraping status.
- Saving intermediate scraping results and a final CSV file.
- Filtering to records with successfully downloaded and readable images.
- Extracting image and text embeddings with CLIP.
- Normalizing the embeddings and calculating cosine similarity.
- Concatenating image embeddings, text embeddings, and the similarity score.
- Training an MLP classifier with a class-weighted binary loss using stratified cross-validation.
- Saving extracted embeddings and evaluating classification performance.

The notebook uses Kaggle working-directory paths such as `/kaggle/input` and `/kaggle/working`. These paths need to be adapted if the notebook is run outside Kaggle.

### 4. RoBERTa

**File:** `Codes/robarta model.ipynb`

The notebook uses `roberta-base` with the Hugging Face Transformers library for text classification.

The implementation:
- Loads a CSV dataset and selects the `title` and `real` columns.
- Removes rows with missing values.
- Tokenizes the news titles using `RobertaTokenizer`, with truncation and a maximum sequence length of 128.
- Uses `RobertaForSequenceClassification` with two output labels.
- Fine-tunes the model using the Transformers `Trainer` API.
- Includes classification reports, confusion matrices, and ROC-AUC evaluation.

The notebook currently refers to a Google Drive file named `FakeNewsNet.csv` at `/content/drive/MyDrive/thesis/FakeNewsNet.csv`. This is not the same path as the repository file `Data/valid_dataset.csv`. Update the notebook's data-loading cells if you intend to use the CSV included in this repository.

---

## Execution Notes

The implementations were prepared for hosted notebook environments and do not all use the same paths or data-loading procedure.

| Model | Main execution environment/path visible in code | Data or asset requirement |
|---|---|---|
| BLIP | Google Colab / Google Drive | Configured Google Drive dataset link; article images are retrieved by the script. |
| FLAVA | Google Colab / Google Drive | Dataset, image files, and output directories in Google Drive. |
| CLIP | Kaggle | Kaggle input dataset and a writable `/kaggle/working` directory for downloaded images and generated files. |
| RoBERTa | Google Colab / Google Drive | Currently expects `FakeNewsNet.csv` in the specified Drive folder. |

Before running an implementation:

1. Open the corresponding notebook or Python script in its intended environment.
2. Check and update the dataset and image paths.
3. Install the dependencies used by that implementation.
4. Make sure the required dataset and image files are accessible.
5. Run the cells or script in order.

The repository does not provide one universal command that runs all four experiments. Each model implementation has its own setup and data requirements.

## Main Libraries

The code uses the following libraries and frameworks in different combinations:

- Python
- PyTorch
- Hugging Face Transformers
- scikit-learn
- pandas and NumPy
- Pillow
- Beautiful Soup and requests
- tqdm
- matplotlib and seaborn
- torchvision (used in the RoBERTa notebook's imports)

Install the packages required by the specific implementation you plan to run. The BLIP, FLAVA, and CLIP implementations include installation commands or package imports in their respective files. The RoBERTa notebook also includes a package installation cell.

---

## Evaluation

The implementations include several of the following evaluation methods:

- Accuracy
- Precision
- Recall
- F1-score
- Classification report
- Confusion matrix
- ROC curve and ROC-AUC
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- R² score

Not every implementation calculates every metric in the same way. In particular, the label mapping, input subset, data split, and evaluation setup should be verified before comparing model results.

## Results Reported in the Research Paper

The research paper reports the following comparative results:

| Model | Accuracy | ROC-AUC | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|
| RoBERTa | 75.19% | 0.6089 | 0.4292 | 0.6455 |
| BLIP | 98.98% | 0.5047 | Not reported in the comparative summary | 0.9847 |
| CLIP | 99.06% | 0.9732 | 0.7199 | 0.9906 |
| FLAVA | 98.30% | 0.9488 | 0.6100 | Not reported in the comparative summary |

These are the results reported in the manuscript, not a guarantee that the notebooks will reproduce the same values without the same data, paths, checkpoints, preprocessing, and evaluation configuration. The experiments may use different usable samples because the models have different input requirements.

The reported CLIP Fake-class precision, recall, and F1-score are each 0.4444. This is an example of why class-wise results matter when the dataset is imbalanced.

---

## Reproducibility and Limitations

- The four implementations do not currently share a single standardized data-loading pipeline.
- The notebooks use different file paths and execution environments (Google Colab and Kaggle).
- The RoBERTa notebook currently points to a separate `FakeNewsNet.csv` file in Google Drive.
- Article images and some intermediate processed files are stored or expected outside this GitHub repository.
- The FLAVA archive contains a copy of the dataset in addition to the CSV under `Data/`.
- Trained checkpoints and all downloaded images are not included as top-level repository assets.
- Results should be compared only after confirming consistent label definitions, data splits, and test samples.

---

## References

1. FakeNewsNet dataset: https://huggingface.co/datasets/rickstello/FakeNewsNet
2. Original FakeNewsNet project: https://github.com/KaiDMML/FakeNewsNet
3. RoBERTa: https://huggingface.co/FacebookAI/roberta-base
4. BLIP: https://huggingface.co/Salesforce/blip-itm-base-coco
5. CLIP: https://huggingface.co/openai/clip-vit-base-patch32
6. FLAVA: https://huggingface.co/facebook/flava-full

---

## Author

**MD. Faysal Mahmud Fahim**  
GitHub: https://github.com/fahimfaysal911

For research context and the full methodology, please refer to the associated research paper:

**A Comparative Analysis of Text and Vision-Language Models for Multimodal Fake News Detection**
