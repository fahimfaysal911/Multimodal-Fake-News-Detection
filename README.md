<div align="center">

# A Comparative Analysis of Text and Vision-Language Models for Multimodal Fake News Detection

**RoBERTa · BLIP · CLIP · FLAVA · FakeNewsNet · Multimodal Fake News Classification**

![Task](https://img.shields.io/badge/Task-Fake%20News%20Detection-blue)
![Models](https://img.shields.io/badge/Models-RoBERTa%20%7C%20BLIP%20%7C%20CLIP%20%7C%20FLAVA-purple)
![Dataset](https://img.shields.io/badge/Dataset-FakeNewsNet-orange)
![Research](https://img.shields.io/badge/Type-Comparative%20Research-success)

</div>

---

## Overview

This project presents a comparative study of four pretrained transformer and vision-language models for binary fake news detection: **RoBERTa, BLIP, CLIP, and FLAVA**. The study investigates how text-based and multimodal representations perform when classifying news as **Real** or **Fake**.

The research uses the FakeNewsNet dataset and examines both textual information and image–text relationships. RoBERTa is used to represent contextual information from news text, while BLIP, CLIP, and FLAVA are used to process or relate textual and visual information.

The models are evaluated using multiple classification metrics. Particular attention is given to class-wise performance because the prepared dataset contains a substantial imbalance between Real and Fake news samples.

## Key Contributions

- A comparative evaluation of RoBERTa, BLIP, CLIP, and FLAVA within a fake news detection task.
- An evaluation of model performance under class imbalance using accuracy, precision, recall, macro F1-score, confusion matrices, and ROC-AUC.
- An investigation of how text-only and vision-language representations perform when detecting Real and Fake news.

---

## Methodology at a Glance

```mermaid
flowchart TD
    A["FakeNewsNet Dataset"] --> B["Dataset Cleaning"]
    B --> C["URL Accessibility Validation"]
    C --> D["Text Extraction"]
    C --> E["News Image Extraction"]
    D --> F["Text Preprocessing"]
    E --> G["Image Preprocessing"]
    F --> H["Model-specific Inputs"]
    G --> H
    H --> I1["RoBERTa"]
    H --> I2["BLIP"]
    H --> I3["CLIP"]
    H --> I4["FLAVA"]
    I1 --> J["Classification"]
    I2 --> J
    I3 --> J
    I4 --> J
    J --> K["Comparative Evaluation"]
```

The overall workflow includes dataset preparation, exploratory data analysis, model-specific text and image processing, model training or feature extraction, classification, and quantitative evaluation.

---

## 1. Dataset

The study uses **FakeNewsNet**, obtained through the Hugging Face Datasets repository. The dataset is based on the FakeNewsNet resource introduced by Shu et al.

**Dataset source:**  
https://huggingface.co/datasets/rickstello/FakeNewsNet

**Original FakeNewsNet repository:**  
https://github.com/KaiDMML/FakeNewsNet

### Original dataset

The downloaded dataset initially contained **23,196 records** and the following five attributes:

| Attribute | Description |
|---|---|
| `title` | News headline |
| `news_url` | URL of the news article |
| `source_domain` | Publishing domain |
| `tweet_num` | Associated tweet count |
| `real` | Binary class label |

The `real` attribute is used to distinguish Real and Fake news.

### URL validation and cleaned dataset

The article URLs were checked for accessibility. Records that passed the accessibility check were retained, while records that failed were excluded from the validated dataset.

| Description | Records |
|---|---:|
| Original records | 23,196 |
| Records retained after URL validation | Approximately 10,251 |
| Retained proportion | Approximately 44.19% |

The validated dataset was saved as **`valid_dataset`**.

> URL accessibility does not guarantee that the complete article text or its associated image can also be retrieved. Therefore, the number of usable samples may differ between the text-based and multimodal experiments.

### Dataset file

The cleaned dataset is available in the project repository:

[Download `valid_dataset.csv`](https://github.com/fahimfaysal911/Multimodal-Fake-News-Detection/blob/main/valid_dataset.csv)

---

## 2. Data Preprocessing

### 2.1 URL validation

The original news URLs were checked to identify accessible article pages. Records with inaccessible pages were not included in the validated dataset.

### 2.2 Text extraction

The original news headlines were preserved. Article text was extracted from accessible web pages when available and prepared for text classification.

The extracted text is used by RoBERTa and as the textual input for the vision-language models.

### 2.3 Image extraction

Images associated with accessible news articles were collected from the corresponding web pages. The downloaded images were stored separately in Google Drive and used in Google Colab for the multimodal experiments.

Image availability was checked separately from URL accessibility because an accessible article page did not always provide a retrievable image.

### 2.4 Final dataset preparation

The prepared records were organized for model-specific experiments:

- **Text-based experiment:** uses the available news text.
- **Multimodal experiments:** require suitable text–image pairs.

As a result, the number of samples can vary across the four model experiments depending on whether the required input modalities were successfully prepared.

---

## 3. Exploratory Data Analysis and Data Splitting

Exploratory Data Analysis (EDA) was conducted to examine class distribution, text-length profiles, and class imbalance.

The study describes a stratified data split:

| Subset | Proportion | Purpose |
|---|---:|---|
| Training | 70% | Model training and parameter updates |
| Validation | 15% | Monitoring performance and selecting checkpoints |
| Testing | 15% | Final independent evaluation |

The manuscript reports **7,083 records** in the CLIP training-data description, including **61 Fake** and **7,022 Real** records. This demonstrates the strong class imbalance considered in the experiments.

---

## 4. Evaluated Models

Four pretrained architectures are included in the comparative study.

### 4.1 RoBERTa

RoBERTa is used as the text-based model. It processes news text using Byte-Pair Encoding (BPE) tokenization and bidirectional self-attention to obtain contextual text representations for classification.

### 4.2 BLIP

Bootstrapping Language-Image Pre-training (BLIP) is used to process news titles and images. The text and image representations are combined into a feature vector for the classification task.

### 4.3 CLIP

Contrastive Language–Image Pre-training (CLIP) is used to represent news text and images in a shared embedding space. The study uses the pretrained **CLIP ViT-B/32** model.

The text and image embeddings are normalized, and cosine similarity is used to represent their cross-modal consistency. The resulting features are provided to a custom multilayer perceptron (MLP) classifier.

The CLIP classifier uses a sigmoid output and a threshold of 0.5: a probability above 0.5 is classified as Real; otherwise, it is classified as Fake.

### 4.4 FLAVA

Foundational Language and Vision Alignment (FLAVA) uses separate text and vision encoders to process textual tokens and image patches. Its multimodal representations are passed to a custom classification network to distinguish Real and Fake news.

---

## 5. CLIP Training Configuration

The manuscript provides the following training configuration for the CLIP classification network.

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | `1 × 10⁻³` |
| Weight decay | `1 × 10⁻⁴` |
| Batch size | Full batch |
| Epochs | 30 |
| Loss function | Class-weighted Binary Cross-Entropy (`BCEWithLogits`) |
| Dropout | 0.30 after each hidden layer |
| Data split | 70% / 15% / 15% |
| Split strategy | Stratified |
| Random seed | 42 |

Class-weighted loss is used to give greater importance to the minority Fake class. The manuscript describes weighting Fake samples according to the ratio between Real and Fake samples in the training split.

---

## 6. Evaluation Metrics

The study uses multiple metrics to evaluate the four models:

| Metric | Purpose |
|---|---|
| Accuracy | Overall proportion of correct predictions |
| Precision | Correctness of positive predictions |
| Recall | Ability to identify the target class |
| F1-score | Harmonic mean of precision and recall |
| Macro F1-score | Average F1-score across classes |
| Confusion matrix | Summary of correct and incorrect class predictions |
| ROC curve | Relationship between true-positive and false-positive rates |
| ROC-AUC | Overall class-separation ability across thresholds |
| MSE | Mean squared prediction error |
| RMSE | Square root of mean squared error |
| MAE | Mean absolute prediction error |
| R² | Coefficient of determination |

Because the dataset is imbalanced, accuracy is considered alongside class-wise precision, recall, F1-score, confusion matrices, and ROC-AUC.

---

## 7. Comparative Results

The manuscript reports the following comparative results.

| Model | Accuracy | ROC-AUC | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|
| RoBERTa | 75.19% | 0.6089 | 0.4292 | 0.6455 |
| BLIP | 98.98% | 0.5047 | Not reported in the comparative summary | 0.9847 |
| CLIP | **99.06%** | **0.9732** | **0.7199** | **0.9906** |
| FLAVA | 98.30% | 0.9488 | 0.6100 | Not reported in the comparative summary |

### Main observations

- CLIP achieved the highest reported accuracy, ROC-AUC, macro F1, and weighted F1 in the comparative summary.
- FLAVA achieved the second-highest reported ROC-AUC.
- BLIP achieved high accuracy, but its ROC-AUC was close to 0.5, indicating weak class-ranking performance.
- RoBERTa achieved lower overall accuracy and ROC-AUC than the other reported models.
- CLIP's reported Fake-class precision, recall, and F1-score were each 0.4444, showing that its high overall accuracy did not translate into equally strong performance for the minority class.

> **Important:** The manuscript notes that sample counts and input availability differ between experiments. The reported metrics should therefore be interpreted together with each model's classification report and confusion matrix, rather than by accuracy alone. Verify all final metrics against predictions generated on the intended test sets before publication.

---

## 8. Supplementary Error Metrics

The paper also reports supplementary prediction-error measures.

| Metric | RoBERTa | BLIP | CLIP | FLAVA |
|---|---:|---:|---:|---:|
| MSE | 0.1872 | 0.010127 | 0.0075 | 0.01310 |
| RMSE | 0.4326 | 0.100633 | 0.0863 | 0.11444 |
| MAE | 0.3860 | 0.014002 | 0.0095 | 0.02950 |
| R² | -0.0035 | -0.003524 | 0.1796 | -0.20001 |

These metrics provide additional information about prediction errors. They should be considered supplementary to the classification metrics and do not independently establish probability calibration.

---

## 9. Repository Structure

The following is a suggested organization for the project files. Add or rename folders to match the actual notebooks, scripts, and outputs included in the repository.

```text
Multimodal-Fake-News-Detection/
│
├── README.md
│
├── data/
│   ├── valid_dataset.csv
│   └── README.md
│
├── notebooks/
│   ├── roberta_experiment.ipynb
│   ├── blip_experiment.ipynb
│   ├── clip_experiment.ipynb
│   └── flava_experiment.ipynb
│
├── results/
│   ├── figures/
│   ├── confusion_matrices/
│   └── evaluation_metrics/
│
└── docs/
    └── paper.pdf
```

The names above are recommended examples, not a claim that these exact files are already present in the repository. The image collection is stored separately in Google Drive and is not represented as a downloadable folder in this repository.

---

## 10. Reproducibility and Execution

The experiments were conducted using Google Colab, with the prepared image files stored in Google Drive for the multimodal workflows.

A reproducible run should follow the sequence below:

```text
1. Obtain the FakeNewsNet dataset.
2. Validate the news article URLs.
3. Prepare the valid_dataset.
4. Extract available article text.
5. Download and prepare available news images.
6. Organize the text and image inputs for each model.
7. Create the stratified training, validation, and test splits.
8. Run the RoBERTa, BLIP, CLIP, and FLAVA experiments.
9. Generate classification reports and confusion matrices.
10. Compare the evaluation metrics.
```

The exact notebook names, package versions, and execution commands should be added when the corresponding implementation files are included in this repository.

---

## 11. Limitations

The study identifies several limitations:

- The dataset contains a severe imbalance between Real and Fake news.
- The number of usable records differs between experiments because text and image availability is not uniform.
- The experiments rely on a single dataset.
- Hyperparameter tuning is limited.
- A unified learned multimodal fusion framework is not included in the current comparative setup.

Future work may investigate class-weighted and focal losses, multi-dataset and cross-lingual validation, systematic ablation studies, learned multimodal fusion, and explainability methods such as Grad-CAM.

---

## Data Availability

The cleaned dataset used in this study is available in this repository:

[valid_dataset.csv](https://github.com/fahimfaysal911/Multimodal-Fake-News-Detection/blob/main/valid_dataset.csv)

The original FakeNewsNet dataset is available through [Hugging Face Datasets](https://huggingface.co/datasets/rickstello/FakeNewsNet). The article images used in the multimodal experiments were stored separately in Google Drive and are not included in this repository at present. Access to and use of the original dataset are subject to the terms and conditions of the respective source.

---

## References

1. K. Shu, D. Mahudeswaran, S. Wang, D. Lee, and H. Liu, “FakeNewsNet: A data repository with news content, social context, and spatiotemporal information for studying fake news on social media,” *Big Data*, vol. 8, no. 3, pp. 171–188, 2020.
2. Rickstello, “FakeNewsNet,” Hugging Face Datasets, 2024. [Online]. Available: https://huggingface.co/datasets/rickstello/FakeNewsNet

---

<div align="center">

**Text and Vision-Language Models for Multimodal Fake News Detection**

</div>
