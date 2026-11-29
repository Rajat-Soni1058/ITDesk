# ITDesk – IT Support Ticket Classification & Routing System

ITDesk is a Machine Learning-based application that automatically classifies IT support tickets into seven categories using Natural Language Processing (NLP) and suggests the appropriate support team. It uses Python, Scikit-learn, TF-IDF and Streamlit to simplify IT ticket categorization and support request management.

## Project Overview

IT departments receive numerous support requests related to software, file access, user accounts, Microsoft 365 and computer services. Manually categorizing these requests can be time-consuming.

ITDesk uses supervised Machine Learning to analyze an employee's ticket subject and description, predict the relevant IT support category, and suggest the corresponding support team through predefined routing rules.

## Key Features

### 1. IT Support Ticket Classification
- Accepts ticket subject and detailed problem description.
- Performs text preprocessing and feature extraction.
- Uses TF-IDF vectorization to convert text into numerical features.
- Predicts the appropriate category using trained Machine Learning models.
- Supports classification across seven IT support categories.

### 2. Support Team Routing
- Maps predicted ticket categories to corresponding support teams.
- Uses predefined category-to-team mapping.
- Provides routing suggestions based on classification results.

### 3. Interactive Prediction Interface
- Real-time classification of individual IT support tickets.
- Seven representative sample tickets covering the supported categories.
- Editable subject and description fields.
- Displays predicted category and corresponding support team.
- Displays category and priority relative scores.

### 4. Priority Estimation
- Provides an experimental ticket priority estimate.
- Uses High, Medium and Low priority levels.
- Displays a separate priority relative score.

**Note:** Priority labels are generated using predefined keyword-based rules and are not original human-assigned priority labels.

### 5. Model Evaluation Dashboard
- Classification accuracy and evaluation metrics.
- Precision, recall and F1-score.
- Macro and weighted F1-scores.
- Confusion matrix visualization.
- Category-wise performance analysis.
- Machine Learning model comparison.
- Dataset category distribution.

### 6. Project Information
- Dataset information and source.
- Machine Learning methodology.
- Technology stack and project workflow.

## Dataset

**Dataset:** [Classification of IT Support Tickets – Zenodo](https://zenodo.org/records/7648117)

**Author:** Leonardo Santiago Benitez Pereira

**License:** Creative Commons Attribution 4.0 International (CC BY 4.0)

The dataset contains 2,229 IT support ticket records classified by IT professionals.

### Dataset Categories

The classification system supports the following seven categories:

| Category | Description |
|---|---|
| Support General | General IT requests and miscellaneous support operations |
| Fileservice | File-server and shared-folder access operations |
| Software | Software installation and application-related issues |
| O365 | Microsoft 365, Outlook, Skype and Office-related issues |
| Active Directory | User accounts, groups, permissions and directory administration |
| Computer-Services | Computer, printer, scanner and peripheral support |
| Eol | End-of-life system and asset lifecycle operations |

The dataset contains ticket descriptions in English, German, Portuguese and Spanish. However, equal classification performance across languages has not been independently validated.

### Dataset Files

The project uses four original CSV files:

- `X_train.csv` – Training ticket descriptions.
- `X_test.csv` – Testing ticket descriptions.
- `y_train.csv` – Training category labels.
- `y_test.csv` – Testing category labels.

The combined cleaned dataset is generated locally using `load_data.py`.

## Machine Learning Methodology

ITDesk follows a supervised Machine Learning pipeline for multiclass text classification.

### 1. Data Preparation
- Loads and combines ticket descriptions and category labels using Pandas.
- Cleans category labels and removes invalid records.
- Prepares the dataset for model training.

### 2. Text Preprocessing
- Converts text into a consistent format.
- Removes unnecessary text elements and personally identifiable information placeholders.
- Prepares ticket descriptions for feature extraction.

### 3. Feature Extraction
Uses **TF-IDF (Term Frequency–Inverse Document Frequency)** to convert ticket descriptions into numerical feature vectors that Machine Learning algorithms can process.

### 4. Model Training

The project implements and compares three supervised Machine Learning algorithms:

- Logistic Regression
- Linear Support Vector Classifier (Linear SVC)
- Multinomial Naive Bayes

The selected classification model is used for ticket category prediction.

### 5. Model Evaluation

The trained models are evaluated using:

- Accuracy
- Precision
- Recall
- Macro F1-score
- Weighted F1-score
- Confusion Matrix

### 6. Support Team Routing

After predicting the ticket category, the application uses predefined mapping rules to suggest the appropriate support team.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Dataset loading and manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning algorithms and evaluation |
| TF-IDF | Text feature extraction |
| NLP | Text preprocessing and classification |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Joblib | Model serialization and loading |
| Streamlit | Interactive web application |

## Project Structure

```text
ITDesk/
│
├── Data/
│   ├── X_train.csv
│   ├── X_test.csv
│   ├── y_train.csv
│   └── y_test.csv
│
├── models/
│   └── Trained model artifacts
│
├── outputs/
│   └── Model evaluation results and charts
│
├── app.py
├── train.py
├── preprocessor.py
├── load_data.py
├── requirements.txt
├── README.md
└── .gitignore
```

The generated `tickets_clean.csv` file is created locally by `load_data.py` and is not required to be committed to the repository.

## Installation and Setup

### Prerequisites

- Python 3.10 or later.
- Git.
- VS Code or another Python development environment.

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd ITDesk
```

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Prepare the dataset

Download the four original CSV files from:

[Zenodo – Classification of IT Support Tickets](https://zenodo.org/records/7648117)

Place them inside the `Data/` directory.

Run the data preparation script:

```bash
python load_data.py
```

This generates the cleaned dataset required for model training.

### Step 5: Train the Machine Learning models

```bash
python train.py
```

This trains and compares the classification algorithms, evaluates their performance and generates the required model artifacts and evaluation outputs.

### Step 6: Run the Streamlit application

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

## Model Evaluation and Limitations

The project evaluates its classification models using standard classification metrics, including accuracy, precision, recall and F1-score.

Some important dataset limitations include:

- Imbalanced category distribution.
- Overlapping ticket descriptions across certain categories.
- Ambiguity in the Support General category.
- Limited examples in Computer-Services and Eol.
- Duplicate and repeated ticket descriptions across the supplied training and testing datasets.
- Priority labels generated using keyword-based rules rather than human-verified operational priorities.

Because duplicate descriptions occur across the supplied training and testing splits, the existing evaluation results may overestimate performance on genuinely unseen tickets. Duplicate-aware evaluation remains a future improvement.

Relative model scores displayed in the application should not be interpreted as calibrated probabilities.

## Future Improvements

- Duplicate-aware model evaluation.
- Improved classification of underrepresented categories.
- Expansion of accurately labelled IT support ticket examples.
- Better handling of ambiguous ticket descriptions.
- Language-specific performance evaluation.
- Improved model reliability and confidence calibration.

## Dataset Attribution

Leonardo Santiago Benitez Pereira, *Classification of IT Support Tickets*, Zenodo.

https://doi.org/10.5281/zenodo.7648117

Licensed under the Creative Commons Attribution 4.0 International License (CC BY 4.0).

---

**ITDesk – NLP-Based IT Support Ticket Classification & Routing System**