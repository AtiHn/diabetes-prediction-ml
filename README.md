# Diabetes Prediction Using Machine Learning

## Overview
A comparative study of machine learning algorithms
for diabetes prediction.

## Data Preprocessing
- Handling invalid zero values
- Median imputation
- Stratified train-test split (80/20)
- Feature standardization

## Machine Learning Models
- Dummy Classifier (Baseline)
- Gaussian Naive Bayes
- K-Nearest Neighbors
- Decision Tree
- Random Forest
- Support Vector Machine
- Logistic Regression
- Artificial Neural Network (MLP)

## Evaluation Metrics
- Accuracy
- Recall
- Precision

## Technologies
- Python
- NumPy
- Pandas
- Scikit-learn

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```
## Experimental Results

The models were evaluated on a held-out test set
using accuracy, recall, and precision.

| Model | Accuracy | Recall | Precision |
|---|---:|---:|---:|
| Dummy Classifier (Baseline) | 64.94% | 0.00% | 0.00% |
| Gaussian Naive Bayes | 70.13% | **62.96%** | 56.67% |
| K-Nearest Neighbors | **74.03%** | 53.70% | 65.91% |
| Decision Tree | 72.73% | 44.44% | **66.67%** |
| Random Forest | 73.38% | 53.70% | 64.44% |
| Support Vector Machine | 70.13% | 48.15% | 59.09% |
| Logistic Regression | 70.78% | 50.00% | 60.00% |
| Artificial Neural Network | **74.03%** | 55.56% | 65.22% |

## Key Findings

- KNN and ANN achieved the highest test accuracy
  of 74.03%.
- Gaussian Naive Bayes achieved the highest recall
  of 62.96%.
- Decision Tree achieved the highest precision
  of 66.67%.
- All seven classifiers outperformed the baseline
  in terms of accuracy.
- The highest accuracy exceeded the baseline by
  9.09 percentage points.

## Conclusion

The experimental results demonstrate that different
machine learning classifiers offer different trade-offs
between accuracy, recall, and precision.

Although KNN and ANN achieved the highest accuracy,
Gaussian Naive Bayes demonstrated better sensitivity
in identifying positive diabetes cases.

These findings highlight the importance of considering
multiple evaluation metrics rather than relying solely
on accuracy in medical classification tasks.


## Limitations
This project uses a single stratified train-test split.
It is intended for educational and research purposes,
not clinical diagnosis.
