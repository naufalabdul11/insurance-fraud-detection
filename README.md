# Insurance fraud and claim prediction with supervised learning

Data Mining course project, Actuarial Science ITS (June–July 2025), individual project.

An end-to-end CRISP-DM pipeline on 53,503 insurance records: data understanding and cleaning, SMOTE to balance the rare fraud class, and a comparison of supervised classifiers (decision tree, support vector machine, naïve Bayes and k-nearest neighbours). The decision tree reached the highest accuracy, 76.45%, but every model's ROC-AUC stayed between 0.50 and 0.52, no better than chance: the fraud label in this synthetic data carries no usable signal.

**My part:** the whole project: data preparation, SMOTE, the four classifiers and the evaluation, including the support vector machine from the hyperplane and kernel-trick formulation to the multiclass extension.

## Run it
```bash
pip install -r requirements.txt
jupyter notebook notebooks/fraud_detection.ipynb
```

## Structure
```
notebooks/fraud_detection.ipynb   full pipeline with outputs
data/data_synthetic.csv           the 53,503-record dataset used in the notebook
data/insurance_dataset.csv        the source dataset
```

Portfolio: https://naufalabdul11.github.io
