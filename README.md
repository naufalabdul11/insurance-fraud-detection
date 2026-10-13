# Insurance fraud and claim prediction with supervised learning

Data Mining course project, Actuarial Science ITS (June–July 2025), team project.

An end-to-end CRISP-DM pipeline on 53,503 insurance records: data understanding and cleaning, SMOTE to balance the rare fraud class, and a comparison of supervised classifiers (decision tree, support vector machine, naïve Bayes and k-nearest neighbours). The decision tree reached the best fraud-detection accuracy, 76.45%.

**My part:** the support vector machine component: the hyperplane and kernel-trick formulation, the multiclass extension and its implementation in the notebook.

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

Credit: built with my Data Mining project team at ITS. Portfolio: https://naufalabdul11.github.io
