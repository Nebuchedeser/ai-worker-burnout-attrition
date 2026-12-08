# AI Worker Burnout and Attrition Risk

An Applied Machine Learning group project exploring whether AI usage, job context, and job satisfaction can predict two outcomes in a synthetic workforce dataset. The notebook classifies attrition risk as low, medium, or high and estimates a continuous burnout score.

[View the project notebook](ml_pipeline_notebook_final.ipynb)

## Reported holdout results

| Task | Best-performing model | Results |
| --- | --- | --- |
| Attrition risk classification | Tuned logistic regression | 82.9% accuracy, 0.761 macro F1 |
| Burnout score regression | Lasso regression | 5.61-point MAE on a 0–100 scale, 0.628 R² |

The team evaluated both tasks on a 450-record holdout set from 1,500 synthetic records. Macro F1 gave the three risk classes equal weight, including the small high-risk class. The attrition target represents a risk label. Real-world predictive performance would require validation with observed outcomes.

![Burnout score distributions by attrition risk. Median scores are approximately 44 for low risk, 56 for medium risk, and 60 for high risk.](figures/burnout-by-attrition-risk.png)

## Workflow

1. Explore distributions and relationships between AI usage, burnout and attrition risk.
2. Engineer AI usage intensity and workload pressure features. Exclude both targets from the model inputs. Fit categorical encoding and scaling on the training data after a stratified 70/30 split.
3. Compare logistic regression, random forest and XGBoost for classification, and linear, ridge, lasso, random forest and XGBoost for regression. Tune models with cross-validation.
4. Use SHAP to examine the leading models. Job satisfaction appeared among the most influential features in both tasks. Fear of AI replacement ranked highly for attrition risk, and the share of tasks replaced by AI ranked highly for burnout.

## Run locally

Use Python 3.12. Download `ai_worker_burnout_attrition_2026.csv` from the dataset page and place it in the repository root. The command below uses a pinned public mirror whose CSV matches the one used by the team. [Original Kaggle dataset by Nudrat Abbas](https://www.kaggle.com/datasets/nudratabbas/ai-worker-burnout-and-attrition-risk-dataset)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
curl -fL 'https://raw.githubusercontent.com/sarra2108/AI-Worker-Burnout-Attrition-Risk-Dataset/866a95dbf56c6f7390b6001bf0f05eb08045e78f/ai_worker_burnout_attrition_2026.csv' \
  -o ai_worker_burnout_attrition_2026.csv
python -m jupyterlab ml_pipeline_notebook_final.ipynb
```

Run all cells from top to bottom. Training can take several minutes. The notebook writes exploratory and SHAP figures to `output/`.

This edition keeps the team's results and includes small fixes so the Ridge and SHAP cells can run in order.

## Contribution

I contributed to this project as a member of a four-person team in 2026.
