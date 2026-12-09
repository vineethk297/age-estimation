# Generative Prompt Age Estimation

Predicting the age used in the text prompt of AI-generated portraits. Kaggle competition for CAP6415 at Florida Atlantic University, scored by RMSE.

## Approach

1. **Embeddings:** extract image features with CLIP ViT-L/14 and SigLIP, then train Ridge/SVR regressors.
2. **Fine-tuning:** fine-tune CLIP ViT-L/14 to predict age directly (5-fold cross-validation).
3. **Blend:** combine both models, weighted by cross-validation score.

## Results (5-fold CV RMSE)

| Model | RMSE |
|---|---|
| Embeddings | 5.38 |
| Fine-tuned CLIP | 5.16 |

## How to run

Open the notebook in Google Colab, select a **T4 GPU**, add your Kaggle credentials, and click **Run all**.

The competition data is not included in this repo.

## Tech

PyTorch, Hugging Face Transformers, scikit-learn, CLIP, SigLIP
