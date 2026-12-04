# Abstractive Text Summarization — Amazon Fine Food Reviews

This repository contains notebooks exploring **abstractive text summarization** on the [Amazon Fine Food Reviews](https://www.kaggle.com/snap/amazon-fine-food-reviews) dataset using both **Seq2Seq LSTM with Attention** and **fine-tuned T5 (`t5-small`)**.

## Repository Structure

| File | Description |
|---|---|
| `Home_Assignment_Abstractive_Text_Summarization_using_seq_2_seq_RNNs.ipynb` | Lab 9 (`AI–101L`) 3-layer stacked LSTM encoder–decoder with custom Bahdanau `AttentionLayer`, greedy & beam-search decoding (widths 3 and 5), and cumulative BLEU evaluation. |
| `Reviews_Try_one.ipynb` | Single-layer LSTM + Keras `Attention` baseline on 50,000 reviews (illustrates mode collapse into generic predictions like `"great product"` when trained briefly on unfiltered summaries). |
| `Reviews_Try_two.ipynb` | Fine-tuned `t5-small` (`transformers`) on 30,000 filtered reviews (removes common generic summaries and short 1-word targets), producing fluent abstractive summaries. |
| `requirements.txt` | Python dependencies for both the TensorFlow/Keras and Hugging Face Transformers notebooks. |

## Dataset Setup (`Reviews.csv`)

`Reviews.csv` (~301 MB) is excluded from this repository via `.gitignore` because it exceeds GitHub's 100 MB file size limit.

1. Download `Reviews.csv` from Kaggle: [Amazon Fine Food Reviews](https://www.kaggle.com/snap/amazon-fine-food-reviews).
2. Place `Reviews.csv` either:
   - In the root of this repository (when running locally), or
   - In your Google Drive (e.g., `/content/drive/MyDrive/Lab09/Reviews.csv` or `/content/drive/My Drive/Amazon Food Reviews/Reviews.csv`) when running in Google Colab.

## Quick Start

### Google Colab (Recommended — GPU runtime)
1. Upload the notebook you want to run to Google Colab and switch the runtime to **T4 GPU** (`Runtime → Change runtime type → T4 GPU`).
2. Mount Google Drive or upload `Reviews.csv`.
3. Run all cells.

### Local Environment
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
jupyter notebook
```
