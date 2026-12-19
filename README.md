# Learn About Text Preprocessing and Word Embeddings

A hands-on learning project that shows how raw text is turned into numbers a neural network can understand, and how **pre-trained GloVe word embeddings** affect an LSTM sentiment classifier on the IMDB movie review dataset.

---

## What This Project Covers

- Loading and decoding the **IMDB** movie review dataset (Keras)
- Text preprocessing: vocabulary limiting, integer encoding and **padding sequences**
- Loading **GloVe (6B, 100d)** pre-trained word vectors
- Building an **embedding matrix** that maps the dataset vocabulary to GloVe vectors
- Training an **LSTM** sentiment classifier with:
  1. Frozen GloVe embeddings (`trainable=False`)
  2. A randomly initialised embedding layer learned from scratch
  3. GloVe embeddings fine-tuned during training (`trainable=True`)
- Comparing the accuracy of the models with a bar chart

---

## Required Dataset File (GloVe)

The code needs the pre-trained GloVe file **`glove.6B.100d.txt`**, which is **not included** in this repository because of its size.

📥 **Download it here:** [GloVe 6B 100d on Kaggle](https://www.kaggle.com/datasets/danielwillgeorge/glove6b100dtxt)

After downloading, place `glove.6B.100d.txt` in the **same folder as `learnings.ipynb`** (the notebook opens it with the relative path `"glove.6B.100d.txt"`).

```
Learn-About-Text-Preprocessing-and-Word-Embeddings/
├── learnings.ipynb
├── glove.6B.100d.txt      <-- download from Kaggle and place here
└── README.md
```

---

## Workflow

| Step | Description |
|------|-------------|
| 1 | Load IMDB with the top 10,000 words (`vocab_size = 10000`) |
| 2 | Decode a few reviews back to text to understand the encoding |
| 3 | Pad / truncate every review to 200 tokens (`max_len = 200`) |
| 4 | Read `glove.6B.100d.txt` into a word → vector dictionary |
| 5 | Build the embedding matrix (10,000 × 100) |
| 6 | Train LSTM + frozen GloVe embeddings |
| 7 | Train LSTM with a normal learned embedding layer |
| 8 | Compare both models in a bar chart |
| 9 | Train LSTM + GloVe with `trainable=True` (fine-tuning) |

---

## Model Architecture

```python
Sequential([
    Embedding(input_dim=10000, output_dim=100, weights=[embedding_matrix], trainable=False),
    LSTM(128, activation='tanh'),
    Dense(1, activation='sigmoid')
])
```

- **Loss:** binary cross-entropy
- **Optimizer:** Adam
- **Epochs:** 5, **batch size:** 64, **validation split:** 20%

---

## Tech Stack

- Python
- TensorFlow / Keras
- NumPy
- Matplotlib
- Jupyter Notebook

---

## How to Run

1. Clone the repository
   ```bash
   git clone https://github.com/FaijAhamed-ML/Learn-About-Text-Preprocessing-and-Word-Embeddings.git
   cd Learn-About-Text-Preprocessing-and-Word-Embeddings
   ```
2. Install the dependencies
   ```bash
   pip install tensorflow numpy matplotlib jupyter
   ```
3. Download `glove.6B.100d.txt` from the [Kaggle link above](https://www.kaggle.com/datasets/danielwillgeorge/glove6b100dtxt) and place it next to the notebook.
4. Open and run the notebook
   ```bash
   jupyter notebook learnings.ipynb
   ```

---

## Key Learnings

- Neural networks cannot read text, so it has to be tokenised, encoded and padded first.
- Pre-trained embeddings like GloVe carry semantic meaning learned from huge corpora, which is useful when training data or compute is limited.
- Freezing embeddings keeps the pre-trained knowledge intact, while fine-tuning lets the model adapt the vectors to the task.
- Comparing frozen, learned and fine-tuned embeddings shows how much the embedding strategy matters.

---

## Author

**Faij Ahamed** — AI/ML engineering student
GitHub: [FaijAhamed-ML](https://github.com/FaijAhamed-ML)
