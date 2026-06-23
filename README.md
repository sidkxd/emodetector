# EmoDetector

A text-based emotion detection app that classifies text into **7 Ekman emotions**: Anger, Disgust, Fear, Joy, Neutral, Sadness, and Surprise.

## Dataset

- **Source**: [GoEmotions](https://github.com/google-research/google-research/tree/master/goemotions) by Google Research
- **Size**: 43,410 rows (filtered to 36,300 single-label rows)
- **Labels**: 27 raw emotions mapped to 7 Ekman emotions

## Approach

- **Traditional ML** with TF-IDF features (unigrams + bigrams)
- **3 models compared**: Logistic Regression, Linear SVC, Random Forest
- Logistic Regression chosen as best based on weighted F1 score

## Project Structure

```
├── train.tsv              # Raw GoEmotions dataset
├── emotions.txt           # Label mapping
├── notebook.ipynb         # EDA + model training + evaluation
├── app.py                 # Streamlit app
├── model.pkl              # Trained pipeline (TF-IDF + classifier)
├── requirements.txt
├── Dockerfile
├── .gitignore
└── README.md
```

## Quick Start

A pre-trained model is included. To run the app immediately:

### Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Docker

```bash
docker build -t emodetector .
docker run -p 8501:8501 emodetector
```

### Re-train (optional)

To re-run the EDA and training pipeline:

```bash
jupyter notebook notebook.ipynb
```

The **notebook.ipynb** contains full EDA, model training, evaluation, and comparison — open it to explore the data and see how the models perform.

## Results

| Model | Accuracy | Weighted F1 |
|-------|----------|-------------|
| Logistic Regression | 54.9% | 0.565 |
| Linear SVC | 54.9% | 0.557 |
| Random Forest | 55.1% | 0.551 |
