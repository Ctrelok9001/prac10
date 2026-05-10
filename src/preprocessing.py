import re
import string
from typing import List, Union
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer
from src.config import SENTENCE_MODEL, MAX_FEATURES_TFIDF, RANDOM_STATE

# Загрузка модели SentenceTransformer (ленивая)
_sentence_model = None

def get_sentence_model():
    global _sentence_model
    if _sentence_model is None:
        _sentence_model = SentenceTransformer(SENTENCE_MODEL)
    return _sentence_model

def clean_text(text: str) -> str:
    """Базовая очистка текста"""
    if not isinstance(text, str):
        return ""
    # Удаление HTML-тегов
    text = re.sub(r'<[^>]+>', '', text)
    # Удаление URL
    text = re.sub(r'http\S+|www\S+', '', text)
    # Удаление специальных символов, сохранение букв и пробелов
    text = re.sub(r'[^a-zA-Zа-яА-ЯёЁ0-9\s]', ' ', text)
    # Нормализация пробелов
    text = ' '.join(text.split())
    return text.lower().strip()

def vectorize_tfidf(texts: List[str], max_features: int = MAX_FEATURES_TFIDF):
    """TF-IDF векторизация"""
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        stop_words='english'  # для русского: добавить свой список
    )
    X = vectorizer.fit_transform(texts)
    return X, vectorizer

def vectorize_sentence(texts: List[str], batch_size: int = 32):
    """Векторизация через SentenceTransformer"""
    model = get_sentence_model()
    embeddings = model.encode(
        texts, 
        batch_size=batch_size, 
        show_progress_bar=False,
        convert_to_numpy=True
    )
    return embeddings

def get_top_words(texts: pd.Series, sentiment: int, n: int = 5) -> List[str]:
    """Топ-N самых частых слов в отзывах с заданной тональностью"""
    # Фильтрация по тональности
    mask = texts.index[texts.index.isin(sentiment[sentiment == sentiment].index)] if isinstance(sentiment, pd.Series) else None
    # Простая реализация: объединяем тексты и считаем слова
    filtered = texts if sentiment is None else texts  # доработать под реальный индекс
    words = ' '.join(filtered).split()
    # Удаление стоп-слов (базовый список)
    stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'is', 'are', 'was', 'were'}
    words = [w for w in words if w.lower() not in stop_words and len(w) > 2]
    from collections import Counter
    return [word for word, _ in Counter(words).most_common(n)]