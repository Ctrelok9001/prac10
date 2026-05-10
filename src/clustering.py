# src/clustering.py
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import plotly.express as px
from collections import Counter
from src.config import N_CLUSTERS_KMEANS, DBSCAN_EPS, DBSCAN_MIN_SAMPLES
from src.preprocessing import vectorize_sentence, clean_text
from src.utils import setup_logger

logger = setup_logger()


def cluster_reviews(df: pd.DataFrame, text_col: str = 'text', method: str = 'kmeans', n_clusters: int = None):
    """Кластеризация отзывов"""
    # Очистка текстов
    texts = df[text_col].apply(clean_text).tolist()
    
    # Векторизация через SentenceTransformer
    logger.info("Векторизация через SentenceTransformer...", extra={'action': 'vectorize', 'user_id': 'system'})
    embeddings = vectorize_sentence(texts)
    
    if n_clusters is None:
        n_clusters = N_CLUSTERS_KMEANS
    
    if method == 'kmeans':
        model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = model.fit_predict(embeddings)
    elif method == 'dbscan':
        model = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES)
        labels = model.fit_predict(embeddings)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    df_result = df.copy()
    df_result['cluster'] = labels
    logger.info(f"Кластеризация завершена: {len(set(labels))} кластеров", extra={'action': 'cluster', 'user_id': 'system', 'result': 'success'})
    return df_result, embeddings, labels


def visualize_clusters(embeddings: np.ndarray, labels: np.ndarray, method: str = 'pca', df: pd.DataFrame = None):
    """Визуализация кластеров через PCA или t-SNE"""
    if method == 'pca':
        reducer = PCA(n_components=2, random_state=42)
    else:  # tsne
        # ИСПРАВЛЕНО: n_iter -> max_iter для совместимости с новыми версиями sklearn
        try:
            reducer = TSNE(
                n_components=2, 
                random_state=42, 
                perplexity=30, 
                max_iter=1000,  # вместо n_iter
                learning_rate='auto',
                init='pca'  # улучшенная инициализация
            )
        except TypeError:
            # Fallback для старых версий sklearn
            reducer = TSNE(
                n_components=2, 
                random_state=42, 
                perplexity=30, 
                n_iter=1000,
                learning_rate=200
            )
    
    reduced = reducer.fit_transform(embeddings)
    
    plot_df = pd.DataFrame({
        'x': reduced[:, 0],
        'y': reduced[:, 1],
        'cluster': labels.astype(str)
    })
    if df is not None and 'sentiment' in df.columns:
        plot_df['sentiment'] = df['sentiment'].values.astype(str)
    
    fig = px.scatter(
        plot_df, x='x', y='y', color='cluster',
        title=f'Кластеризация отзывов ({method.upper()})',
        hover_data=['sentiment'] if 'sentiment' in plot_df.columns else None,
        color_discrete_sequence=px.colors.qualitative.Set3
    )
    return fig


def get_cluster_stats(df: pd.DataFrame, text_col: str = 'text') -> pd.DataFrame:
    """Статистика по кластерам: топ-10 слов и доля позитива"""
    if 'cluster' not in df.columns:
        return pd.DataFrame()
    
    stats = []
    for cluster_id in sorted(df['cluster'].dropna().unique()):
        cluster_df = df[df['cluster'] == cluster_id]
        
        # Топ-10 слов
        texts = cluster_df[text_col].dropna().astype(str).tolist()
        words = ' '.join(texts).split()
        words = [w.lower() for w in words if len(w) > 3 and w.isalpha()]
        stop_words = {
            'the', 'this', 'that', 'with', 'have', 'been', 'very', 'really',
            'product', 'item', 'and', 'for', 'but', 'not', 'just', 'like'
        }
        words = [w for w in words if w not in stop_words]
        top_words = [w for w, _ in Counter(words).most_common(10)]
        
        # Доля позитивных
        pos_ratio = cluster_df['sentiment'].mean() if 'sentiment' in cluster_df.columns else None
        
        stats.append({
            'cluster': int(cluster_id) if pd.notna(cluster_id) else -1,
            'size': len(cluster_df),
            'pos_ratio': pos_ratio,
            'top_words': ', '.join(top_words[:10])
        })
    
    return pd.DataFrame(stats)