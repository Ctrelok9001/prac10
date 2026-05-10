# src/recommendations.py
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from collections import defaultdict
from src.utils import setup_logger

logger = setup_logger()


class CollaborativeFiltering:
    """User-based collaborative filtering для рекомендаций товаров"""
    
    def __init__(self, df: pd.DataFrame):
        """
        df должен содержать: user_id, product, rating
        """
        self.df = df.copy()
        self.user_item_matrix = None
        self.similarity_matrix = None
        
    def build_matrix(self):
        """Построение матрицы user x item"""
        self.user_item_matrix = self.df.pivot_table(
            index='user_id', columns='product', values='rating', aggfunc='mean'
        ).fillna(0)
        
        # Вычисление схожести пользователей
        self.similarity_matrix = cosine_similarity(self.user_item_matrix)
        self.similarity_df = pd.DataFrame(
            self.similarity_matrix,
            index=self.user_item_matrix.index,
            columns=self.user_item_matrix.index
        )
        logger.info(f"Матрица построена: {self.user_item_matrix.shape}", 
                   extra={'action': 'build_cf', 'user_id': 'system', 'result': 'success'})
        
    def get_similar_users(self, user_id: str, top_n: int = 10) -> list:
        """Поиск похожих пользователей"""
        if user_id not in self.similarity_df.index:
            return []
        similar = self.similarity_df[user_id].sort_values(ascending=False)[1:top_n+1]
        return similar.index.tolist()
    
    def recommend(self, user_id: str, top_n: int = 5, exclude_purchased: bool = True) -> list:
        """Рекомендации товаров для пользователя"""
        if self.user_item_matrix is None:
            self.build_matrix()
            
        if user_id not in self.user_item_matrix.index:
            # Холодный старт: популярные товары
            popular = self.df.groupby('product')['rating'].mean().sort_values(ascending=False)
            return popular.head(top_n).index.tolist()
        
        # Получаем похожих пользователей
        similar_users = self.get_similar_users(user_id)
        if not similar_users:
            # Fallback: популярные товары, которые пользователь ещё не оценил
            user_rated = self.df[self.df['user_id'] == user_id]['product'].unique()
            popular_unrated = self.df[~self.df['product'].isin(user_rated)].groupby('product')['rating'].mean()
            if len(popular_unrated) > 0:
                return popular_unrated.sort_values(ascending=False).head(top_n).index.tolist()
            return []
        
        # Предсказание рейтингов для непросмотренных товаров
        user_ratings = self.user_item_matrix.loc[user_id]
        unseen_items = user_ratings[user_ratings == 0].index
        
        predictions = {}
        for item in unseen_items:
            scores = []
            weights = []
            for sim_user in similar_users:
                rating = self.user_item_matrix.loc[sim_user, item]
                if rating > 0:
                    scores.append(rating)
                    weights.append(self.similarity_df.loc[user_id, sim_user])
            
            # ИСПРАВЛЕНИЕ: проверка на нулевые веса + фоллбэк на простое среднее
            if scores:
                weight_sum = sum(weights)
                if weight_sum > 0:
                    predictions[item] = np.average(scores, weights=weights)
                else:
                    # Если все веса нулевые — используем простое среднее
                    predictions[item] = np.mean(scores)
        
        # Сортировка и возврат топ-N
        if not predictions:
            # Fallback: популярные товары
            user_rated = self.df[self.df['user_id'] == user_id]['product'].unique()
            popular_unrated = self.df[~self.df['product'].isin(user_rated)].groupby('product')['rating'].mean()
            if len(popular_unrated) > 0:
                return popular_unrated.sort_values(ascending=False).head(top_n).index.tolist()
            return []
            
        recommended = sorted(predictions.items(), key=lambda x: x[1], reverse=True)[:top_n]
        return [item for item, _ in recommended]