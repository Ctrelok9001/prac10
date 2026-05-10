# src/models.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc
from sklearn.preprocessing import label_binarize
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.neural_network import MLPClassifier
import warnings
import pickle
import os
warnings.filterwarnings('ignore')

from src.config import PARAM_GRIDS, RANDOM_STATE, TEST_SIZE, DB_PATH
from src.preprocessing import vectorize_tfidf, clean_text
from src.utils import setup_logger

logger = setup_logger()


class SentimentClassifier:
    """Класс для обучения и сравнения моделей классификации"""
    
    MODELS = {
        'LogisticRegression': LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
        'RandomForest': RandomForestClassifier(random_state=RANDOM_STATE),
        'XGBoost': xgb.XGBClassifier(random_state=RANDOM_STATE, use_label_encoder=False, eval_metric='logloss'),
        'MLPClassifier': MLPClassifier(random_state=RANDOM_STATE, max_iter=300),
        'CatBoost': CatBoostClassifier(random_state=RANDOM_STATE, verbose=0, allow_writing_files=False)
    }
    
    def __init__(self, texts: pd.Series, labels: pd.Series):
        self.texts = texts
        self.labels = labels
        self.results = {}
        self.vectorizer = None
        self.X_vec = None
        self.best_model_name = None
        
    def prepare_data(self):
        """Векторизация и разделение данных"""
        self.X_vec, self.vectorizer = vectorize_tfidf(self.texts)
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X_vec, self.labels, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=self.labels
        )
        # ✅ ИСПРАВЛЕНО: используем .shape[0] вместо len() для sparse матриц
        logger.info(f"Данные подготовлены: train={self.X_train.shape[0]}, test={self.X_test.shape[0]}", 
                   extra={'action': 'prepare_data', 'user_id': 'system', 'result': 'success'})
        
    def train_model(self, model_name: str, tune_hyperparams: bool = False):
        """Обучение одной модели"""
        if model_name not in self.MODELS:
            raise ValueError(f"Unknown model: {model_name}")
            
        model = self.MODELS[model_name]
        
        if tune_hyperparams and model_name in PARAM_GRIDS:
            logger.info(f"Подбор гиперпараметров для {model_name}", extra={'action': 'grid_search', 'user_id': 'system'})
            grid = GridSearchCV(
                model, PARAM_GRIDS[model_name], 
                cv=3, scoring='f1', n_jobs=-1, verbose=0
            )
            grid.fit(self.X_train, self.y_train)
            model = grid.best_estimator_
            logger.info(f"Лучшие параметры: {grid.best_params_}", extra={'action': 'grid_search', 'user_id': 'system', 'result': 'success'})
        else:
            model.fit(self.X_train, self.y_train)
            
        # Предсказания
        y_pred = model.predict(self.X_test)
        
        # Получение вероятностей (с обработкой разных типов моделей)
        y_proba = None
        if hasattr(model, 'predict_proba'):
            try:
                proba_raw = model.predict_proba(self.X_test)
                # Для бинарной классификации берём второй столбец
                if proba_raw.ndim == 2 and proba_raw.shape[1] >= 2:
                    y_proba = proba_raw[:, 1]
                elif proba_raw.ndim == 1:
                    y_proba = proba_raw
            except:
                y_proba = None
        
        # Метрики
        metrics = {
            'accuracy': accuracy_score(self.y_test, y_pred),
            'precision': precision_score(self.y_test, y_pred, zero_division=0),
            'recall': recall_score(self.y_test, y_pred, zero_division=0),
            'f1': f1_score(self.y_test, y_pred, zero_division=0)
        }
        
        # ROC-AUC если есть вероятности
        if y_proba is not None and len(np.unique(self.y_test)) > 1:
            try:
                fpr, tpr, _ = roc_curve(self.y_test, y_proba)
                metrics['roc_auc'] = auc(fpr, tpr)
                metrics['roc_curve'] = (fpr.tolist(), tpr.tolist())  # ✅ Сериализуем для JSON
            except:
                metrics['roc_auc'] = 0.5
                metrics['roc_curve'] = None
        else:
            metrics['roc_auc'] = 0.5
            metrics['roc_curve'] = None
            
        self.results[model_name] = {
            'model': model,
            'metrics': metrics,
            'y_pred': y_pred,
            'y_proba': y_proba.tolist() if y_proba is not None else None
        }
        
        logger.info(f"{model_name}: F1={metrics['f1']:.3f}", extra={'action': 'train_model', 'user_id': 'system', 'result': 'success'})
        return metrics
    
    def compare_models(self, tune_hyperparams: bool = False) -> pd.DataFrame:
        """Обучение и сравнение всех моделей"""
        self.prepare_data()
        results_list = []
        
        for name in self.MODELS.keys():
            try:
                # Сначала без подбора
                metrics_base = self.train_model(name, tune_hyperparams=False)
                metrics_base['model'] = name
                metrics_base['tuned'] = False
                results_list.append(metrics_base.copy())
                
                # Затем с подбором (если нужно)
                if tune_hyperparams:
                    metrics_tuned = self.train_model(name, tune_hyperparams=True)
                    metrics_tuned['model'] = name
                    metrics_tuned['tuned'] = True
                    results_list.append(metrics_tuned.copy())
            except Exception as e:
                logger.error(f"Ошибка при обучении {name}: {e}", extra={'action': 'train_model', 'user_id': 'system', 'result': 'error'})
                continue
                
        # Определяем лучшую модель по F1
        if self.results:
            self.best_model_name = max(self.results.keys(), key=lambda k: self.results[k]['metrics']['f1'])
            logger.info(f"Лучшая модель: {self.best_model_name}", extra={'action': 'compare_models', 'user_id': 'system'})
                
        return pd.DataFrame(results_list)
    
    def predict_sentiment(self, text: str) -> dict:
        """Предсказание тональности для нового текста (использует лучшую модель)"""
        if not self.results:
            raise RuntimeError("No trained models found")
            
        # Выбираем модель с лучшим F1
        best_model_name = self.best_model_name or max(self.results.keys(), key=lambda k: self.results[k]['metrics']['f1'])
        model = self.results[best_model_name]['model']
        
        # Очистка и векторизация нового текста
        text_clean = clean_text(text)
        X_new = self.vectorizer.transform([text_clean])
        
        pred = model.predict(X_new)[0]
        
        # Получение вероятностей
        proba = None
        if hasattr(model, 'predict_proba'):
            try:
                proba = model.predict_proba(X_new)[0]
            except:
                proba = None
        
        return {
            'sentiment': 'позитивный' if pred == 1 else 'негативный',
            'confidence': float(max(proba)) if proba is not None else None,
            'probabilities': {0: float(proba[0]), 1: float(proba[1])} if proba is not None and len(proba) >= 2 else None,
            'model_used': best_model_name
        }
    
    def save_model(self, path: str = None):
        """Сохранение обученной модели и векторизатора"""
        if path is None:
            path = os.path.join(os.path.dirname(DB_PATH), 'classifier.pkl')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        with open(path, 'wb') as f:
            pickle.dump({
                'vectorizer': self.vectorizer,
                'results': {k: {'model': v['model'], 'metrics': v['metrics']} for k, v in self.results.items()},
                'best_model_name': self.best_model_name
            }, f)
        logger.info(f"Модель сохранена в {path}", extra={'action': 'save_model', 'user_id': 'system', 'result': 'success'})
    
    @classmethod
    def load_model(cls, path: str = None):
        """Загрузка обученной модели"""
        if path is None:
            path = os.path.join(os.path.dirname(DB_PATH), 'classifier.pkl')
        
        if not os.path.exists(path):
            return None
            
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        instance = cls.__new__(cls)
        instance.vectorizer = data['vectorizer']
        instance.results = data['results']
        instance.best_model_name = data['best_model_name']
        return instance