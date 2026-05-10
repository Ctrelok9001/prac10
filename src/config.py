import os
from datetime import datetime

# Пути
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW = os.path.join(BASE_DIR, 'data', 'raw', 'Reviews.csv')
DATA_PROCESSED = os.path.join(BASE_DIR, 'data', 'processed', 'reviews_clean.csv')
DB_PATH = os.path.join(BASE_DIR, 'data', 'processed', 'reviews.db')
LOG_FILE = os.path.join(BASE_DIR, 'logs', 'app.log')

# Параметры моделей
RANDOM_STATE = 42
TEST_SIZE = 0.2
MAX_FEATURES_TFIDF = 500
SENTENCE_MODEL = 'paraphrase-multilingual-MiniLM-L12-v2'  # для русского/английского

# Параметры кластеризации
N_CLUSTERS_KMEANS = 5
DBSCAN_EPS = 0.5
DBSCAN_MIN_SAMPLES = 5

# Параметры GridSearchCV
PARAM_GRIDS = {
    'LogisticRegression': {
        'C': [0.1, 1, 10],
        'solver': ['liblinear', 'lbfgs'],
        'max_iter': [100, 200]
    },
    'RandomForest': {
        'n_estimators': [50, 100],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5]
    },
    'XGBoost': {
        'n_estimators': [50, 100],
        'max_depth': [3, 6],
        'learning_rate': [0.01, 0.1]
    },
    'MLPClassifier': {
        'hidden_layer_sizes': [(50,), (100,), (50, 25)],
        'activation': ['relu', 'tanh'],
        'alpha': [0.0001, 0.001]
    },
    'CatBoost': {
        'iterations': [50, 100],
        'depth': [4, 6],
        'learning_rate': [0.01, 0.1]
    }
}

# Настройки логирования
LOG_FORMAT = '%(asctime)s | %(levelname)s | user_id=%(user_id)s | action=%(action)s | result=%(result)s | %(message)s'