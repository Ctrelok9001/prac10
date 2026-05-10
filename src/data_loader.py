# src/data_loader.py
import pandas as pd
import numpy as np
from datetime import datetime
import sqlite3
import hashlib
from src.config import DATA_RAW, DATA_PROCESSED, DB_PATH, RANDOM_STATE
from src.utils import setup_logger

logger = setup_logger()


def load_raw_data(path: str = DATA_RAW) -> pd.DataFrame:
    """Загрузка сырых данных Amazon Reviews"""
    logger.info(f"Загрузка данных из {path}", extra={'action': 'load_data', 'user_id': 'system'})
    df = pd.read_csv(path, low_memory=False)
    logger.info(f"Загружено {len(df)} записей", extra={'action': 'load_data', 'user_id': 'system', 'result': 'success'})
    return df


def _generate_phone_from_user_id(user_id: str) -> str:
    """Генерация фейкового телефона из user_id (кросс-версионная совместимость)"""
    hash_obj = hashlib.md5(str(user_id).encode())
    hash_int = int(hash_obj.hexdigest()[:8], 16)
    phone_num = 9000000000 + (hash_int % 1000000000)
    return f"+7{phone_num}"


def preprocess_data(df: pd.DataFrame, sample_size: int = None) -> pd.DataFrame:
    """Препроцессинг: очистка, кодирование, создание целевых переменных"""
    
    if sample_size and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=RANDOM_STATE).copy()
    
    # Переименование колонок
    df = df.rename(columns={
        'Text': 'text',
        'Score': 'rating',
        'ProductId': 'product',
        'UserId': 'user_id',
        'Time': 'timestamp',
        'ProfileName': 'user_name',
        'Summary': 'summary'
    })
    
    # Конвертация временной метки
    df['date'] = pd.to_datetime(df['timestamp'], unit='s', errors='coerce')
    
    # Округление рейтинга до целых 1-5
    df['rating'] = df['rating'].round().clip(1, 5).astype(int)
    
    # Удаление пустых/коротких текстов
    df = df[df['text'].notna() & (df['text'].str.len() > 20)].copy()
    
    # Бинарная метка тональности (удаляем нейтральные оценки 3)
    df = df[df['rating'] != 3].copy()
    df['sentiment'] = (df['rating'] >= 4).astype(int)
    
    # Генерация синтетических телефонов
    logger.info("Генерация фейковых телефонов для демонстрации защиты данных...", 
               extra={'action': 'generate_pii', 'user_id': 'system'})
    df['phone'] = df['user_id'].apply(_generate_phone_from_user_id)
    
    # Оставляем нужные колонки
    columns = ['text', 'rating', 'sentiment', 'product', 'date', 'user_id', 'user_name', 'phone', 'summary']
    df_clean = df[[c for c in columns if c in df.columns]].copy()
    
    logger.info(f"Обработано {len(df_clean)} записей", 
               extra={'action': 'preprocess', 'user_id': 'system', 'result': 'success'})
    return df_clean


def save_to_sqlite(df: pd.DataFrame, db_path: str = DB_PATH):
    """Сохранение данных в SQLite"""
    import os
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    
    conn = sqlite3.connect(db_path)
    # ✅ ИСПРАВЛЕНО: сохраняем дату в формате ISO для надёжного парсинга
    df_to_save = df.copy()
    if 'date' in df_to_save.columns and pd.api.types.is_datetime64_any_dtype(df_to_save['date']):
        df_to_save['date'] = df_to_save['date'].dt.strftime('%Y-%m-%d %H:%M:%S.%f')
    
    df_to_save.to_sql('reviews', conn, if_exists='replace', index=False)
    
    # Добавляем индексы для ускорения запросов
    conn.execute("CREATE INDEX IF NOT EXISTS idx_user ON reviews(user_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_product ON reviews(product)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_date ON reviews(date)")
    conn.commit()
    conn.close()
    
    logger.info(f"Данные сохранены в {db_path}", 
               extra={'action': 'save_db', 'user_id': 'system', 'result': 'success'})


def load_from_sqlite(db_path: str = DB_PATH) -> pd.DataFrame:
    """Загрузка данных из SQLite"""
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query("SELECT * FROM reviews", conn)
    conn.close()
    
    # ✅ ИСПРАВЛЕНО: гибкий парсинг дат с микросекундами
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'], format='mixed', errors='coerce')
        # Заполняем пропуски текущей датой если что-то не распарсилось
        if df['date'].isna().any():
            logger.warning(f"Некоторые даты не распарсились, заменены на текущую", 
                          extra={'action': 'load_db', 'user_id': 'system'})
            df['date'] = df['date'].fillna(pd.Timestamp.now())
    
    return df


def save_processed(df: pd.DataFrame, path: str = DATA_PROCESSED):
    """Сохранение обработанных данных в CSV"""
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False, encoding='utf-8-sig')
    logger.info(f"Данные сохранены в {path}", 
               extra={'action': 'save_csv', 'user_id': 'system', 'result': 'success'})