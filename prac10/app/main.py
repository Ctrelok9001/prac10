# app/main.py
import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
from datetime import datetime, timedelta
import uuid
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.config import DB_PATH, LOG_FILE
from src.data_loader import load_from_sqlite, save_to_sqlite
from src.models import SentimentClassifier
from src.clustering import cluster_reviews, visualize_clusters, get_cluster_stats
from src.recommendations import CollaborativeFiltering
from src.utils import mask_phone, mask_name, get_word_cloud_text, setup_logger, extract_top_words
from src.preprocessing import clean_text

logger = setup_logger()

# НАСТРОЙКИ СТРАНИЦЫ
st.set_page_config(
    page_title="ML Reviews Analyzer", 
    layout="wide", 
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
        padding: 1rem;
        color: white;
        text-align: center;
    }
    .stButton>button {
        border-radius: 8px;
        font-weight: 600;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
    }
    div[data-testid="stExpander"] summary {
        font-weight: 600;
    }
    .stTextArea textarea, .stTextInput input, .stSelectbox select {
        background-color: #2d3748 !important;
        color: #e2e8f0 !important;
    }
    .stForm {
        background-color: transparent !important;
    }
    div[data-testid="stForm"] {
        background: linear-gradient(135deg, #1a202c 0%, #2d3748 100%);
        padding: 1.5rem;
        border-radius: 10px;
        border: 1px solid #4a5568;
    }
    .success-message {
        background: linear-gradient(135deg, #48bb78 0%, #38a169 100%);
        color: white !important;
        padding: 1rem;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

# ИНИЦИАЛИЗАЦИЯ СЕССИИ И ДАННЫХ
@st.cache_resource
def init_classifier(texts, labels):
    """Кэшированная инициализация классификатора"""
    clf = SentimentClassifier(texts, labels)
    clf.compare_models(tune_hyperparams=False)
    return clf

# Инициализация user_id
if 'user_id' not in st.session_state:
    st.session_state.user_id = f"user_{uuid.uuid4().hex[:8]}"
    logger.info("Новый пользователь", extra={'action': 'new_session', 'user_id': st.session_state.user_id, 'result': 'success'})

# Загрузка данных
if 'df' not in st.session_state:
    with st.spinner("Загрузка данных..."):
        st.session_state.df = load_from_sqlite()
        logger.info("Данные загружены", extra={'action': 'load_data', 'user_id': st.session_state.user_id, 'result': 'success'})

# Инициализация классификатора (только один раз)
if 'classifier' not in st.session_state:
    with st.spinner("Обучение моделей (может занять 1-2 минуты)..."):
        sample_texts = st.session_state.df['text'].head(2000).astype(str)
        sample_labels = st.session_state.df['sentiment'].head(2000)
        st.session_state.classifier = init_classifier(sample_texts, sample_labels)
        logger.info("Модели обучены", extra={'action': 'train_models', 'user_id': st.session_state.user_id, 'result': 'success'})

# БОКОВАЯ ПАНЕЛЬ
with st.sidebar:
    st.title("Профиль")
    
    st.markdown("**ID сессии:**")
    st.code(st.session_state.user_id, language="text")
    
    st.divider()
    st.subheader("Защита персональных данных")
    if len(st.session_state.df) > 0:
        sample_name = st.session_state.df['user_name'].iloc[0]
        sample_phone = st.session_state.df['phone'].iloc[0]
        st.markdown(f"Имя: `{mask_name(sample_name)}`")
        st.markdown(f"Телефон: `{mask_phone(sample_phone)}`")
    
    st.divider()
    st.subheader("Статистика")
    df = st.session_state.df
    
    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.metric("Отзывов", f"{len(df):,}")
    with col_m2:
        st.metric("Средний рейтинг", f"{df['rating'].mean():.2f}")
    
    col_m3, col_m4 = st.columns(2)
    with col_m3:
        pos_pct = df['sentiment'].mean() * 100
        st.metric("Позитивных", f"{pos_pct:.1f}%")
    with col_m4:
        neg_pct = (1 - df['sentiment'].mean()) * 100
        st.metric("Негативных", f"{neg_pct:.1f}%")

# ГЛАВНАЯ СТРАНИЦА
st.title("ML Reviews Analyzer")
st.markdown(f"*Анализ отзывов интернет-магазина | Пользователь: `{st.session_state.user_id}`*")

# Вкладки
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Новый отзыв", 
    "Аналитика", 
    "Товары",
    "Модели", 
    "Кластеры",
    "Логи"
])

# ВКЛАДКА 1: ФОРМА ОТЗЫВА 
with tab1:
    st.header("Оставить новый отзыв")
    
    st.subheader("Предпросмотр анализа")
    st.markdown("*Введите текст (минимум 3 символа для анализа)*")
    preview_text = st.text_area(
        "Введите текст для анализа тональности:",
        height=100,
        placeholder="Начните печатать...",
        key="preview_text_area",
        label_visibility="collapsed"
    )
    
    # ИСПРАВЛЕНО: снижен порог с 20 до 3 символов
    if preview_text and len(preview_text) >= 3:
        with st.expander("Показать предсказание", expanded=True):
            pred_live = st.session_state.classifier.predict_sentiment(preview_text)
            col_live1, col_live2, col_live3 = st.columns(3)
            with col_live1:
                st.markdown(f"**Тональность:** {pred_live['sentiment']}")
            with col_live2:
                conf = f"{pred_live['confidence']*100:.1f}%" if pred_live['confidence'] else "—"
                st.markdown(f"**Уверенность:** {conf}")
            with col_live3:
                st.markdown(f"**Модель:** {pred_live['model_used']}")
            
            # График вероятностей для превью
            if pred_live['probabilities']:
                prob_df = pd.DataFrame({
                    'Тональность': ['Негатив', 'Позитив'],
                    'Вероятность': [
                        pred_live['probabilities'][0]*100, 
                        pred_live['probabilities'][1]*100
                    ]
                })
                fig_prob_preview = px.bar(prob_df, x='Тональность', y='Вероятность', 
                                 color='Тональность', 
                                 color_discrete_map={'Негатив': '#fc8181', 'Позитив': '#68d391'})
                fig_prob_preview.update_layout(
                    showlegend=False, 
                    height=200, 
                    margin=dict(t=10, b=10, l=10, r=10),
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='#e2e8f0')
                )
                st.plotly_chart(fig_prob_preview, use_container_width=True)
    elif preview_text and len(preview_text) < 3:
        st.info("💡 Введите минимум 3 символа для анализа")
    
    st.divider()
    
    st.subheader("Отправка отзыва")
    
    # Используем session_state ключи
    if 'form_text_val' not in st.session_state:
        st.session_state.form_text_val = ""
    if 'form_rating_val' not in st.session_state:
        st.session_state.form_rating_val = 5
    if 'form_product_val' not in st.session_state:
        st.session_state.form_product_val = ""
    
    with st.form(key="review_form"):
        col_form1, col_form2 = st.columns([2, 1])
        
        with col_form1:
            form_text = st.text_area(
                "Текст отзыва", 
                height=150, 
                placeholder="Расскажите о вашем опыте использования товара...",
                value=st.session_state.form_text_val,
                key="form_text_unique",
                label_visibility="collapsed"
            )
        
        with col_form2:
            form_rating = st.slider("Ваша оценка", 1, 5, st.session_state.form_rating_val, key="form_rating_unique")
            available_products = st.session_state.df['product'].unique()[:50]
            default_idx = 0
            if st.session_state.form_product_val in available_products:
                default_idx = list(available_products).index(st.session_state.form_product_val)
            form_product = st.selectbox("Товар", available_products, index=default_idx, key="form_product_unique", label_visibility="collapsed")
        
        submit_button = st.form_submit_button("Отправить отзыв", type="primary", use_container_width=True)
    
    if submit_button:
        if form_text and len(form_text.strip()) > 10:
            with st.spinner("Анализ тональности..."):
                pred = st.session_state.classifier.predict_sentiment(form_text)
            
            st.success("Отзыв успешно отправлен!")
            
            col_pred1, col_pred2 = st.columns(2)
            with col_pred1:
                bg_color = '#48bb78' if pred['sentiment']=='позитивный' else '#f56565'
                st.markdown(f"""
                <div style="background: {bg_color}; padding: 1rem; border-radius: 8px; text-align: center; color: white;">
                    <strong>Тональность:</strong><br>
                    <span style="font-size: 1.2em;">
                        {pred['sentiment'].upper()}
                    </span>
                </div>
                """, unsafe_allow_html=True)
            with col_pred2:
                if pred['confidence']:
                    st.markdown(f"""
                    <div style="background: #4a5568; padding: 1rem; border-radius: 8px; text-align: center; color: white;">
                        <strong>Уверенность:</strong><br>
                        <span style="font-size: 1.2em">{pred['confidence']*100:.1f}%</span>
                    </div>
                    """, unsafe_allow_html=True)
            
            if pred['probabilities']:
                prob_df = pd.DataFrame({
                    'Тональность': ['Негатив', 'Позитив'],
                    'Вероятность': [
                        pred['probabilities'][0]*100, 
                        pred['probabilities'][1]*100
                    ]
                })
                fig_prob = px.bar(prob_df, x='Тональность', y='Вероятность', 
                                 color='Тональность', 
                                 color_discrete_map={'Негатив': '#fc8181', 'Позитив': '#68d391'})
                fig_prob.update_layout(
                    showlegend=False, 
                    height=200, 
                    margin=dict(t=10, b=10, l=10, r=10),
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='#e2e8f0')
                )
                st.plotly_chart(fig_prob, use_container_width=True)
            
            # Сохранение в БД
            new_review = pd.DataFrame([{
                'text': form_text.strip(),
                'rating': form_rating,
                'sentiment': 1 if form_rating >= 4 else 0,
                'product': form_product,
                'date': datetime.now(),
                'user_id': st.session_state.user_id,
                'user_name': f"User_{st.session_state.user_id[-4:]}",
                'phone': mask_phone("+79991234567"),
                'summary': form_text[:50] + "..." if len(form_text) > 50 else form_text
            }])
            
            st.session_state.df = pd.concat([st.session_state.df, new_review], ignore_index=True)
            save_to_sqlite(st.session_state.df)
            
            logger.info("Новый отзыв добавлен", extra={
                'action': 'add_review', 
                'user_id': st.session_state.user_id, 
                'result': 'success',
                'rating': form_rating,
                'sentiment_pred': pred['sentiment']
            })
            
            # Очистка формы
            st.session_state.form_text_val = ""
            st.session_state.form_rating_val = 5
            st.session_state.form_product_val = ""
            
            st.rerun()
            
        else:
            st.error("Пожалуйста, введите текст отзыва (минимум 10 символов)")
    
    if submit_button:
        st.session_state.preview_text_area = ""
# ВКЛАДКА 2: АНАЛИТИКА
with tab2:
    st.header("Аналитика отзывов")
    df = st.session_state.df
    
    col_kpi1, col_kpi2, col_kpi3, col_kpi4 = st.columns(4)
    with col_kpi1:
        today_count = len(df[df['date'].dt.date == datetime.now().date()]) if 'date' in df.columns else 0
        st.metric("Всего отзывов", f"{len(df):,}", delta=f"{today_count} сегодня")
    with col_kpi2:
        today_rating = df[df['date'].dt.date == datetime.now().date()]['rating'].mean() if 'date' in df.columns and len(df[df['date'].dt.date == datetime.now().date()]) > 0 else df['rating'].mean()
        st.metric("Средний рейтинг", f"{df['rating'].mean():.2f}", delta=f"{today_rating:.2f} сегодня")
    with col_kpi3:
        pos_count = (df['sentiment'] == 1).sum()
        st.metric("Позитивных", f"{pos_count:,} ({pos_count/len(df)*100:.1f}%)")
    with col_kpi4:
        neg_count = (df['sentiment'] == 0).sum()
        st.metric("Негативных", f"{neg_count:,} ({neg_count/len(df)*100:.1f}%)")
    
    st.divider()
    
    col_chart1, col_chart2 = st.columns(2)
    
    with col_chart1:
        st.subheader("Распределение оценок")
        fig_rating = px.histogram(
            df, x='rating', nbins=5, 
            title='Распределение оценок (1-5)',
            color='sentiment',
            color_discrete_map={0: '#dc3545', 1: '#28a745'},
            labels={'rating': 'Оценка', 'count': 'Количество'}
        )
        fig_rating.update_layout(barmode='group', height=350, margin=dict(t=40, b=10, l=10, r=10))
        st.plotly_chart(fig_rating, use_container_width=True)
    
    with col_chart2:
        st.subheader("Динамика отзывов")
        df_chart = df.copy()
        df_chart['date_only'] = df_chart['date'].dt.date
        daily = df_chart.groupby('date_only').size().reset_index(name='count')
        daily = daily.sort_values('date_only').tail(30)  
        
        fig_time = px.line(
            daily, x='date_only', y='count',
            title='Количество отзывов по дням',
            markers=True
        )
        fig_time.update_layout(height=350, margin=dict(t=40, b=10, l=10, r=10), xaxis_title="Дата", yaxis_title="Отзывов")
        st.plotly_chart(fig_time, use_container_width=True)
    
    st.subheader("Облако слов")
    col_wc1, col_wc2 = st.columns([3, 1])
    with col_wc1:
        sentiment_filter = st.radio("Фильтр тональности:", ["Все", "Позитивные", "Негативные"], horizontal=True)
        sentiment_val = None if sentiment_filter == "Все" else (1 if sentiment_filter == "Позитивные" else 0)
        
        text_for_wc = get_word_cloud_text(df, sentiment_val)
        if text_for_wc.strip():
            wc = WordCloud(width=800, height=400, background_color='white', colormap='viridis', min_font_size=10).generate(text_for_wc)
            fig_wc, ax = plt.subplots(figsize=(10, 5))
            ax.imshow(wc, interpolation='bilinear')
            ax.axis('off')
            st.pyplot(fig_wc, bbox_inches='tight')
        else:
            st.info("Нет данных для отображения облака слов")
    
    with col_wc2:
        st.markdown("### Топ-5 слов в негативных отзывах")
        neg_texts = df[df['sentiment'] == 0]['text'].astype(str)
        if len(neg_texts) > 0:
            top_neg = extract_top_words(neg_texts.tolist(), n=5)
            for i, word in enumerate(top_neg, 1):
                st.markdown(f"{i}. `{word}`")
        else:
            st.info("Нет негативных отзывов")
    
    st.divider()
    
    # Статистика по товарам 
    st.subheader("Топ-10 товаров по популярности")
    product_stats = df.groupby('product').agg({
        'rating': ['mean', 'count'],
        'sentiment': 'mean'
    }).round(2).reset_index()
    product_stats.columns = ['Товар', 'Средний рейтинг', 'Количество отзывов', 'Доля позитива']
    product_stats['Доля позитива'] = (product_stats['Доля позитива'] * 100).round(1).astype(str) + '%'
    product_stats['Средний рейтинг'] = product_stats['Средний рейтинг'].apply(lambda x: f"{x:.2f}")
    
    st.dataframe(
        product_stats.sort_values('Количество отзывов', ascending=False).head(10),
        use_container_width=True,
        hide_index=True
    )

# ВКЛАДКА 3: СТАТИСТИКА ПО ТОВАРАМ 
with tab3:
    st.header("Детальная статистика по товарам")
    df = st.session_state.df
    
    all_products = sorted(df['product'].unique())
    selected_product = st.selectbox("Выберите товар для детального анализа", ["Все товары"] + all_products)
    
    if selected_product != "Все товары":
        df_filtered = df[df['product'] == selected_product]
        st.markdown(f"### Статистика для: **{selected_product}**")
    else:
        df_filtered = df
        st.markdown("### Статистика: **Все товары**")
    
    col_stat1, col_stat2, col_stat3, col_stat4 = st.columns(4)
    with col_stat1:
        st.metric("Отзывов", f"{len(df_filtered):,}")
    with col_stat2:
        st.metric("Средний рейтинг", f"{df_filtered['rating'].mean():.2f}")
    with col_stat3:
        pos_pct = df_filtered['sentiment'].mean() * 100
        st.metric("Доля позитива", f"{pos_pct:.1f}%")
    with col_stat4:
        st.metric("Уникальных пользователей", f"{df_filtered['user_id'].nunique():,}")
    
    st.divider()
    
    col_prod1, col_prod2 = st.columns(2)
    
    with col_prod1:
        st.subheader("Распределение оценок")
        fig_prod_rating = px.histogram(
            df_filtered, x='rating', nbins=5,
            color='sentiment',
            color_discrete_map={0: '#dc3545', 1: '#28a745'},
            labels={'rating': 'Оценка', 'count': 'Количество'}
        )
        fig_prod_rating.update_layout(barmode='group', height=300, margin=dict(t=10, b=10, l=10, r=10), showlegend=False)
        st.plotly_chart(fig_prod_rating, use_container_width=True)
    
    with col_prod2:
        st.subheader("Динамика")
        df_temp = df_filtered.copy()
        df_temp['date_only'] = df_temp['date'].dt.date
        daily_prod = df_temp.groupby('date_only').size().reset_index(name='count')
        daily_prod = daily_prod.sort_values('date_only').tail(14)
        
        fig_prod_time = px.area(
            daily_prod, x='date_only', y='count',
            labels={'date_only': 'Дата', 'count': 'Отзывов'}
        )
        fig_prod_time.update_layout(height=300, margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(fig_prod_time, use_container_width=True)
    
    st.subheader("Детальная таблица")
    if selected_product == "Все товары":
        product_detail = df.groupby('product').agg({
            'rating': ['mean', 'std', 'count'],
            'sentiment': ['mean', 'sum'],
            'user_id': 'nunique'
        }).round(3).reset_index()
        product_detail.columns = [
            'Товар', 'Средний рейтинг', 'Стд отклонение', 'Всего отзывов', 
            'Доля позитива', 'Позитивных (шт)', 'Уникальных пользователей'
        ]
        product_detail['Доля позитива'] = (product_detail['Доля позитива'] * 100).round(1).astype(str) + '%'
    else:
        product_detail = df_filtered.groupby('product').agg({
            'rating': ['mean', 'std', 'count'],
            'sentiment': ['mean', 'sum'],
            'user_id': 'nunique'
        }).round(3).reset_index()
        product_detail.columns = [
            'Товар', 'Средний рейтинг', 'Стд отклонение', 'Всего отзывов', 
            'Доля позитива', 'Позитивных (шт)', 'Уникальных пользователей'
        ]
        product_detail['Доля позитива'] = (product_detail['Доля позитива'] * 100).round(1).astype(str) + '%'
    
    st.dataframe(product_detail, use_container_width=True, hide_index=True)

# ВКЛАДКА 4: СРАВНЕНИЕ МОДЕЛЕЙ
with tab4:
    st.header("Сравнение моделей классификации")
    
    st.subheader("Метрики моделей")
    
    results = []
    for name, res in st.session_state.classifier.results.items():
        row = {'Модель': name}
        for k, v in res['metrics'].items():
            if k not in ['roc_curve', 'y_pred', 'y_proba']:
                if isinstance(v, float):
                    row[k.upper()] = f"{v:.3f}"
                else:
                    row[k.upper()] = str(v)
        results.append(row)
    
    metrics_df = pd.DataFrame(results)
    
    def highlight_best(s):
        if s.name in ['ACCURACY', 'PRECISION', 'RECALL', 'F1', 'ROC_AUC']:
            try:
                nums = [float(x) for x in s if isinstance(x, str) and x.replace('.','',1).isdigit()]
                if nums:
                    best = max(nums)
                    return ['background-color: #d4edda; color: #155724; font-weight: bold' if float(x)==best else '' for x in s]
            except:
                pass
        return [''] * len(s)
    
    st.dataframe(
        metrics_df.style.apply(highlight_best, subset=metrics_df.columns[1:]),
        use_container_width=True,
        hide_index=True
    )
    
    st.subheader("ROC-кривые")
    fig_roc = go.Figure()
    
    colors = px.colors.qualitative.Set2
    for idx, (name, res) in enumerate(st.session_state.classifier.results.items()):
        if 'roc_curve' in res['metrics'] and res['metrics']['roc_curve']:
            fpr, tpr = res['metrics']['roc_curve']
            auc_val = res['metrics'].get('roc_auc', 0)
            fig_roc.add_trace(go.Scatter(
                x=fpr, y=tpr,
                mode='lines',
                name=f"{name} (AUC={auc_val:.3f})",
                line=dict(color=colors[idx % len(colors)], width=2)
            ))
    
    fig_roc.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        line=dict(dash='dash', color='gray'),
        name='Случайный классификатор'
    ))
    
    fig_roc.update_layout(
        title="Сравнение ROC-кривых",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        height=400,
        hovermode='x unified'
    )
    st.plotly_chart(fig_roc, use_container_width=True)

    st.divider()
    st.subheader("Персональные рекомендации")
    
    try:
        cf = CollaborativeFiltering(st.session_state.df[['user_id', 'product', 'rating']].copy())
        cf.build_matrix()
        recs = cf.recommend(st.session_state.user_id, top_n=5)
        
        if recs:
            for i, prod in enumerate(recs, 1):
                prod_df = st.session_state.df[st.session_state.df['product'] == prod]
                avg_rating = prod_df['rating'].mean() if len(prod_df) > 0 else 0
                review_count = len(prod_df)
                
                # ИСПРАВЛЕНО: явный цвет текста + улучшенный стиль
                st.markdown(f"""
                <div style="background: linear-gradient(135deg, #667eea15 0%, #764ba215 100%); 
                            padding: 1rem; border-radius: 8px; margin: 0.8rem 0; 
                            border-left: 4px solid #667eea;
                            color: #2d3748; box-shadow: 0 2px 4px rgba(0,0,0,0.1);">
                    <strong style="color: #2d3748; font-size: 1.1em;">{i}. {prod}</strong><br>
                    <span style="color: #4a5568; font-size: 0.9em;">
                        Средний рейтинг: <strong style="color: #667eea;">{avg_rating:.2f}</strong> | 
                        Отзывов: <strong style="color: #764ba2;">{review_count}</strong>
                    </span>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("Недостаточно данных для персонализации. Оцените 3+ разных товара, чтобы получать рекомендации.")
    except Exception as e:
        st.warning(f"Не удалось сформировать рекомендации: {e}")
    
    with st.expander("Подробная информация о моделях"):
        st.markdown("""
        **Используемые модели:**
        - **LogisticRegression** — линейная модель, быстрая и интерпретируемая
        - **RandomForest** — ансамбль деревьев, устойчив к переобучению
        - **XGBoost** — градиентный бустинг, высокая точность
        - **MLPClassifier** — нейросеть, может улавливать сложные паттерны
        - **CatBoost** — современный бустинг, работает с категориальными признаками
        
        **Метрики:**
        - **Accuracy** — доля правильных предсказаний
        - **Precision** — точность (какая доля предсказанных позитивных действительно позитивна)
        - **Recall** — полнота (какая доля реальных позитивных найдена)
        - **F1** — гармоническое среднее Precision и Recall
        - **ROC-AUC** — площадь под ROC-кривой, чем ближе к 1, тем лучше
        """)

# ВКЛАДКА 5: КЛАСТЕРИЗАЦИЯ
with tab5:
    st.header("Кластеризация отзывов")
    
    if 'clustered_df' not in st.session_state:
        with st.spinner("Выполняется кластеризация (может занять 1-2 минуты)..."):
            sample_df = st.session_state.df.head(1000).copy()
            clustered, embeddings, labels = cluster_reviews(sample_df)
            st.session_state.clustered_df = clustered
            st.session_state.embeddings = embeddings
            st.session_state.labels = labels
            logger.info("Кластеризация завершена", extra={'action': 'clustering', 'user_id': st.session_state.user_id, 'result': 'success'})
    
    clustered_df = st.session_state.clustered_df
    
    col_viz1, col_viz2 = st.columns([3, 1])
    with col_viz2:
        viz_method = st.radio("Метод:", ['PCA', 't-SNE'], horizontal=True)
        cluster_count = st.slider("Количество кластеров (KMeans)", 2, 10, 5)
    
    if 'prev_cluster_count' not in st.session_state or st.session_state.prev_cluster_count != cluster_count:
        with st.spinner("Обновление кластеров..."):
            from sklearn.cluster import KMeans
            kmeans = KMeans(n_clusters=cluster_count, random_state=42, n_init=10)
            new_labels = kmeans.fit_predict(st.session_state.embeddings)
            st.session_state.clustered_df['cluster'] = new_labels
            st.session_state.labels = new_labels
            st.session_state.prev_cluster_count = cluster_count
    
    with col_viz1:
        fig_clusters = visualize_clusters(
            st.session_state.embeddings, 
            st.session_state.labels, 
            method=viz_method.lower(),
            df=st.session_state.clustered_df
        )
        fig_clusters.update_layout(height=450)
        st.plotly_chart(fig_clusters, use_container_width=True)
    
    st.subheader("Статистика кластеров")
    cluster_stats = get_cluster_stats(st.session_state.clustered_df)
    
    if not cluster_stats.empty:
        cluster_stats['pos_ratio'] = (cluster_stats['pos_ratio'] * 100).round(1).astype(str) + '%'
        cluster_stats_display = cluster_stats[['cluster', 'size', 'pos_ratio', 'top_words']].copy()
        cluster_stats_display.columns = ['Кластер', 'Размер', 'Доля позитива', 'Топ-10 слов']
        
        st.dataframe(cluster_stats_display, use_container_width=True, hide_index=True)
    else:
        st.info("Нет данных для отображения статистики кластеров")
    
    st.subheader("Примеры отзывов")
    
    available_clusters = sorted(st.session_state.clustered_df['cluster'].dropna().unique())
    if available_clusters:
        selected_cluster = st.selectbox("Выберите кластер для просмотра", available_clusters)
        
        examples = st.session_state.clustered_df[
            st.session_state.clustered_df['cluster'] == selected_cluster
        ].head(5)
        
        for idx, row in examples.iterrows():
            sentiment_icon = "+" if row['sentiment'] == 1 else "-"
            with st.expander(f"{sentiment_icon} {row['summary'] or row['text'][:60]}..."):
                st.markdown(f"**Текст:** {row['text']}")
                st.caption(f"Рейтинг: {row['rating']} | Товар: {row['product']} | Тональность: {'Позитив' if row['sentiment']==1 else 'Негатив'}")
    else:
        st.info("Нет кластеров для отображения")

# ФУТЕР
st.markdown("---")
col_f1, col_f2, col_f3 = st.columns(3)
with col_f1:
    st.caption(f"Обновлено: {datetime.now().strftime('%H:%M:%S')}")
with col_f2:
    st.caption(f"Персональные данные защищены | Версия 1.0")
with col_f3:
    st.caption(f"Пользователь: {st.session_state.user_id}")

logger.info("Страница отображена", extra={'action': 'page_view', 'user_id': st.session_state.user_id, 'result': 'success'})


# ВКЛАДКА 6: ПРОСМОТР ЛОГОВ (простая версия, без админ-проверки)
with tab6:
    st.header("Логи приложения")
    
    # Проверка существования файла
    if not os.path.exists(LOG_FILE):
        st.error(f"Файл логов не найден: `{LOG_FILE}`")
        st.info("Логи создаются после первых действий в приложении")
        st.stop()
    
    # Настройки отображения
    col_opt1, col_opt2 = st.columns(2)
    with col_opt1:
        n_lines = st.slider("Количество строк", 10, 500, 50, 10)
    with col_opt2:
        sort_order = st.radio("Порядок", ["Сначала новые", "Сначала старые"], horizontal=True)
    
    # Чтение логов через функцию из utils
    from src.utils import read_log_file
    
    with st.spinner("Загрузка..."):
        raw_logs = read_log_file(lines_count=n_lines, reverse=(sort_order == "Сначала новые"))
    
    # Статистика
    if raw_logs and "Ошибка" not in raw_logs[0] and "не найден" not in raw_logs[0]:
        col_stat1, col_stat2, col_stat3 = st.columns(3)
        with col_stat1:
            st.metric("Всего записей", len(raw_logs))
        with col_stat2:
            errors = sum(1 for l in raw_logs if "| ERROR |" in l.upper())
            st.metric("Ошибки", errors, delta_color="inverse")
        with col_stat3:
            warnings = sum(1 for l in raw_logs if "| WARNING |" in l.upper())
            st.metric("Предупреждения", warnings)
        
        st.divider()
        
        # Фильтр по уровню
        log_level = st.selectbox("Фильтр по уровню", ["Все", "INFO", "ERROR", "WARNING"], index=0)
        if log_level != "Все":
            raw_logs = [l for l in raw_logs if f"| {log_level} |" in l]
            st.caption(f"Показано {len(raw_logs)} записей уровня {log_level}")
        
        # Поиск
        search = st.text_input("Поиск по тексту", placeholder="user_id, action, error...")
        if search:
            raw_logs = [l for l in raw_logs if search.lower() in l.lower()]
            st.caption(f"Найдено {len(raw_logs)} совпадений")
        
        # Отображение
        if raw_logs:
            log_text = '\n'.join(raw_logs)
            st.code(log_text, language="log")
            
            # Кнопка скачивания
            st.download_button(
                label="Скачать логи (TXT)",
                data=log_text,
                file_name=f"app_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain",
                use_container_width=True
            )
        else:
            st.info("Ничего не найдено по заданным фильтрам")
    else:
        # Обработка ошибок чтения
        st.warning("⚠️" + (raw_logs[0] if raw_logs else "Неизвестная ошибка"))