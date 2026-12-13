import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf

st.set_page_config(page_title="EcoSpace AI", page_icon="🛰️", layout="wide")

# Боковая панель с информацией о проекте
with st.sidebar:
    st.title("🛰️ EcoSpace AI")
    st.caption("Космический мониторинг атмосферы и озеленения")
    st.divider()
    st.markdown("**Технологии:**\n* Снимки: Sentinel-2 (ESA)\n* Модель: MobileNetV2 (CNN)\n* Конкурс: YRYS AI Startup")
    st.info("Загрузите спутниковый снимок в формате JPG или PNG для мгновенного анализа.")

# Главный заголовок
st.title("🌍 Мониторинг экологии и воздуха из космоса")
st.write("Система искусственного интеллекта для выявления смога, промышленных выбросов и оценки зелёных зон.")

@st.cache_resource
def load_ai():
    return tf.keras.models.load_model("ecospace_model.keras")

model = load_ai()
uploaded_file = st.file_uploader("📤 Загрузите спутниковый снимок района", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    
    # Расчёт нейросети
    img_resized = image.resize((224, 224))
    arr = np.expand_dims(np.array(img_resized, dtype=np.float32), axis=0)
    pred = float(model.predict(arr)[0][0])
    
    st.divider()
    # Делим экран на 2 колонки: слева фото, справа аналитика
    col1, col2 = st.columns([1.2, 1])
    
    with col1:
        st.image(image, caption="Спутниковый снимок (Sentinel-2)", use_container_width=True)
        
    with col2:
        st.subheader("📊 Результаты ИИ-анализа")
        if pred > 0.5:
            confidence = pred * 100
            st.metric(label="Статус атмосферы", value="КРИТИЧЕСКИЙ (СМОГ)", delta="-Высокая нагрузка", delta_color="inverse")
            st.metric(label="Уверенность нейросети", value=f"{confidence:.1f}%")
            st.progress(int(confidence))
            st.error("🚨 Обнаружена высокая задымлённость или дефицит зелёного покрова.")
            st.warning("💡 **Рекомендация:** усиление буферного озеленения и экологический аудит ближайших промзон.")
        else:
            confidence = (1 - pred) * 100
            st.metric(label="Статус атмосферы", value="НОРМА (ЧИСТЫЙ ВОЗДУХ)", delta="+Благоприятно")
            st.metric(label="Уверенность нейросети", value=f"{confidence:.1f}%")
            st.progress(int(confidence))
            st.success("🌿 Воздушный бассейн и зелёный каркас в пределах нормы.")
            st.info("💡 **Рекомендация:** поддержание текущего баланса застройки и зелёных зон.")
