import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf

st.set_page_config(page_title="EcoSpace AI", page_icon="🌍")
st.title("🌍 EcoSpace AI: Космический мониторинг воздуха")
st.write("Загрузите спутниковый снимок Sentinel-2 для оценки экологической обстановки и уровня задымлённости.")

@st.cache_resource
def load_ai():
    return tf.keras.models.load_model("ecospace_model.keras")

model = load_ai()
uploaded_file = st.file_uploader("Выберите снимок из космоса...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Анализируемый спутниковый снимок", use_container_width=True)
    
    img_resized = image.resize((224, 224))
    arr = np.expand_dims(np.array(img_resized, dtype=np.float32), axis=0)
    pred = float(model.predict(arr)[0][0])
    
    st.divider()
    if pred > 0.5:
        confidence = pred * 100
        st.error(f"🚨 Высокая нагрузка на атмосферу / Смог (Уверенность ИИ: {confidence:.1f}%)")
        st.info("💡 Рекомендация: требуется усиление зелёного пояса и мониторинг выбросов в данном секторе.")
    else:
        confidence = (1 - pred) * 100
        st.success(f"🌿 Чистый воздух / Экологическая норма (Уверенность ИИ: {confidence:.1f}%)")
        st.info("💡 Рекомендация: состояние атмосферы и озеленения в пределах нормы.")
