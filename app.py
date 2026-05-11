import streamlit as st
from PIL import Image
import numpy as np
from sklearn.cluster import KMeans

# Configuración de la página
st.set_page_config(page_title="Cuantización de Color con K-Means", layout="wide")
st.title("🎨 Cuantización de Color con K-Means")
st.write("Sube una imagen y simplifica sus colores usando inteligencia artificial")

# Sidebar con controles
st.sidebar.header("Configuración")
k = st.sidebar.slider("Número de colores (k)", min_value=2, max_value=32, value=8)

# Subir imagen
imagen_subida = st.file_uploader("Sube tu imagen", type=["jpg", "jpeg", "png"])

if imagen_subida is not None:
    # Abrir imagen
    imagen = Image.open(imagen_subida).convert("RGB")
    imagen_array = np.array(imagen)
    
    # Preparar píxeles para K-Means
    alto, ancho, canales = imagen_array.shape
    pixeles = imagen_array.reshape(-1, 3).astype(float)
    
    # Aplicar K-Means
    with st.spinner("Procesando imagen..."):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(pixeles)
        colores = kmeans.cluster_centers_[kmeans.labels_]
        imagen_resultado = colores.reshape(alto, ancho, 3).astype(np.uint8)
    
    # Mostrar resultados
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Imagen Original")
        st.image(imagen, use_column_width=True)
    with col2:
        st.subheader(f"Imagen con {k} colores")
        st.image(imagen_resultado, use_column_width=True)
    
    # Botón de descarga
    imagen_final = Image.fromarray(imagen_resultado)
    import io
    buffer = io.BytesIO()
    imagen_final.save(buffer, format="PNG")
    st.download_button(
        label="Descargar imagen",
        data=buffer.getvalue(),
        file_name="imagen_kmeans.png",
        mime="image/png"
    )