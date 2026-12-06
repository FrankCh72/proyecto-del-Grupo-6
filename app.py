import streamlit as st
import fitz
import numpy as np
from google import genai

# ----------------------------------
# 1. CONFIGURACION DE LA PAGINA
# ----------------------------------

st.set_page_config(
    page_title="Asistente RAG",
    page_icon="📚",
    layout="centered"
)

st.title("📚 Asistente RAG")
st.write(
    "Consulta tus documentos PDF utilizando inteligencia artificial."
)

# ----------------------------------
# 2. CONECTAR CON GEMINI
# ----------------------------------

try:
    api_key = st.secrets["GEMINI_API_KEY"]
    client = genai.Client(api_key=api_key)
except Exception:
    st.error(
        "No se encontro la API Key. "
        "Revisa el archivo secrets.toml."
    )
    st.stop()


# ----------------------------------
# 3. LEER EL DOCUMENTO PDF
# ----------------------------------

def leer_pdf(archivo):
    documento = fitz.open(
        stream=archivo.getvalue(),
        filetype="pdf"
    )
    paginas = []

    for numero, pagina in enumerate(documento):
        texto = pagina.get_text("text")
        if texto.strip():
            paginas.append({
                "pagina": numero + 1,
                "texto": texto
            })

    documento.close()
    return paginas


# ----------------------------------
# 4. DIVIDIR EL TEXTO EN FRAGMENTOS
# ----------------------------------

def crear_fragmentos(paginas):
    fragmentos = []
    tamano = 1000
    solapamiento = 150

    for pagina in paginas:
        texto = pagina["texto"]
        inicio = 0

        while inicio < len(texto):
            fragmento = texto[inicio:inicio + tamano]
            if fragmento.strip():
                fragmentos.append({
                    "texto": fragmento,
                    "pagina": pagina["pagina"]
                })
            inicio += tamano - solapamiento

    return fragmentos


# ----------------------------------
# 5. GENERAR EMBEDDINGS Y BUSCAR
# ----------------------------------

def generar_embeddings(textos, tamano_lote=100):
    vectores = []
    for i in range(0, len(textos), tamano_lote):
        lote = textos[i:i + tamano_lote]
        respuesta = client.models.embed_content(
            model="gemini-embedding-001",
            contents=lote
        )
        vectores.extend(e.values for e in respuesta.embeddings)
    return np.array(vectores)


def buscar_fragmentos(pregunta, fragmentos, embeddings, top_k=4):
    emb_pregunta = generar_embeddings([pregunta])[0]

    normas = np.linalg.norm(embeddings, axis=1) * np.linalg.norm(emb_pregunta)
    similitudes = np.dot(embeddings, emb_pregunta) / np.where(normas == 0, 1e-10, normas)

    indices = np.argsort(similitudes)[-top_k:][::-1]

    resultados = []
    for idx in indices:
        resultados.append({
            "texto": fragmentos[idx]["texto"],
            "pagina": fragmentos[idx]["pagina"],
            "puntuacion": float(similitudes[idx])
        })

    return resultados


# ----------------------------------
# 6. GENERAR RESPUESTA CON GEMINI
# ----------------------------------

def generar_respuesta(pregunta, resultados):
    contexto = ""
    for i, resultado in enumerate(resultados):
        contexto += (
            f"\n[F{i+1}] "
            f"Pagina: {resultado['pagina']}\n"
            f"{resultado['texto']}\n"
        )

    instrucciones = f"""
    Eres un asistente que responde preguntas
    utilizando exclusivamente los fragmentos
    proporcionados.

    REGLAS:

1. Utiliza solamente la informacion del contexto.
2. No inventes informacion.
3. Si no encuentras la respuesta, indica:
       "No hay evidencia suficiente en el documento".
4. Puedes identificar los fragmentos usando
       etiquetas como [F1] o [F2].
5. Responde en español y de manera clara.

    CONTEXTO:
    {contexto}

    PREGUNTA:
    {pregunta}

    RESPUESTA:
    """

    respuesta = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=instrucciones
    )
    return respuesta.text


# ----------------------------------
# 7. INTERFAZ DE USUARIO
# ----------------------------------

archivo = st.file_uploader(
    "Sube tu documento PDF",
    type=["pdf"]
)

if archivo is not None:
    if st.session_state.get("nombre_pdf") != archivo.name:
        st.session_state.pop("fragmentos", None)
        st.session_state.pop("embeddings", None)

    st.success(f"Documento cargado: {archivo.name}")

    if st.button("Procesar documento"):
        with st.spinner("Extrayendo texto y generando embeddings..."):
            paginas = leer_pdf(archivo)

            if not paginas:
                st.error(
                    "No se encontro texto en el PDF. "
                    "Puede ser un documento escaneado."
                )
            else:
                fragmentos = crear_fragmentos(paginas)
                textos = [f["texto"] for f in fragmentos]
                embeddings = generar_embeddings(textos)

                st.session_state["fragmentos"] = fragmentos
                st.session_state["embeddings"] = embeddings
                st.session_state["nombre_pdf"] = archivo.name

                st.success(
                    f"Documento procesado: "
                    f"{len(paginas)} paginas y "
                    f"{len(fragmentos)} fragmentos."
                )


# ----------------------------------
# 8. REALIZAR CONSULTAS
# ----------------------------------

if "fragmentos" in st.session_state and "embeddings" in st.session_state:
    st.divider()
    st.subheader("Realizar una consulta")

    pregunta = st.text_input("Escribe tu pregunta:")

    if st.button("Consultar documento"):
        if not pregunta.strip():
            st.warning("Escribe una pregunta.")
        else:
            with st.spinner("Buscando fragmentos y generando respuesta..."):
                try:
                    resultados = buscar_fragmentos(
                        pregunta,
                        st.session_state["fragmentos"],
                        st.session_state["embeddings"]
                    )
                    respuesta = generar_respuesta(pregunta, resultados)

                    st.subheader("Respuesta")
                    st.write(respuesta)

                    st.subheader("Fuentes utilizadas")
                    for i, resultado in enumerate(resultados):
                        with st.expander(
                            f"Fragmento {i+1} - Página {resultado['pagina']} "
                            f"(Similitud: {resultado['puntuacion']:.2f})"
                        ):
                            st.write(st.session_state["nombre_pdf"])
                            st.write(resultado["texto"])

                except Exception as error:
                    st.error(f"Error al generar respuesta: {error}")