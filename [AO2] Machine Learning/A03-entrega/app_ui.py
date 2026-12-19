import joblib
import pandas as pd
import spacy
import streamlit as st

# Configuração da Página
st.set_page_config(page_title="Triagem de suporte", page_icon="")


# --- Carregamento de recursos cacheado para não recarregar a cada clique ---
@st.cache_resource
def carregar_modelos():
    modelo_cat = joblib.load("modelo_categoria.pkl")
    modelo_resp = joblib.load("modelo_responsavel.pkl")
    return modelo_cat, modelo_resp


@st.cache_resource
def carregar_nlp():
    return spacy.load("pt_core_news_sm")


try:
    modelo_categoria, modelo_responsavel = carregar_modelos()
    nlp = carregar_nlp()
except Exception as e:
    st.error(
        "Erro: Execute primeiro o script 'model-creator.py' para gerar os arquivos "
        "'modelo_categoria.pkl' e 'modelo_responsavel.pkl'."
    )
    st.exception(e)
    st.stop()


# --- Lógica de Processamento ---
def analisar_chamado(texto_usuario):
    # 1. Processamento linguístico (spaCy)
    doc = nlp(str(texto_usuario))

    # Extrair entidades para mostrar inteligência
    entidades = [(ent.text, ent.label_) for ent in doc.ents]

    # Limpeza alinhada ao pré-processamento do treino
    texto_limpo = " ".join([
        token.lemma_.lower()
        for token in doc
        if not token.is_punct and not token.is_space
    ])

    # 2. Predição de Categoria e Profissional Responsável
    categoria_predita = modelo_categoria.predict([texto_limpo])[0]
    responsavel_predito = modelo_responsavel.predict([texto_limpo])[0]

    # Confiança da categoria (se o classificador suportar predict_proba)
    confianca_cat = None
    if hasattr(modelo_categoria, "predict_proba"):
        probs_cat = modelo_categoria.predict_proba([texto_limpo])[0]
        confianca_cat = max(probs_cat) * 100

    # Confiança do responsável (se o classificador suportar predict_proba)
    confianca_resp = None
    if hasattr(modelo_responsavel, "predict_proba"):
        probs_resp = modelo_responsavel.predict_proba([texto_limpo])[0]
        confianca_resp = max(probs_resp) * 100

    return (
        categoria_predita,
        confianca_cat,
        responsavel_predito,
        confianca_resp,
        entidades,
    )


# --- Interface Gráfica (Chat) ---
st.title("Triagem de suporte")
st.markdown("Descreva o problema em poucas palavras.")

# Inicializar histórico do chat
if "messages" not in st.session_state:
    st.session_state.messages = []

# Exibir mensagens anteriores
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Input do usuário
if prompt := st.chat_input("Ex: O servidor AWS parou de responder..."):
    # 1. Exibir mensagem do usuário
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 2. Processar a resposta da IA
    categoria, conf_cat, responsavel, conf_resp, ents = analisar_chamado(prompt)

    conf_cat_txt = f"`{conf_cat:.2f}%`" if conf_cat is not None else "N/A"
    conf_resp_txt = f"`{conf_resp:.2f}%`" if conf_resp is not None else "N/A"

    # Montar resposta formatada
    resposta_md = f"""
- **Análise do Chamado:**
- **Categoria prevista:** **{categoria}** (Confiança: {conf_cat_txt})
- **Profissional recomendado:** **{responsavel}** (Confiança: {conf_resp_txt})
"""

    if ents:
        resposta_md += "\n\n**Entidades Detectadas:**"
        for ent in ents:
            resposta_md += f"\n- *{ent[0]}* ({ent[1]})"

    # Ação sugerida baseada na categoria
    acoes = {
        "Infraestrutura": "Encaminhando para equipe N2 - SysAdmin.",
        "Acesso": "Verificando logs de autenticação e AD.",
        "Hardware": "Abrindo ordem de serviço para suporte de campo.",
        "Software": "Verificando disponibilidade de licenças.",
    }
    resposta_md += f"\n\n⚙️ **Ação:** {acoes.get(categoria, f'Encaminhando para {responsavel}.')}"

    # 3. Exibir resposta
    with st.chat_message("assistant"):
        st.markdown(resposta_md)
    st.session_state.messages.append({"role": "assistant", "content": resposta_md})
