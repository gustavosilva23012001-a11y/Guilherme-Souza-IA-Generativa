# ETAPA 1: IMPORTAÇÃO DAS BIBLIOTECAS
import joblib  # lib para exportar e importar modelos de machine learning
import pandas as pd  # lib para trabalhar com planilhas, tabelas
import spacy  # lib para trabalhar com processamento de linguagem natural
from sklearn.ensemble import RandomForestClassifier  # algoritmo de classificação solicitado no desafio
from sklearn.feature_extraction.text import TfidfVectorizer  # lib para transformar texto em numeros
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)  # métricas para avaliar os modelos
from sklearn.model_selection import train_test_split  # divide os dados em dados de teste e dados de treino
from sklearn.pipeline import make_pipeline  # conecta os fluxos do processamento

# ETAPA 2: CARREGAMENTO DO DATASET E ANÁLISE INICIAL
print("Carregando dataset...")

df = pd.read_csv("dataset_chamados_com_responsavel.csv")  # lê o arquivo atualizado de chamados
df = df.dropna(subset=["texto", "categoria", "responsável"]).copy()  # remove linhas vazias nas colunas principais

print("Colunas:", df.columns.tolist())
print("\nDistribuição de categorias:")
print(df["categoria"].value_counts())
print("\nDistribuição de responsáveis:")
print(df["responsável"].value_counts())

# ETAPA 3: CARREGAMENTO DO MODELO DE LINGUAGEM DO SPACY
nlp = spacy.load("pt_core_news_sm")  # carrega o modelo de linguagem da spacy treinado para entender a lingua portuguesa


# ETAPA 4: PRE-PROCESSAMENTO DE TEXTOS
def preproc(texto):
    doc = nlp(str(texto))

    return " ".join([  # junta todo o texto processado
        token.lemma_.lower()  # retorna todas as palavras para forma base (singular, infinitivo) e deixa minusculas
        for token in doc
        if not token.is_punct and not token.is_space  # ignora pontuação e espaços extras
    ])


print("\nProcessando chamados, pode levar alguns segundos...")

df["texto-preproc"] = df["texto"].apply(preproc)
# aplica a função preproc na coluna "texto" e salva os textos numa coluna nova chamada "texto-preproc"

# ETAPA 5: DIVISÃO DOS DADOS EM TREINO (80%) E TESTE (20%)
# dividimos os índices para manter o mesmo corte de 80%/20% tanto para categoria quanto para responsável
indices_treino, indices_teste = train_test_split(
    df.index,
    test_size=0.2,
    random_state=42,
)

X_train = df.loc[indices_treino, "texto-preproc"]
X_test = df.loc[indices_teste, "texto-preproc"]

y_cat_train = df.loc[indices_treino, "categoria"]
y_cat_test = df.loc[indices_teste, "categoria"]

y_resp_train = df.loc[indices_treino, "responsável"]
y_resp_test = df.loc[indices_teste, "responsável"]

# ETAPA 6: CRIAÇÃO DOS PIPELINES E TREINAMENTO DOS DOIS MODELOS
modelo_categoria = make_pipeline(
    TfidfVectorizer(),  # converte o texto pré-processado em uma matriz numérica
    RandomForestClassifier(n_estimators=200, random_state=42),  # classifica a categoria do chamado
)

modelo_responsavel = make_pipeline(
    TfidfVectorizer(),  # converte o texto pré-processado em uma matriz numérica
    RandomForestClassifier(n_estimators=200, random_state=42),  # indica o profissional responsável
)

modelo_categoria.fit(X_train, y_cat_train)  # treinamento do modelo de categoria
modelo_responsavel.fit(X_train, y_resp_train)  # treinamento do modelo de responsável

# ETAPA 7: AVALIAÇÃO DOS MODELOS
pred_cat = modelo_categoria.predict(X_test)
pred_resp = modelo_responsavel.predict(X_test)

print("\n--- AVALIAÇÃO: CATEGORIA ---")
print(f"Acurácia: {accuracy_score(y_cat_test, pred_cat):.2%}")
print("Matriz de confusão:\n", confusion_matrix(y_cat_test, pred_cat))
print("\nRelatório de classificação:\n", classification_report(y_cat_test, pred_cat, zero_division=0))

print("\n--- AVALIAÇÃO: RESPONSÁVEL ---")
print(f"Acurácia: {accuracy_score(y_resp_test, pred_resp):.2%}")
print("Matriz de confusão:\n", confusion_matrix(y_resp_test, pred_resp))
print("\nRelatório de classificação:\n", classification_report(y_resp_test, pred_resp, zero_division=0))

# ETAPA 8: SALVAMENTO DOS MODELOS TREINADOS
joblib.dump(modelo_categoria, "modelo_categoria.pkl")
joblib.dump(modelo_responsavel, "modelo_responsavel.pkl")
print("\nModelos salvos com sucesso!")
