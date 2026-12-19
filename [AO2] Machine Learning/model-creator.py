1 #ETAPA 1: IMPORTAR OS MODULOS NECESSARIOS
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score
import pandas as pd #ferramenta para trabalhar com tabelas
import joblib #lib para salvar e carregar modelos de machine learning

#libs do scikit-learn (toolset de IA e ML)
from sklearn.ensemble import RandomForestClassifier #algoritimo de previsão
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score #metricas de avaliação do modelo
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split #dividir os dados em treino e teste
from sklearn.pipeline import Pipeline #monta o fluxo de criação do modelo
from sklearn.preprocessing import StandardScaler #padronizar numeros

#ETAPA 2: LER O ARQUIVO CSV
try:
    print("carregando arquivo 'churn_data.csv")
    df = pd.read_csv('churn_data.csv')
    print(f"Sucesso. {len(df)}linhas importadas")
except FileNotFoundError:
    print("Arquivo não encontrado.")
    exit()
    
    
#ETAPA 3: PRÉ-PROCESSAMENTO DOS DADOS
#3.1 separando perguntas (x) de respostas (y)
X = df.drop('cancelou', axis=1) #perguntas
y = df['cancelou'] #variavel alvo (resposta)
    
#3.2 dividindo treino e teste
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
) 
#test_size - define que 20% dos dados vão para testes
#random_state - quantidade de vezes que os dados são embaraçlhados
#stratify - realiza uma divisão justa entre os dados de treino/teste


print("\n Dados processados.")

#ETAPA 4: TREINAMENTO DO MODELO DE PREVISÃO DE DADOS
modelo_churn = Pipeline ([
    ('padronizador', StandardScaler()), #padroniza os numeros
    ('classificador', RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=3, #exige no minimo 3 amostragens com 3 variaveis da nossa tabela 
        random_state=42,
        n_jobs=-1 #quantidade de nucleos ultilizada pela maquina (indica que todos os nucleos do processador estao sendo utilizados)
    )),
])
#4.2 comando fit (treinar/ajustar)
modelo_churn.fit(X_train, y_train) #usa o padronizador e o classificador nesse conjunto apenas


#4.3 comando predict (prever)
previsoes = modelo_churn.predict(X_test)
probabilidades = modelo_churn.predict_proba(X_test)[:, 1] 
#não cancelar (0) | cancelar (1)
#0.3  | 0.7
#[:,1] quer dizer "pegue só a coluna de indice 1 e aguarde só a probabilidade de cancelamento"


#ETAPA 5: DEPLOY (SALVANDO O TRABALHO)
joblib.dump(modelo_churn, 'modelo_churn.pkl')
print("Modelo salvo com sucesso.") 


# ETAPA 6: AVALIAÇÃO DO MODELO

# Gerar relatório de classificação
print("\nRELATÓRIO DE CLASSIFICAÇÃO:")
print(classification_report(y_test, previsoes))

# Calcular ROC-AUC
auc = roc_auc_score(y_test, probabilidades)

print("Resultado ROC-AUC:", auc)


# ETAPA 7: VALIDAÇÃO CRUZADA

# Criando 5 divisões estratificadas
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Avaliando o modelo utilizando ROC-AUC
resultados = cross_val_score(
    modelo_churn,
    X_train,
    y_train,
    cv=cv,
    scoring='roc_auc'
)

# Mostrando os resultados
print("\nVALIDAÇÃO CRUZADA:")
print("Resultados das 5 rodadas:", resultados)
print("Média:", resultados.mean())
print("Desvio padrão:", resultados.std())


# ETAPA 8: MATRIZ DE CONFUSÃO

# Calculando os erros e acertos do modelo
matriz = confusion_matrix(y_test, previsoes)

# Mostrando a quantidade de falsos negativos
falsos_negativos = matriz[1][0]

print("\nMATRIZ DE CONFUSÃO:")
print(matriz)
print("Falsos Negativos:", falsos_negativos)

# Criando o gráfico
plt.figure(figsize=(7, 5))

sns.heatmap(
    matriz,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['Não cancelou', 'Cancelou'],
    yticklabels=['Não cancelou', 'Cancelou']
)

plt.title('Matriz de Confusão - Auditoria')
plt.xlabel('Previsão do modelo')
plt.ylabel('Valor real')

# Salvando a imagem
plt.savefig('matriz_auditoria.png')
plt.show()



# ETAPA 9: TESTANDO O THRESHOLD  35%

# Criando novas previsões com limite de 35%
previsoes_35 = (probabilidades >= 0.35).astype(int)

# Comparando os resultados
print("\nRELATÓRIO COM THRESHOLD DE 35%:")
print(classification_report(y_test, previsoes_35))




   