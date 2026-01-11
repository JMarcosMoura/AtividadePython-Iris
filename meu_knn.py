import csv
import math
import random

# PASSO 1: Carregar com tratamento de erro
def carregar_dados_melhorado(caminho):
    dataset = []
    try:
        with open(caminho, 'r') as f:
            leitor = csv.reader(f)
            for linha in leitor:
                if len(linha) < 5: continue # Ignora linhas vazias ou incompletas
                # Converte os valores e limpa espaços extras se houver
                registro = [float(x) for x in linha[:4]] + [linha[4].strip()]
                dataset.append(registro)
        return dataset
    except FileNotFoundError:
        print(f"Erro: O arquivo '{caminho}' não foi encontrado na pasta.")
        return None

# PASSO 3: Cálculo de distância (Matemática pura)
def calcular_distancia(p1, p2):
    # p1 e p2 são listas de 4 números
    distancia_quadrada = sum([(a - b) ** 2 for a, b in zip(p1[:4], p2[:4])])
    return math.sqrt(distancia_quadrada)

# PASSO 4: KNN com critério de desempate
def prever_knn(treino, novo, k=3):
    distancias = []
    for t in treino:
        d = calcular_distancia(novo, t)
        distancias.append((d, t[4]))
    
    # Ordena por distância (índice 0)
    distancias.sort(key=lambda x: x[0])
    k_vizinhos = distancias[:k]
    
    # Conta os votos
    votos = {}
    for v in k_vizinhos:
        especie = v[1]
        votos[especie] = votos.get(especie, 0) + 1
    
    # Retorna a espécie com mais votos
    return max(votos, key=votos.get)

# --- FLUXO DE EXECUÇÃO ---

dados = carregar_dados_melhorado('iris.csv')

if dados:
    # PASSO 2: Embaralhar e Separar
    random.seed(42) # Semente fixa para você poder repetir o teste e ter o mesmo resultado
    random.shuffle(dados)
    
    split = int(len(dados) * 0.7)
    treino, teste = dados[:split], dados[split:]

    # PASSO 4 & 5: Previsão e Avaliação
    acertos = 0
    for flor in teste:
        previsao = prever_knn(treino, flor, k=5)
        if previsao == flor[4]:
            acertos += 1
    
    acuracia = (acertos / len(teste)) * 100
    print(f"Dataset processado com sucesso!")
    print(f"Acurácia final no VS Code: {acuracia:.2f}%")

    # --- PASSO 5: Avaliar e Analisar Erros ---
    acertos = 0
    print(f"\n{'INDICE':<8} | {'REAL':<15} | {'PREVISÃO':<15} | {'STATUS'}")
    print("-" * 55)

    for i, flor in enumerate(teste):
        previsao = prever_knn(treino, flor, k=5)
        real = flor[4]
        
        if previsao == real:
            acertos += 1
            # status = "✅"
        else:
            # Se errou, vamos imprimir os detalhes para analisar
            print(f"{i:<8} | {real:<15} | {previsao:<15} | ❌ ERRO!")
            print(f"         └─ Medidas da flor: {flor[:4]}")

    acuracia = (acertos / len(teste)) * 100
    print("-" * 55)
    print(f"Acurácia Final: {acuracia:.2f}%")