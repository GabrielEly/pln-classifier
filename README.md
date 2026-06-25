# Classificador de textos

Este projeto implementa e compara diferentes abordagens de Processamento de Linguagem Natural (PLN) para classificação de textos utilizando o dataset 20 Newsgroups do Scikit-learn.

O objetivo é avaliar o desempenho de modelos tradicionais e modernos na tarefa de classificação multiclasse de notícias.

## Modelos

O projeto compara três abordagens principais:

* Naive Bayes (MultinomialNB) — modelo probabilístico clássico para textos
* SVM (LinearSVC) — classificador linear robusto para alta dimensionalidade
* DistilBERT (Transformers) — modelo baseado em deep learning pré-treinado

## Dataset

Foi utilizado o dataset público 20 Newsgroups, com as seguintes classes selecionadas para os testes:

* comp.graphics
* rec.sport.baseball
* sci.space
* talk.politics.misc
* talk.religion.misc

## Tecnologias utilizadas

* Python
* Scikit-learn
* Pandas / NumPy
* Matplotlib / Seaborn
* Hugging Face Transformers
* PyTorch

## Instalar e Rodar

### Clonar projeto
* ```git clone https://github.com/GabrielEly/pln-classifier.git```
* ```cd <repo>```

### Criar ambiente virtual
* ```pyhton -m venv venv```
* ```venv\Scripts\activate      # Windows```

OU

* ```source venv/bin/activate   # Linux/macOS```

### Instalar dependências
* ```pip install -r requirements.txt```

### Rodar modelos
* ```pyhton pln.py```
