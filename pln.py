import time
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

categories = ['comp.graphics','rec.sport.baseball','sci.space','talk.politics.misc','talk.religion.misc']
dataset = fetch_20newsgroups(subset='all', categories=categories, remove=('headers','footers','quotes'))
texts = dataset.data
labels = dataset.target
print('Documentos:', len(texts))
print(dataset.target_names)

import pandas as pd
from collections import Counter

print('Distribuição das classes:')
#display(pd.Series(labels).value_counts().rename(index=dict(enumerate(dataset.target_names))))
print(
    pd.Series(labels)
    .value_counts()
    .rename(index=dict(enumerate(dataset.target_names)))
    .to_string()
)

for idx,nome in enumerate(dataset.target_names):
    print(f"\nClasse: {nome}")
    exemplo = next(t for t,l in zip(texts,labels) if l==idx and len(t.strip())>100)
    print(exemplo[:100])

import seaborn as sns
pltMap = {0: 'comp.graphics', 1: 'rec.sport.baseball', 2: 'sci.space', 3: 'talk.politics.misc', 4: 'talk.religion.misc'}
pltLabels = [pltMap[i] for i in labels]
plt.figure(figsize=(8,4))
sns.countplot(x=pltLabels)
plt.title('Distribuição das Classes')
plt.show()

#from wordcloud import WordCloud

names = dataset.target_names
#images = [
    #WordCloud(width=800, height=400, background_color='white')
    #.generate(' '.join([t for t, l in zip(texts, labels) if l == idx]))
    #for idx in range(len(dataset.target_names))
#]

#plt.figure(figsize=(8,4))
#plt.imshow(images[3])
#plt.axis('off')
#plt.title(names[3])
#plt.show()

# Divisão de dados em treino e teste (80% treino - 20% teste)
X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.2, random_state=42, stratify=labels
)
# Transforma texto em números. Exemplo: NASA launches a rocket -> [0.52, 0.78, 0.00, 0.6]
vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

feature_names = vectorizer.get_feature_names_out()
idf_scores = vectorizer.idf_
top = pd.DataFrame({'Termo':feature_names,'IDF':idf_scores}).sort_values('IDF',ascending=False).head(10)
#display(top)
print(top.to_string(index=False))

classes = dataset.target_names
def top_terms_per_class(idx, n=10):
    text_class = [t for t, l in zip(texts, labels) if l == idx]

    vectorizer = TfidfVectorizer(stop_words='english')
    X = vectorizer.fit_transform(text_class)

    scores = X.mean(axis=0).A1
    terms = vectorizer.get_feature_names_out()

    df = pd.DataFrame({'Termo': terms, 'Score': scores})
    return df.sort_values('Score', ascending=False).head(n)

#print(f"\nClasse: {classes[0]}"); display(top_terms_per_class(0))
#print(f"\nClasse: {classes[1]}"); display(top_terms_per_class(1))
#print(f"\nClasse: {classes[2]}"); display(top_terms_per_class(2))
#print(f"\nClasse: {classes[3]}"); display(top_terms_per_class(3))
for i in range(len(classes)):
    print(f"\nClasse: {classes[i]}")
    print(top_terms_per_class(i).to_string(index=False))

start = time.time()
nb = MultinomialNB()
nb.fit(X_train_tfidf, y_train)
train_time_nb = time.time() - start
pred_nb = nb.predict(X_test_tfidf)
acc_nb = accuracy_score(y_test, pred_nb)
f1_nb = f1_score(y_test, pred_nb, average='weighted')
print(f"Acurácia NB: {acc_nb}")
print(f"F1 Score NB: {f1_nb}")
print(f"Tempo de treinamento: {train_time_nb}")

from sklearn.metrics import confusion_matrix, classification_report

cm = confusion_matrix(y_test, pred_nb)

plt.figure(figsize=(6,5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=dataset.target_names,
    yticklabels=dataset.target_names
)

plt.title('NB - Matriz de Confusão')
plt.xlabel('Previsto')
plt.ylabel('Real')
plt.show()

print(classification_report(
    y_test,
    pred_nb,
    target_names=dataset.target_names
))

erros=[i for i,(r,p) in enumerate(zip(y_test,pred_nb)) if r!=p][:5]
for e in erros:
    print('Real:',dataset.target_names[y_test[e]])
    print('Previsto:',dataset.target_names[pred_nb[e]])
    print(X_test[e][:200])
    print('-'*80)

start = time.time()
svm = LinearSVC()
svm.fit(X_train_tfidf, y_train)
train_time_svm = time.time() - start
pred_svm = svm.predict(X_test_tfidf)
acc_svm = accuracy_score(y_test, pred_svm)
f1_svm = f1_score(y_test, pred_svm, average='weighted')
print(f"Acurácia SVM: {acc_svm}")
print(f"F1 Score SVM: {f1_svm}")
print(f"Tempo de treinamento SVM: {train_time_svm}")

cm = confusion_matrix(y_test, pred_svm)

plt.figure(figsize=(6,5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=dataset.target_names,
    yticklabels=dataset.target_names
)

plt.title('SVM - Matriz de Confusão')
plt.xlabel('Previsto')
plt.ylabel('Real')
plt.show()

print(classification_report(
    y_test,
    pred_svm,
    target_names=dataset.target_names
))

erros=[i for i,(r,p) in enumerate(zip(y_test,pred_svm)) if r!=p][:1]
for e in erros:
    print('Real:',dataset.target_names[y_test[e]])
    print('Previsto:',dataset.target_names[pred_svm[e]])
    print(X_test[e][:300])
    print('-'*80)

from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
import torch

X_train_small = X_train #3000
y_train_small = y_train
X_test_small = X_test #1000
y_test_small = y_test

class NewsDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels
    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k,v in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item
    def __len__(self):
        return len(self.labels)
    
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

train_encodings = tokenizer(
    X_train_small,
    truncation=True,
    padding=True,
    max_length=256
)

test_encodings = tokenizer(
    X_test_small,
    truncation=True,
    padding=True,
    max_length=256
)

train_dataset = NewsDataset(train_encodings, y_train_small)
test_dataset = NewsDataset(test_encodings, y_test_small)
model = AutoModelForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=5)

start = time.time()
#training_args = TrainingArguments(output_dir='./results', num_train_epochs=2, per_device_train_batch_size=8, save_strategy='no')
training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=2,
    per_device_train_batch_size=8,
    save_strategy='no',
    logging_strategy='epoch',
    report_to='none'
)
#trainer = Trainer(model=model, args=training_args, train_dataset=train_dataset)
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset
)
trainer.train()

end = time.time()
train_time_bert = end - start
predictions = trainer.predict(test_dataset)
pred_bert = np.argmax(predictions.predictions, axis=1)
acc_bert = accuracy_score(y_test_small, pred_bert)
f1_bert = f1_score(y_test_small, pred_bert, average='weighted')
print(f"Acurácia DistilBERT: {acc_bert}")
print(f"F1 Score DistilBERT: {f1_bert}")
print(f"Tempo de treinamento DistilBERT: {train_time_bert}")

cm = confusion_matrix(y_test_small, pred_bert)

plt.figure(figsize=(6,5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=dataset.target_names,
    yticklabels=dataset.target_names
)

plt.title('DistilBERT - Matriz de Confusão')
plt.xlabel('Previsto')
plt.ylabel('Real')
plt.show()

print(classification_report(
    y_test_small,
    pred_bert,
    target_names=dataset.target_names
))

results_tempo = pd.DataFrame({
'Modelo':['Naive Bayes','SVM','DistilBERT'],
'Tempo Treino (s)':[train_time_nb,train_time_svm,train_time_bert]
})
#display(results_tempo)
print("\nTempos de treinamento:")
print(results_tempo.to_string(index=False))

from sklearn.manifold import TSNE

sample = X_test_tfidf.toarray()
emb = TSNE(n_components=2, random_state=42).fit_transform(sample)

#plt.figure(figsize=(8,6))
#plt.scatter(emb[:,0], emb[:,1], c=y_test[:500], s=10)
#plt.title('t-SNE dos Vetores TF-IDF')
#plt.show()

labels = list(dataset.target_names)

plt.figure(figsize=(12, 8)) #8, 6
scatter = plt.scatter(
    emb[:,0], emb[:,1],
    c=y_test,
    s=10,
    cmap='tab10'
)

handles, _ = scatter.legend_elements()

plt.legend(
    handles=handles,
    labels=dataset.target_names,
    bbox_to_anchor=(1, 0.5), #1.05, 1
    loc='upper left'
)

#plt.legend(
#    handles=scatter.legend_elements()[0],
#    labels=labels,
#    bbox_to_anchor=(1.05, 1),
#    loc='upper left'
#)

plt.title('t-SNE dos Vetores TF-IDF')
plt.tight_layout()
plt.show()

results = pd.DataFrame({
    'Modelo':['Naive Bayes','SVM','DistilBERT'],
    'Accuracy':[acc_nb, acc_svm, acc_bert],
    'F1':[f1_nb, f1_svm, f1_bert]
})
#display(results)
print("\nResultados finais:")
print(results.to_string(index=False))
results.plot(x='Modelo', y=['Accuracy','F1'], kind='bar', figsize=(8,5))
plt.show()