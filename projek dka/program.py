import os, zipfile, urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

try:
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
except NameError:
    pass

if not os.path.exists('Raisin_Dataset.xlsx'):
    url = 'https://archive.ics.uci.edu/static/public/850/raisin.zip'
    urllib.request.urlretrieve(url, 'raisin.zip')
    with zipfile.ZipFile('raisin.zip') as z:
        nama = [n for n in z.namelist() if n.endswith('.xlsx')][0]
        with open('Raisin_Dataset.xlsx', 'wb') as f:
            f.write(z.read(nama))

df = pd.read_excel('Raisin_Dataset.xlsx')
X = df.drop(columns='Class')
y = df['Class']

print('Bentuk data :', df.shape)
print(df.head())
print(df.dtypes)
print('Missing value total :', df.isnull().sum().sum())
print('Data duplikat       :', df.duplicated().sum())
print(df.describe().T[['mean', 'std', 'min', 'max']].round(2))
print(y.value_counts())
print('Skewness:'); print(X.skew().round(3))

sns.countplot(x=y, order=['Kecimen', 'Besni'])
plt.title('Distribusi Kelas Kismis'); plt.ylabel('Jumlah data'); plt.show()

X.hist(bins=25, figsize=(13, 8), edgecolor='black')
plt.suptitle('Distribusi 7 Fitur Numerik'); plt.tight_layout(); plt.show()

fig, ax = plt.subplots(2, 4, figsize=(15, 7))
for a, c in zip(ax.ravel(), X.columns):
    sns.boxplot(x=y, y=X[c], order=['Kecimen', 'Besni'], ax=a); a.set_title(c); a.set_xlabel('')
ax.ravel()[-1].axis('off'); plt.tight_layout(); plt.show()

plt.figure(figsize=(8, 6.5))
sns.heatmap(X.corr(), annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Heatmap Korelasi Antar Fitur'); plt.tight_layout(); plt.show()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)
print('Training:', len(X_train), '| Testing:', len(X_test))
print(y_train.value_counts().to_dict(), y_test.value_counts().to_dict())

pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
    ('knn', KNeighborsClassifier())
])

param_grid = {
    'knn__n_neighbors': [3, 5, 7, 9, 11, 13, 15],
    'knn__weights': ['uniform', 'distance'],
    'knn__metric': ['euclidean', 'manhattan']
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid = GridSearchCV(pipe, param_grid, scoring='f1_macro', cv=cv, n_jobs=-1, refit=True)
grid.fit(X_train, y_train)

print('Parameter terbaik :', grid.best_params_)
print('Best CV F1 macro  : %.4f' % grid.best_score_)
hasil = pd.DataFrame(grid.cv_results_).sort_values('rank_test_score')
print(hasil.head(10)[['param_knn__n_neighbors', 'param_knn__weights', 'param_knn__metric',
                      'mean_test_score', 'std_test_score', 'rank_test_score']].to_string(index=False))

model = grid.best_estimator_
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print('Jumlah data uji :', len(y_test))
print('Accuracy        : %.4f' % acc)
print('Macro precision : %.4f' % precision_score(y_test, y_pred, average='macro'))
print('Macro recall    : %.4f' % recall_score(y_test, y_pred, average='macro'))
print('Macro F1-score  : %.4f' % f1_score(y_test, y_pred, average='macro'))
print('Error rate      : %.4f' % (1 - acc))
print(classification_report(y_test, y_pred, digits=4))
print('Akurasi training: %.4f' % model.score(X_train, y_train))

lab = ['Kecimen', 'Besni']
cm = confusion_matrix(y_test, y_pred, labels=lab)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=lab, yticklabels=lab)
plt.xlabel('Prediksi model'); plt.ylabel('Label sebenarnya')
plt.title('Confusion Matrix KNN'); plt.show()

TP, FN, FP, TN = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
total = TP + TN + FP + FN
pk = TP / (TP + FP); rk = TP / (TP + FN); fk = 2 * pk * rk / (pk + rk)
pb = TN / (TN + FN); rb = TN / (TN + FP); fb = 2 * pb * rb / (pb + rb)
print('TP', TP, 'TN', TN, 'FP', FP, 'FN', FN, 'Total', total)
print('Accuracy          = (%d + %d) / %d = %.4f' % (TP, TN, total, (TP + TN) / total))
print('Precision Kecimen = %d / (%d + %d) = %.4f' % (TP, TP, FP, pk))
print('Recall Kecimen    = %d / (%d + %d) = %.4f' % (TP, TP, FN, rk))
print('F1 Kecimen        = %.4f' % fk)
print('Precision Besni   = %d / (%d + %d) = %.4f' % (TN, TN, FN, pb))
print('Recall Besni      = %d / (%d + %d) = %.4f' % (TN, TN, FP, rb))
print('F1 Besni          = %.4f' % fb)
print('Macro P/R/F1      = %.4f / %.4f / %.4f' % ((pk + pb) / 2, (rk + rb) / 2, (fk + fb) / 2))
print('Error rate        = (%d + %d) / %d = %.2f%%' % (FP, FN, total, (FP + FN) / total * 100))

salah = X_test.copy()
salah['Sebenarnya'] = y_test.values
salah['Prediksi'] = y_pred
salah = salah[salah['Sebenarnya'] != salah['Prediksi']]
print('Jumlah sampel salah prediksi:', len(salah))
print(salah.groupby('Sebenarnya').mean(numeric_only=True).round(1))

p = grid.best_params_
hasil_acc = []
for s in range(10):
    a, b, c, d = train_test_split(X, y, test_size=0.2, random_state=s, stratify=y)
    mm = Pipeline([('i', SimpleImputer(strategy='median')), ('s', StandardScaler()),
                   ('k', KNeighborsClassifier(n_neighbors=p['knn__n_neighbors'],
                                              weights=p['knn__weights'],
                                              metric=p['knn__metric']))]).fit(a, c)
    hasil_acc.append(mm.score(b, d))
print('Accuracy 10 pembagian: rata-rata %.4f, std %.4f, min %.4f, maks %.4f' % (
    np.mean(hasil_acc), np.std(hasil_acc), min(hasil_acc), max(hasil_acc)))

best_knn = dict(n_neighbors=7, weights='uniform', metric='manhattan')

knn_tanpa = KNeighborsClassifier(**best_knn).fit(X_train, y_train)
print('Tanpa scaler  - accuracy testing: %.4f' % knn_tanpa.score(X_test, y_test))

X_bocor = StandardScaler().fit_transform(X)
Xtr_b, Xte_b, ytr_b, yte_b = train_test_split(
    X_bocor, y, test_size=0.20, random_state=42, stratify=y)
knn_bocor = KNeighborsClassifier(**best_knn).fit(Xtr_b, ytr_b)
print('Skenario leakage - accuracy testing: %.4f' % knn_bocor.score(Xte_b, yte_b))