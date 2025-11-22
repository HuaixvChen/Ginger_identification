from sklearn.svm import LinearSVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

def ml_models(tr_nir,te_nir,tr_label,te_label,flag):
    if flag == 0:
        lda = LinearDiscriminantAnalysis()
        lda.fit(tr_nir,tr_label)
        y_pred = lda.predict(te_nir)
        return y_pred
    if flag == 1:
        svm = LinearSVC()
        svm.fit(tr_nir, tr_label)
        y_pred = svm.predict(te_nir)
        return y_pred
    if flag == 2:
        rf = RandomForestClassifier(n_estimators=10, random_state=42)
        rf.fit(tr_nir, tr_label)
        y_pred = rf.predict(te_nir)
        return y_pred