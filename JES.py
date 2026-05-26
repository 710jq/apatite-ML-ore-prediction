####xgboost
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_curve, auc
from xgboost import XGBClassifier
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelBinarizer
import warnings
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
from sklearn.model_selection import cross_val_score, train_test_split
from collections import Counter
from imblearn.over_sampling import SMOTE

X = np.loadtxt("X.txt", dtype=np.float64)
y = np.loadtxt("Y.txt", dtype=np.int32)
X = np.log10(X)

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True, stratify=y)

scaler = StandardScaler()
scaler.fit(x_train)
x_train = scaler.transform(x_train)
x_test = scaler.transform(x_test)

sm = SMOTE(random_state=42)
X_res, y_res = sm.fit_resample(x_train, y_train)

xgb_model = XGBClassifier(
    colsample_bytree=1.0,
    gamma=0.0,
    learning_rate=0.3286706794328231,
    max_depth=118,
    n_estimators=58,
    subsample=0.7712180429565233,
    use_label_encoder=False,
    objective='multi:softmax',
    num_class=4)
xgb_model.fit(X_res, y_res)

score = cross_val_score(xgb_model, X_res, y_res, cv=5)

y_pred = xgb_model.predict(x_test)
accuracy = accuracy_score(y_test, y_pred)
print(classification_report(y_test, y_pred))

x1 = np.loadtxt("Devonian X.txt", dtype=np.float64)
x2 = np.log10(x1)
x2 = scaler.transform(x2)
y_pred_prob = xgb_model.predict(x2)
np.savetxt('test.txt', y_pred_prob, fmt='%d')

####CatBoost
#### CatBoost
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_curve, auc
from sklearn.preprocessing import StandardScaler, LabelBinarizer
from sklearn.model_selection import train_test_split, cross_val_score
from collections import Counter
from imblearn.over_sampling import SMOTE
from catboost import CatBoostClassifier
import numpy as np
import warnings
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

# 加载数据
X = np.loadtxt("X.txt", dtype=np.float64)
y = np.loadtxt("Y.txt", dtype=np.int32)
X = np.log10(X)

# 划分训练集和测试集
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True, stratify=y)

# 数据标准化
scaler = StandardScaler()
scaler.fit(x_train)
x_train = scaler.transform(x_train)
x_test = scaler.transform(x_test)

# 类别平衡处理
sm = SMOTE(random_state=42)
X_res, y_res = sm.fit_resample(x_train, y_train)

# CatBoost模型
catboost = CatBoostClassifier(
    iterations=901,
    learning_rate=0.7779674997547247,
    depth=6,
    l2_leaf_reg=7.361928087288511,
    loss_function='MultiClass',
    eval_metric='Accuracy',
    early_stopping_rounds=50,
    verbose=100,
    random_state=42
)
catboost.fit(X_res, y_res, eval_set=(x_test, y_test), use_best_model=True)

# 交叉验证
score = cross_val_score(catboost, X_res, y_res, cv=5, scoring='accuracy')

# 测试集预测与评估
y_pred = catboost.predict(x_test)
accuracy = accuracy_score(y_test, y_pred)
print(classification_report(y_test, y_pred))

# 预测新数据
x1 = np.loadtxt("Devonian X.txt", dtype=np.float64)
x2 = np.log10(x1)
x2 = scaler.transform(x2)
y_pred_prob = catboost.predict(x2)
np.savetxt('test.txt', y_pred_prob, fmt='%d')


###DNN
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import LabelBinarizer, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold
from imblearn.over_sampling import SMOTE
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import numpy as np
import warnings
import matplotlib.pyplot as plt
from collections import Counter
import tensorflow as tf

warnings.filterwarnings('ignore')
tf.random.set_seed(42)
np.random.seed(42)

X = np.loadtxt("X.txt", dtype=np.float64)
y = np.loadtxt("Y.txt", dtype=np.int32)
X = np.log10(X)

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True, stratify=y)

# 标签二值化
label_binarizer = LabelBinarizer()
y_train_one_hot = label_binarizer.fit_transform(y_train)
y_test_one_hot = label_binarizer.transform(y_test)
y_test_labels = y_test

scaler = StandardScaler()
scaler.fit(x_train)
x_train = scaler.transform(x_train)
x_test = scaler.transform(x_test)

sm = SMOTE(random_state=42)
X_res, y_res = sm.fit_resample(x_train, y_train)
y_res_one_hot = label_binarizer.transform(y_res)

model = models.Sequential([
    layers.Dense(321, activation='relu', input_shape=(x_train.shape[1],)),
    layers.Dropout(0.13817460606216872),
    layers.Dense(321, activation='relu'),
    layers.Dropout(0.26871510389058384),
    layers.Dense(225, activation='relu'),
    layers.Dropout(0.16569729022135618),
    layers.Dense(len(label_binarizer.classes_), activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(X_res, y_res_one_hot, epochs=50, batch_size=32, verbose=0)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = []
for train_idx, val_idx in skf.split(X_res, y_res):
    X_train_fold, X_val_fold = X_res[train_idx], X_res[val_idx]
    y_train_fold, y_val_fold = y_res_one_hot[train_idx], y_res_one_hot[val_idx]

    model_fold = models.Sequential([
        layers.Dense(321, activation='relu', input_shape=(x_train.shape[1],)),
        layers.Dropout(0.13817460606216872),
        layers.Dense(321, activation='relu'),
        layers.Dropout(0.26871510389058384),
        layers.Dense(225, activation='relu'),
        layers.Dropout(0.16569729022135618),
        layers.Dense(len(label_binarizer.classes_), activation='softmax')
    ])
    model_fold.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model_fold.fit(X_train_fold, y_train_fold, epochs=50, batch_size=32, verbose=0)
    score = model_fold.evaluate(X_val_fold, y_val_fold, verbose=0)
    cv_scores.append(score[1])

y_pred_prob = model.predict(x_test)
y_pred = np.argmax(y_pred_prob, axis=1)
accuracy = np.mean(y_pred == y_test_labels)
print(classification_report(y_test_labels, y_pred))

x1 = np.loadtxt("Devonian X.txt", dtype=np.float64)
x2 = np.log10(x1)
x2 = scaler.transform(x2)
y_pred_prob_new = model.predict(x2)
y_pred_new = np.argmax(y_pred_prob_new, axis=1)
np.savetxt('test_neural_network.txt', y_pred_new, fmt='%d')

######BPNN
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_curve, auc
from sklearn.preprocessing import StandardScaler, LabelBinarizer
from sklearn.model_selection import train_test_split
from collections import Counter
from imblearn.over_sampling import SMOTE
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import numpy as np
import warnings
warnings.filterwarnings('ignore')

X = np.loadtxt("X.txt", dtype=np.float64)
y = np.loadtxt("Y.txt", dtype=np.int32)
X = np.log10(X)

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True, stratify=y)

scaler = StandardScaler()
scaler.fit(x_train)
x_train = scaler.transform(x_train)
x_test = scaler.transform(x_test)

label_binarizer = LabelBinarizer()
y_train_onehot = label_binarizer.fit_transform(y_train)
y_test_onehot = label_binarizer.transform(y_test)
y_test_labels = y_test

sm = SMOTE(random_state=42)
X_res, y_res = sm.fit_resample(x_train, y_train)
y_res_onehot = label_binarizer.transform(y_res)

model = Sequential([
    Dense(120, activation='relu', input_shape=(x_train.shape[1],)),
    Dropout(0.20582527065273615),
    Dense(64, activation='relu'),
    Dropout(0.1510817148851586),
    Dense(32, activation='relu'),
    Dropout(0.5),
    Dense(len(label_binarizer.classes_), activation='softmax')
])

model.compile(optimizer=Adam(learning_rate=0.002669209051394515), loss='categorical_crossentropy', metrics=['accuracy'])

early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

model.fit(X_res, y_res_onehot, epochs=150, batch_size=51, validation_split=0.2, callbacks=[early_stopping], verbose=0)

y_pred_prob = model.predict(x_test)
y_pred = np.argmax(y_pred_prob, axis=1)
accuracy = np.mean(y_pred == y_test_labels)
print(classification_report(y_test_labels, y_pred))

x1 = np.loadtxt("Devonian X.txt", dtype=np.float64)
x2 = np.log10(x1)
x2 = scaler.transform(x2)
y_pred_prob_new = model.predict(x2)
y_pred_new = np.argmax(y_pred_prob_new, axis=1)
np.savetxt('test.txt', y_pred_new, fmt='%d')



#######MLP
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_curve, auc
from sklearn.preprocessing import StandardScaler, LabelBinarizer
from sklearn.model_selection import train_test_split, cross_val_score
from collections import Counter
from imblearn.over_sampling import SMOTE
from keras.models import Sequential
from keras.layers import Dense, Dropout
from scikeras.wrappers import KerasClassifier
import numpy as np
import warnings
warnings.filterwarnings('ignore')

X = np.loadtxt("X.txt", dtype=np.float64)
y = np.loadtxt("Y.txt", dtype=np.float64)
X = np.log10(X)

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True, stratify=y)

scaler = StandardScaler()
scaler.fit(x_train)
x_train = scaler.transform(x_train)
x_test = scaler.transform(x_test)

label_binarizer = LabelBinarizer()
y_train_onehot = label_binarizer.fit_transform(y_train)
y_test_onehot = label_binarizer.transform(y_test)

sm = SMOTE(random_state=42)
X_res, y_res = sm.fit_resample(x_train, y_train)
y_res_onehot = label_binarizer.transform(y_res)

def create_model():
    model = Sequential([
        Dense(417, activation='relu', input_shape=(x_train.shape[1],)),
        Dropout(0.2088903160787824),
        Dense(481, activation='relu'),
        Dropout(0.3481892655495117),
        Dense(len(label_binarizer.classes_), activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

keras_clf = KerasClassifier(build_fn=create_model, epochs=50, batch_size=32, verbose=0)

keras_clf.fit(X_res, y_res_onehot)

score = cross_val_score(keras_clf, X_res, y_res_onehot, cv=5)

y_pred_prob = keras_clf.predict_proba(x_test)
y_pred = np.argmax(y_pred_prob, axis=1)
accuracy = accuracy_score(y_test, y_pred)
print(classification_report(y_test, y_pred))

x1 = np.loadtxt("Devonian X.txt", dtype=np.float64)
x2 = np.log10(x1)
x2 = scaler.transform(x2)
y_pred_new = np.argmax(keras_clf.predict_proba(x2), axis=1)
np.savetxt('test.txt', y_pred_new, fmt='%d')