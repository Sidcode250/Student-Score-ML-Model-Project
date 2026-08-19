import pandas as pd
import numpy as np

####################### Converting data to numpy #####################

df = pd.read_csv("Student_Performance.csv")

df["Extracurricular Activities"] = df["Extracurricular Activities"].map({"Yes":1, "No":0})

X = df[["Hours Studied", "Previous Scores", "Extracurricular Activities", "Sleep Hours", "Sample Question Papers Practiced"]].to_numpy(dtype=float)
Y = df["Performance Index"].to_numpy(dtype=float)

np.random.seed(42) # for keeping the randomness order same
indices = np.random.permutation(len(X)) #shuffling indices

X = X[indices] # picking rows using those indices
Y = Y[indices]

############################### Splitting #############################

n = len(X)
training_limit = int(0.7*n)
cv_limit = int(0.85*n)

X_train = X[:training_limit]
Y_train = Y[:training_limit]

X_cv = X[training_limit:cv_limit]
Y_cv = Y[training_limit:cv_limit]

X_test = X[cv_limit:]
Y_test = Y[cv_limit:]

############################ Feature Scaling #############################

# Scale = (x - mean)/ standard deviation

mean = np.mean(X_train, axis=0)
std = np.std(X_train, axis=0)

X_train_scaled = (X_train-mean)/std
X_cv_scaled = (X_cv-mean)/std
X_test_scaled = (X_test-mean)/std

################################ ML model ##################################

W = np.random.rand(X_train_scaled.shape[1])
b = 0

def ML_model(x,y,w,b,alpha):
    m=len(x)
    for _ in range(1000):
        y_cap = np.dot(x,w)+b
        error = y_cap-y
        dw = (1/m)*np.dot(x.T, error)
        db = (1/m)*np.sum(error)
        w = w - alpha*dw
        b = b - alpha*db

    return w,b

w,b = ML_model(X_train_scaled, Y_train, W, b, 0.01)

def test(x,y,w,b):
    y_cap = np.dot(x,w)+b
    error = y_cap-y # entire ycap array - entire y array
    mse = np.mean(error**2)
    return mse

def r2_score(x, y, w, b):
    y_cap = np.dot(x, w) + b
    ss_res = np.sum((y - y_cap) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - (ss_res / ss_tot)
    return r2

test_r2 = r2_score(X_test_scaled, Y_test, w, b)

#print(f"Test R²: {test_r2*100:.2f}%")

np.savez(
    "model.npz",
    w=w,
    b=b,
    mean=mean,
    std=std
)