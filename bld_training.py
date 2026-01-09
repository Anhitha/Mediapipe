# import necessary libraries
import mediapipe as mp
import cv2
import csv # stands for comma seperated values
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score
import pickle

mp_drawing = mp.solutions.drawing_utils # drawing utilities
mp_holistic = mp.solutions.holistic # holistic solution
mp_face_mesh = mp.solutions.face_mesh # face mesh solution

df = pd.read_csv('coords.csv')

x = df.drop('class', axis=1) # features
y = df['class'] # target

# split into train and test sets
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=1234)

pipelines = {
    "lr": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "rc": make_pipeline(StandardScaler(), RidgeClassifier()),
    "rf": make_pipeline(StandardScaler(), RandomForestClassifier()),
    "gb": make_pipeline(StandardScaler(), GradientBoostingClassifier())
}

fit_models = {}

for algo, pipeline in pipelines.items():
    model = pipeline.fit(x_train, y_train)
    fit_models[algo] = model

# print(fit_models)


for algo, model in fit_models.items():
    y_pred = model.predict(x_test)
    ac_score = accuracy_score(y_test, y_pred)
    # print(algo, ac_score)
    
with open('body_language.pkl', 'wb') as f:
    pickle.dump(fit_models['lr'], f) # saving the best model

