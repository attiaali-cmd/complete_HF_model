import pickle
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class ModelInput(BaseModel):
    age: int
    anaemia: int                   # 0 = No, 1 = Yes
    creatinine_phosphokinase: int
    diabetes: int                  # 0 = No, 1 = Yes
    ejection_fraction: int
    high_blood_pressure: int       # 0 = No, 1 = Yes
    platelets: float
    serum_creatinine: float
    serum_sodium: int
    sex: int                       # 0 = Female, 1 = Male
    smoking: int                   # 0 = No, 1 = Yes

model = pickle.load(open("randomforest.sav", "rb"))

@app.get("/")
def root():
    return {"status": "running"}

@app.post("/Heart_failure_survival")
def predict(data: ModelInput):
    input_list = [
        data.age,
        data.anaemia,
        data.creatinine_phosphokinase,
        data.diabetes,
        data.ejection_fraction,
        data.high_blood_pressure,
        data.platelets,
        data.serum_creatinine,
        data.serum_sodium,
        data.sex,
        data.smoking,
    ]
    prediction = model.predict([input_list])
    if prediction[0] == 0:
        return {"result": "Will Survive"}
    else:
        return {"result": "Will Not Survive"}
