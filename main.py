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
    serum_creatinine: float
    ejection_fraction: int
    age: int

model = pickle.load(open("randomforest.sav", "rb"))

@app.get("/")
def root():
    return {"status": "running"}

@app.post("/Heart_failure_survival")
def predict(data: ModelInput):
    input_list = [
        data.serum_creatinine,
        data.ejection_fraction,
        data.age
    ]
    prediction = model.predict([input_list])
    if prediction[0] == 0:
        return {"result": "Will Survive"}
    else:
        return {"result": "Will Not Survive"}
