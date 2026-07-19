from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from transformers import pipeline, AutoModelForTokenClassification, AutoTokenizer

class UserData(BaseModel):
    user_name: str
    surname: str 
    phone_number: int | None

app = FastAPI()

analyzer_pipe = pipeline("sentiment-analysis")

@app.get('/text-metrics')
def text_metrics(text: str):
    palabras = text.split()
    return {
        "conteo_palabras": len(palabras),
        "total_caracteres": len(text)
    }


@app.get('/text-classification') 
def text_classification(text: str):
    pipe = pipeline("text-classification")
    classified_text = pipe(text)
    return classified_text

@app.get('/sentiment-analysis')
def sentiment_analysis(text: str):
    # Y aquí abajo también usamos analyzer_pipe
    analyzed_text = analyzer_pipe(text)
    return analyzed_text

@app.get('/text-reverse')
def text_reverse(text: str):
    return {"texto_invertido": text[::-1]}

@app.get('/text-repeat')
def text_repeat(text: str, veces: int = 2):
    return {"texto_repetido": (text + " ") * veces}