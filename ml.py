from fastapi import FastAPI, Request, Form
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
import pickle
import uvicorn

app = FastAPI()
templates = Jinja2Templates(directory="templates")

# Load the saved model and vectorizer
model = pickle.load(open('finalized_model.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

@app.get("/", response_class=HTMLResponse)
async def read_item(request: Request):
    return templates.TemplateResponse("index.html", {"request": request, "prediction": None})

@app.post("/predict", response_class=HTMLResponse)
async def predict(request: Request, news_text: str = Form(...)):
    # 1. Vectorize the input text
    data = [news_text]
    vect_text = vectorizer.transform(data)
    
    # 2. Predict
    prediction = model.predict(vect_text)[0]
    
    return templates.TemplateResponse("index.html", {
        "request": request, 
        "prediction": prediction,
        "original_text": news_text
    })

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)