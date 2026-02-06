# Customer Support Ticket Auto-Triage (ML + FastAPI)

## 📌 Project Objective
This project automates customer support ticket classification using Machine Learning and Natural Language Processing (NLP).  
The system predicts the category of a support ticket and can be integrated into real-time support workflows to reduce manual effort and improve response time.

## 🎯 Ticket Categories
The model classifies support tickets into:
• Bug Report  
• Feature Request  
• Technical Issue  
• Billing Inquiry  
• Account Management  

## ⚙️ Tech Stack
• Python 3  
• Scikit-learn  
• Pandas & NumPy  
• NLTK (Text preprocessing)  
• FastAPI (REST API)  
• Uvicorn  

## 🧠 Machine Learning Pipeline
1. Text cleaning & preprocessing  
2. Stopword removal using NLTK  
3. TF-IDF Vectorization  
4. Logistic Regression Classifier  
5. Model evaluation using Accuracy, Precision, Recall and F1-Score  

## 🚀 Setup Instructions

1) Clone Repository
git clone <your-github-repo-link>
cd customer-support-ticket-auto-triage

2) Create Virtual Environment
python -m venv venv
venv\Scripts\activate

3) Install Dependencies
pip install -r requirements.txt

4) Train Model
python -m model.train_model

5) Run API Server
python -m uvicorn api.main:app --port 8001

Open Swagger UI locally after running the API:
http://127.0.0.1:8001/docs


## 🔮 API Usage

POST /predict

Request:
{
  "text": "payment failed during checkout"
}

Response:
{
  "predicted_category": "Billing Inquiry"
}

## 📊 Future Improvements
• Train on larger real-world dataset  
• Use Deep Learning (BERT / Transformers)  
• Deploy on cloud  
• Add CI/CD pipeline  

---

Author: Revanth Kolluru
