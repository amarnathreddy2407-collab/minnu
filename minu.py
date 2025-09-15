from fastapi import FastAPI, BackgroundTasks, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import os
import openai
import requests
from datetime import datetime, timedelta
import stripe
import base64
from email.mime.text import MIMEText
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build

# ------------------ Environment ------------------
openai.api_key = os.getenv("OPENAI_API_KEY")

GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID")
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET")
GOOGLE_REFRESH_TOKEN = os.getenv("GOOGLE_REFRESH_TOKEN")

STRIPE_SECRET_KEY = os.getenv("STRIPE_SECRET_KEY")
PLAID_CLIENT_ID = os.getenv("PLAID_CLIENT_ID")
PLAID_SECRET = os.getenv("PLAID_SECRET")
PLAID_ENV = os.getenv("PLAID_ENV", "sandbox")

stripe.api_key = STRIPE_SECRET_KEY

# ------------------ Google API Setup ------------------
creds = Credentials(
    None,
    refresh_token=GOOGLE_REFRESH_TOKEN,
    client_id=GOOGLE_CLIENT_ID,
    client_secret=GOOGLE_CLIENT_SECRET,
    token_uri="https://oauth2.googleapis.com/token"
)
gmail_service = build("gmail", "v1", credentials=creds)
calendar_service = build("calendar", "v3", credentials=creds)
docs_service = build("docs", "v1", credentials=creds)
sheets_service = build("sheets", "v4", credentials=creds)

# ------------------ Plaid Setup ------------------
from plaid.api import plaid_api
from plaid.configuration import Configuration
from plaid.model.accounts_balance_get_request import AccountsBalanceGetRequest
from plaid.model.transactions_get_request import TransactionsGetRequest

PLAID_ENV_URLS = {
    "sandbox": "https://sandbox.plaid.com",
    "development": "https://development.plaid.com",
    "production": "https://production.plaid.com"
}
plaid_config = Configuration(
    host=PLAID_ENV_URLS.get(PLAID_ENV, "https://sandbox.plaid.com"),
    api_key={"clientId": PLAID_CLIENT_ID, "secret": PLAID_SECRET}
)
plaid_client = plaid_api.PlaidApi(plaid_config)

# ------------------ FastAPI ------------------
app = FastAPI()

# ------------------ Models ------------------
class Instruction(BaseModel):
    instruction: str
    userPermissions: List[str] = []
    plaidAccessToken: Optional[str] = None

# ------------------ AI Helpers ------------------
def classify_instruction_ai(instruction: str) -> dict:
    prompt = f"""
You are an AI agent that classifies a user's instruction into:
email-send, calendar-create, docs-create, sheets-append,
facebook-post, instagram-post, twitter-post,
finance-balance, finance-transactions, finance-payment,
finance-stock, finance-crypto, openai-general.
Instruction: "{instruction}"
Return JSON: {{ "provider": "", "query": "" }}
"""
    response = openai.ChatCompletion.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )
    import json
    try:
        return json.loads(response.choices[0].message.content)
    except json.JSONDecodeError:
        return {"provider": "openai-general", "query": instruction}

def generate_ai_content(prompt: str) -> str:
    response = openai.ChatCompletion.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7
    )
    return response.choices[0].message.content

# ------------------ Google Functions ------------------
def gmail_send(to: str, subject: str, body: str):
    message = MIMEText(body)
    message["to"] = to
    message["subject"] = subject
    raw = base64.urlsafe_b64encode(message.as_bytes()).decode()
    sent = gmail_service.users().messages().send(userId="me", body={"raw": raw}).execute()
    return sent

def google_calendar_create():
    event = {
        "summary": "AI Event",
        "start": {"dateTime": datetime.utcnow().isoformat() + "Z"},
        "end": {"dateTime": (datetime.utcnow() + timedelta(hours=1)).isoformat() + "Z"}
    }
    event = calendar_service.events().insert(calendarId="primary", body=event).execute()
    return event

def google_docs_create(content: str):
    doc = docs_service.documents().create(body={"title": "AI Doc"}).execute()
    doc_id = doc["documentId"]
    requests_body = {
        "requests": [
            {
                "insertText": {
                    "location": {"index": 1},
                    "text": content
                }
            }
        ]
    }
    docs_service.documents().batchUpdate(documentId=doc_id, body=requests_body).execute()
    return doc

def google_sheets_append(sheet_id: str, row: list):
    result = sheets_service.spreadsheets().values().append(
        spreadsheetId=sheet_id,
        range="Sheet1",
        valueInputOption="RAW",
        body={"values": [row]}
    ).execute()
    return result

# ------------------ Finance Functions ------------------
def send_payment(user_permissions, amount):
    if "payments:write" not in user_permissions:
        raise Exception("Permission denied: payments:write required")
    payment = stripe.PaymentIntent.create(
        amount=int(amount * 100),
        currency="inr",
        payment_method_types=["card"]
    )
    return payment

def check_balance(plaid_access_token: str):
    req = AccountsBalanceGetRequest(access_token=plaid_access_token)
    res = plaid_client.accounts_balance_get(req)
    return res.to_dict()

def list_transactions(plaid_access_token: str):
    start_date = (datetime.utcnow() - timedelta(days=365)).date().isoformat()
    end_date = datetime.utcnow().date().isoformat()
    req = TransactionsGetRequest(
        access_token=plaid_access_token,
        start_date=start_date,
        end_date=end_date
    )
    res = plaid_client.transactions_get(req)
    return res.to_dict()

# ------------------ AI Agent Task ------------------
def handle_ai_task(instruction_obj: Instruction):
    task = classify_instruction_ai(instruction_obj.instruction)
    response = None
    try:
        if task["provider"] == "email-send":
            content = generate_ai_content(instruction_obj.instruction)
            response = gmail_send("test@example.com", "AI Email", content)

        elif task["provider"] == "calendar-create":
            response = google_calendar_create()

        elif task["provider"] == "docs-create":
            content = generate_ai_content(instruction_obj.instruction)
            response = google_docs_create(content)

        elif task["provider"] == "sheets-append":
            row = [instruction_obj.instruction, datetime.utcnow().isoformat()]
            response = google_sheets_append("your-sheet-id", row)

        elif task["provider"] == "finance-payment":
            response = send_payment(instruction_obj.userPermissions, 1000)

        elif task["provider"] == "finance-balance":
            response = check_balance(instruction_obj.plaidAccessToken)

        elif task["provider"] == "finance-transactions":
            response = list_transactions(instruction_obj.plaidAccessToken)

        else:
            response = generate_ai_content(instruction_obj.instruction)

        return {"success": True, "provider": task["provider"], "response": response}
    except Exception as e:
        return {"success": False, "error": str(e)}

# ------------------ API Endpoints ------------------
@app.post("/agent")
def agent_endpoint(instruction: Instruction):
    return handle_ai_task(instruction)

@app.post("/workflow")
def workflow_endpoint(instruction: Instruction, background_tasks: BackgroundTasks):
    background_tasks.add_task(handle_ai_task, instruction)
    return {"status": "Task submitted to AI Agent"}

# ------------------ Run Info ------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=3000, reload=True)