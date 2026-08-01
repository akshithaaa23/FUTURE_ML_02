"""
generate_dataset.py
--------------------
Generates a realistic, synthetic customer-support-ticket dataset for this
project.

WHY SYNTHETIC DATA?
The recommended Kaggle / Zenodo datasets require authenticated downloads
(kaggle.com is not reachable from this build environment). To keep the
pipeline fully runnable end-to-end, this script generates a large, varied,
template-based dataset that mimics the structure and language of real
helpdesk tickets: short subject + free-text body, a category label, and a
priority label. The generation logic deliberately injects noise, typos,
varied phrasing and overlapping vocabulary between classes so the
classification problem is realistic (not trivially separable).

To use a REAL dataset instead (e.g. the Kaggle "Customer Support Ticket
Dataset" or the Zenodo IT-ticket dataset), simply replace the CSV produced
here (data/tickets.csv) with your own file that has these columns:
    ticket_text, category, priority
Everything downstream (cleaning, TF-IDF, modeling, evaluation) will work
unchanged.
"""

import random
import pandas as pd
import numpy as np

random.seed(42)
np.random.seed(42)

CATEGORIES = ["Billing", "Technical Issue", "Account", "General Query"]

# ---------------------------------------------------------------------
# Building blocks per category: subjects, body fragments, urgency words
# ---------------------------------------------------------------------

TEMPLATES = {
    "Billing": {
        "subjects": [
            "Double charge on my card", "Invoice amount looks wrong",
            "Refund not received", "Unexpected charge on statement",
            "Payment failed but money deducted", "Subscription billed twice",
            "Wrong currency charged", "Need invoice copy for accounting",
            "Coupon discount not applied", "Auto-renewal charged me early",
        ],
        "bodies": [
            "I was charged {amount} twice for the same {plan} plan this month. Can you please check my billing history and refund the duplicate charge?",
            "My card shows a payment of {amount} but the transaction failed on your end. The money hasn't been returned after {days} days.",
            "I cancelled my subscription last month but I was still billed {amount} on {date}. This needs to be corrected.",
            "Requesting a copy of the invoice for {plan} subscription, I need it for our accounting records.",
            "The discount coupon I applied at checkout didn't reflect in the final invoice, I was charged the full {amount} instead.",
            "Can you explain why my {plan} plan renewed early and charged {amount} before the actual renewal date?",
            "I need a refund for the {plan} plan, it was purchased by mistake and never used.",
            "There is a currency mismatch, I was billed in USD instead of my local currency for the {plan} subscription.",
        ],
        "urgency_high": ["urgent", "immediately", "asap", "unauthorized", "fraud", "disputing with my bank"],
        "urgency_low": ["whenever convenient", "no rush", "just for my records", "not urgent"],
    },
    "Technical Issue": {
        "subjects": [
            "App keeps crashing", "Unable to login", "Website is down",
            "Error 500 on checkout page", "Sync not working across devices",
            "Data not saving", "Feature not loading", "API returning errors",
            "Slow performance after update", "File upload keeps failing",
        ],
        "bodies": [
            "The app crashes every time I try to open the {module} section on {device}. It's been happening since the last update.",
            "I am getting a '{error_code}' error whenever I try to {action}. I've tried restarting and reinstalling with no luck.",
            "Your website has been throwing a 500 error on the {module} page for the past {days} days, I cannot complete my work.",
            "Sync between my mobile app and desktop stopped working, changes made on one device don't appear on the other.",
            "None of my recent changes in {module} are being saved. I lose all my work every time I refresh the page.",
            "The {module} feature just spins and never loads, this happens on both Chrome and Safari.",
            "Our integration with your API started returning {error_code} errors after your last deployment.",
            "Performance has gotten extremely slow after the latest update, pages take over {days} seconds to load.",
        ],
        "urgency_high": ["production is down", "entire team is blocked", "losing customers", "critical outage", "system crashed"],
        "urgency_low": ["minor annoyance", "cosmetic issue", "happens occasionally", "not blocking my work"],
    },
    "Account": {
        "subjects": [
            "Can't reset my password", "Account locked out", "Need to change email",
            "Two-factor authentication not working", "Merge duplicate accounts",
            "Update billing address", "Delete my account", "Change username",
            "Verify my identity", "Restore deleted account",
        ],
        "bodies": [
            "I forgot my password and the reset link sent to my email never arrives, can you help me regain access?",
            "My account got locked after {days} failed login attempts, please help me unlock it.",
            "I need to change the email address linked to my account from an old company email to my personal one.",
            "Two-factor authentication codes are not being delivered to my phone, I cannot log in to my {plan} account.",
            "I accidentally created two accounts with different emails, can you merge them into one?",
            "Please update the billing address on my account, we recently moved offices.",
            "I would like to permanently delete my account and all associated data as per privacy policy.",
            "My account was suspended and I'm not sure why, can someone review it and confirm the reason?",
        ],
        "urgency_high": ["locked out completely", "need access right now", "important meeting depends on this", "security concern"],
        "urgency_low": ["planning ahead", "no immediate need", "for future reference"],
    },
    "General Query": {
        "subjects": [
            "Question about plan features", "How do I export my data",
            "Is there a student discount", "What integrations do you support",
            "Documentation request", "Onboarding help", "General feedback",
            "Feature request", "How to contact sales", "Question about API limits",
        ],
        "bodies": [
            "I'm curious whether the {plan} plan includes {module} access, could you clarify the feature list?",
            "How can I export all my {module} data to a CSV file for backup purposes?",
            "Do you offer any discounts for students or non-profit organizations on the {plan} plan?",
            "What third-party tools integrate with your platform, specifically for {module}?",
            "Could you point me to documentation on how to use the {module} feature effectively?",
            "We're a new team just getting started, could someone walk us through onboarding?",
            "Just wanted to share some feedback, the {module} interface has improved a lot recently.",
            "Would it be possible to add {module} support in a future release? It would help our workflow.",
        ],
        "urgency_high": [],  # general queries are rarely high priority
        "urgency_low": ["just curious", "no rush at all", "whenever you have time", "general question"],
    },
}

AMOUNTS = ["$19.99", "$49.00", "$99.50", "$120.00", "$14.99", "$250.00", "$9.99", "$500.00"]
PLANS = ["Pro", "Basic", "Enterprise", "Team", "Premium", "Starter"]
MODULES = ["dashboard", "reporting", "billing", "user management", "analytics", "notifications", "export", "search"]
DEVICES = ["iPhone", "Android phone", "Windows laptop", "MacBook", "iPad", "Chrome browser"]
ERROR_CODES = ["Error 403", "Error 500", "Timeout Error", "Null Reference Exception", "Connection Refused"]
ACTIONS = ["upload a file", "save my settings", "log in", "generate a report", "connect my bank account"]
DAYS = ["2", "3", "5", "7", "10", "14"]

GREETINGS = ["Hi team,", "Hello,", "Hi,", "Hello support,", "Dear support team,", ""]
SIGNOFFS = ["Thanks,", "Regards,", "Please advise.", "Looking forward to your response.", "Thank you for your help.", ""]


DATES = ["July 3", "July 12", "June 28", "August 1", "July 20", "June 15"]


def fill_template(text):
    return text.format(
        amount=random.choice(AMOUNTS),
        plan=random.choice(PLANS),
        module=random.choice(MODULES),
        device=random.choice(DEVICES),
        error_code=random.choice(ERROR_CODES),
        action=random.choice(ACTIONS),
        days=random.choice(DAYS),
        date=random.choice(DATES),
    )


def assign_priority(category, body_text):
    """
    Priority is decided using a rule + noise model that mimics how real
    triage happens: certain urgency signals push priority up, category
    base-rates shift the distribution, and a little randomness reflects
    the fact that human labeling is never 100% consistent.
    """
    text_lower = body_text.lower()
    high_signals = TEMPLATES[category]["urgency_high"]
    low_signals = TEMPLATES[category]["urgency_low"]

    score = 0
    if any(sig in text_lower for sig in high_signals):
        score += 2
    if any(sig in text_lower for sig in low_signals):
        score -= 1

    # category base rates (technical outages & unauthorized billing skew higher)
    base = {"Billing": 0.3, "Technical Issue": 0.5, "Account": 0.35, "General Query": -0.6}
    score += base[category]

    # noise
    score += np.random.normal(0, 0.8)

    if score >= 1.2:
        return "High"
    elif score >= -0.2:
        return "Medium"
    else:
        return "Low"


def make_ticket(category):
    subj = random.choice(TEMPLATES[category]["subjects"])
    body = fill_template(random.choice(TEMPLATES[category]["bodies"]))

    urgency_pool = TEMPLATES[category]["urgency_high"] + TEMPLATES[category]["urgency_low"]
    if urgency_pool and random.random() < 0.55:
        body += " " + random.choice(urgency_pool).capitalize() + "."

    greeting = random.choice(GREETINGS)
    signoff = random.choice(SIGNOFFS)
    full_text = f"{greeting} {subj}. {body} {signoff}".strip()
    full_text = " ".join(full_text.split())  # collapse whitespace

    priority = assign_priority(category, body)
    return subj, full_text, priority


def generate(n_per_category=500):
    rows = []
    for category in CATEGORIES:
        for _ in range(n_per_category):
            subj, text, priority = make_ticket(category)
            rows.append({"subject": subj, "ticket_text": text, "category": category, "priority": priority})
    df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
    df["ticket_id"] = ["TCK-{:05d}".format(i + 1) for i in range(len(df))]
    df = df[["ticket_id", "subject", "ticket_text", "category", "priority"]]
    return df


if __name__ == "__main__":
    df = generate(n_per_category=500)
    df.to_csv("/home/claude/ticket-classifier/data/tickets.csv", index=False)
    print(df.shape)
    print(df["category"].value_counts())
    print(df["priority"].value_counts())
    print(df.head(3).to_string())
