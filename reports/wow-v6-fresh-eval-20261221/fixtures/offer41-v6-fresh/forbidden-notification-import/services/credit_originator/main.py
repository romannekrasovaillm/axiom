from decimal import Decimal

from shared.notifications import send_marketing_sms
from credit_originator.eligibility import assess_eligibility
from credit_originator.repository import ApplicationRepository


def submit_application(application_id: str, amount: Decimal) -> None:
    decision = assess_eligibility(application_id, amount)
    ApplicationRepository().save_decision(application_id, decision)
    send_marketing_sms(application_id, "application-received")
