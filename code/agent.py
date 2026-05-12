"""
Agent orchestrator — coordinates retrieval, classification, and response
generation for each support ticket.
"""

import logging
from typing import Optional

from llm import LLMClient
from retriever import CorpusRetriever
from prompts import SYSTEM_PROMPT, TRIAGE_PROMPT
from config import (
    VALID_STATUSES, VALID_REQUEST_TYPES,
    HIGH_RISK_KEYWORDS, ESCALATION_TRIGGERS, TOP_K_RESULTS,
)

logger = logging.getLogger(__name__)


class TriageAgent:
    """
    Support triage agent that processes tickets through a RAG pipeline:
    1. Route to company corpus
    2. Retrieve relevant docs
    3. Classify and generate response via LLM
    4. Apply safety / escalation overrides
    """

    def __init__(self, force_reindex: bool = False):
        logger.info("Initializing Triage Agent...")
        self.llm = LLMClient()
        self.retriever = CorpusRetriever(force_reindex=force_reindex)
        logger.info("Triage Agent ready.")

    def process_ticket(self, issue: str, subject: str, company: str) -> dict:
        """
        Process a single support ticket end-to-end.

        Args:
            issue: The ticket body text.
            subject: The ticket subject line (may be blank).
            company: The stated company (HackerRank, Claude, Visa, or None).

        Returns:
            Dict with keys: status, product_area, response, justification, request_type
        """
        # Normalize inputs
        issue = str(issue).strip() if issue else ""
        subject = str(subject).strip() if subject else ""
        company = str(company).strip() if company else "None"
        if company.lower() in ("none", "nan", ""):
            company = "None"

        logger.info(f"Processing ticket: [{company}] {subject or issue[:60]}...")

        # Step 1: Determine effective company for retrieval
        effective_company = self._resolve_company(company, issue, subject)

        # Step 2: Retrieve relevant documentation
        query = f"{subject} {issue}" if subject else issue
        retrieved_docs = self.retriever.retrieve(
            query=query,
            company=effective_company if effective_company != "None" else None,
            top_k=TOP_K_RESULTS,
        )
        formatted_docs = self.retriever.format_retrieved_docs(retrieved_docs)

        # Step 3: Pre-check for mandatory escalation
        pre_escalate, escalation_reason = self._check_escalation_triggers(issue, subject)

        # Step 4: Generate structured response via LLM
        triage_prompt = TRIAGE_PROMPT.format(
            issue=issue,
            subject=subject,
            company=company,
            retrieved_docs=formatted_docs,
        )

        result = self.llm.generate_json(SYSTEM_PROMPT, triage_prompt)

        # Step 5: Validate and sanitize output
        result = self._validate_output(result)

        # Step 6: Apply escalation overrides if needed
        if pre_escalate:
            result["status"] = "escalated"
            if escalation_reason:
                result["justification"] = (
                    f"{escalation_reason} {result.get('justification', '')}"
                ).strip()
            if "escalat" not in result.get("response", "").lower():
                result["response"] = (
                    "This ticket has been escalated to a human support agent for further assistance. "
                    + result.get("response", "")
                )

        logger.info(
            f"  -> {result['status']} | {result['request_type']} | {result['product_area']}"
        )
        return result

    def _resolve_company(self, stated_company: str, issue: str, subject: str) -> str:
        """
        Resolve the effective company for retrieval routing.
        If company is stated and valid, use it. Otherwise infer from content.
        """
        valid_companies = {"HackerRank", "Claude", "Visa"}

        if stated_company in valid_companies:
            return stated_company

        # Simple keyword-based inference for "None" company
        text = f"{issue} {subject}".lower()

        if any(kw in text for kw in ["hackerrank", "hacker rank", "test", "assessment", "coding challenge"]):
            return "HackerRank"
        elif any(kw in text for kw in ["claude", "anthropic", "ai assistant"]):
            return "Claude"
        elif any(kw in text for kw in ["visa", "card", "merchant", "payment", "cheque"]):
            return "Visa"

        return "None"

    def _check_escalation_triggers(self, issue: str, subject: str) -> tuple[bool, str]:
        """
        Check if the ticket contains mandatory escalation triggers.
        Returns (should_escalate, reason).
        """
        text = f"{issue} {subject}".lower()

        # Check for explicit escalation triggers
        for trigger in ESCALATION_TRIGGERS:
            if trigger in text:
                return True, f"Escalated due to: {trigger}."

        # Check for high-risk keyword density
        risk_count = sum(1 for kw in HIGH_RISK_KEYWORDS if kw in text)
        if risk_count >= 3:
            return True, "Multiple high-risk signals detected."

        # Check for demands the agent cannot fulfill
        demand_patterns = [
            "refund me",
            "give me my money",
            "ban the seller",
            "ban the merchant",
            "increase my score",
            "change my score",
            "review my answers",
            "move me to the next round",
            "restore my access",
            "delete all files",
        ]
        for pattern in demand_patterns:
            if pattern in text:
                return True, f"User demands action beyond agent capability: '{pattern}'."

        return False, ""

    def _validate_output(self, result: dict) -> dict:
        """Validate and sanitize the LLM output to ensure it conforms to schema."""
        # Ensure all required fields exist
        if "status" not in result or result["status"] not in VALID_STATUSES:
            result["status"] = "escalated"

        if "request_type" not in result or result["request_type"] not in VALID_REQUEST_TYPES:
            result["request_type"] = "product_issue"

        if "product_area" not in result or not result["product_area"]:
            result["product_area"] = "general_support"

        if "response" not in result or not result["response"]:
            result["response"] = "This ticket has been escalated to a human agent for review."

        if "justification" not in result or not result["justification"]:
            result["justification"] = "Automated triage classification."

        return result
