"""
Main entry point for the HackerRank Orchestrate support triage agent.

Usage:
    python main.py                    # Process all tickets
    python main.py --reindex          # Force re-index the corpus
    python main.py --sample           # Run on sample tickets first (for testing)
"""

import argparse
import csv
import logging
import sys
import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from config import INPUT_CSV, SAMPLE_CSV, OUTPUT_CSV
from agent import TriageAgent

# ──────────────────────────────────────────────
# Logging Setup
# ──────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(Path(__file__).parent / "agent.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)


def process_tickets(input_csv: Path, output_csv: Path, force_reindex: bool = False):
    """
    Read support tickets from CSV, process each through the triage agent,
    and write results to output CSV.
    """
    logger.info(f"Reading tickets from: {input_csv}")
    df = pd.read_csv(input_csv)
    logger.info(f"Loaded {len(df)} tickets.")

    # Initialize agent (this also builds/loads the vector index)
    agent = TriageAgent(force_reindex=force_reindex)

    # Process each ticket
    results = []
    start_time = time.time()

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing tickets"):
        issue = str(row.get("Issue", row.get("issue", "")))
        subject = str(row.get("Subject", row.get("subject", "")))
        company = str(row.get("Company", row.get("company", "")))

        try:
            result = agent.process_ticket(issue, subject, company)
        except Exception as e:
            logger.error(f"Error processing ticket {idx}: {e}", exc_info=True)
            result = {
                "status": "escalated",
                "product_area": "unknown",
                "request_type": "product_issue",
                "response": "This ticket has been escalated to a human agent due to a processing error.",
                "justification": f"Processing error: {str(e)}",
            }

        results.append({
            "issue": issue,
            "subject": subject,
            "company": company,
            "response": result["response"],
            "product_area": result["product_area"],
            "status": result["status"],
            "request_type": result["request_type"],
            "justification": result["justification"],
        })

    elapsed = time.time() - start_time
    logger.info(f"Processed {len(results)} tickets in {elapsed:.1f}s")

    # Write output CSV
    output_df = pd.DataFrame(results)
    output_df.to_csv(output_csv, index=False, quoting=csv.QUOTE_ALL)
    logger.info(f"Output written to: {output_csv}")

    # Print summary statistics
    _print_summary(output_df)


def _print_summary(df: pd.DataFrame):
    """Print a summary of the triage results."""
    print("\n" + "=" * 60)
    print("TRIAGE SUMMARY")
    print("=" * 60)

    print(f"\nTotal tickets: {len(df)}")

    print(f"\nStatus distribution:")
    for status, count in df["status"].value_counts().items():
        print(f"  {status}: {count} ({count/len(df)*100:.0f}%)")

    print(f"\nRequest type distribution:")
    for rtype, count in df["request_type"].value_counts().items():
        print(f"  {rtype}: {count} ({count/len(df)*100:.0f}%)")

    print(f"\nProduct area distribution:")
    for area, count in df["product_area"].value_counts().items():
        print(f"  {area}: {count}")

    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="HackerRank Orchestrate — Support Triage Agent"
    )
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Force re-index the support corpus",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run on sample tickets (for testing/development)",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Custom input CSV path",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Custom output CSV path",
    )
    args = parser.parse_args()

    # Determine input/output paths
    if args.input:
        input_csv = Path(args.input)
    elif args.sample:
        input_csv = SAMPLE_CSV
    else:
        input_csv = INPUT_CSV

    output_csv = Path(args.output) if args.output else OUTPUT_CSV

    if not input_csv.exists():
        logger.error(f"Input CSV not found: {input_csv}")
        sys.exit(1)

    print("\n[*] HackerRank Orchestrate - Support Triage Agent")
    print(f"   Input:  {input_csv}")
    print(f"   Output: {output_csv}")
    print(f"   Reindex: {args.reindex}\n")

    process_tickets(input_csv, output_csv, force_reindex=args.reindex)

    print("\n[OK] Done! Output written to:", output_csv)


if __name__ == "__main__":
    main()
