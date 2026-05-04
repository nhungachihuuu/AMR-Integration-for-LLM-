#!/usr/bin/env python3
"""
AMR to Natural Language Description (NLD) using Claude Sonnet 4.6
Cost-optimized: uses Batch API (50% off) + prompt caching (90% off repeated input tokens).

Usage:
    # Submit a batch job (only valid samples)
    python amr_to_nld.py submit data.jsonl

    # Submit a batch job with only the first N valid samples (for testing)
    python amr_to_nld.py submit data.jsonl --limit 10

    # Check status of a running batch
    python amr_to_nld.py status <batch_id>

    # Download results once the batch is complete
    python amr_to_nld.py results <batch_id> data.jsonl -o results.jsonl
"""

import json
import sys
import argparse
import anthropic
from pathlib import Path

# ---------------------------------------------------------------------------
# Prompt (static block marked for caching)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT_STATIC = """You are an expert at reading AMR graphs and describing them in plain 
natural language. Given an AMR graph, write a set of short, clear 
sentences that describe the meaning of the AMR. 
Rules:
- No technical terms like ARG0, ARG1, op1, variable names, etc.
- Each sentence should capture one relationship from the AMR
- Use natural pronouns and nouns to handle repeated entities
- If an argument is missing, skip it, do not mention it is absent
- Keep sentences simple and direct
- Ignore all index markers like ~1, ~2, ~3 in the AMR
- Output ONLY the sentences, no preamble, no intro like "Here are the sentences..." or any other meta-commentary
---
Example 1:
AMR:
(g / give-01
  :ARG0 (p / person
    :name (n / name
      :op1 "John"))
  :ARG1 (b / book)
  :ARG2 (p2 / person
    :name (n2 / name
      :op1 "Mary")))
Output:
John gave a book. The recipient of the book was Mary.
---
Example 2:
AMR:
(s / sell-off-04
  :ARG0 (g3 / group
    :consist-of (p / person
      :ARG0-of (h / hack-04))
    :mod (c3 / criminal-organization
      :name (n / name
        :op1 "Shadow"
        :op2 "Brokers")))
  :ARG1 (t / tool
    :purpose (s2 / spy-01
      :mod (c5 / cyber))
    :ARG0-of (b / belong-01
      :ARG1 (g2 / government-organization
        :ARG0-of (g / govern-01
          :ARG1 (c2 / country
            :name (n2 / name
              :op1 "U.S."))))
      :ARG1-of (c / claim-01
        :ARG0 g3)))
  :manner (a / auction-02
    :mod (o / online))
  :time (c4 / current))
Output:
A criminal organization called the Shadow Brokers conducted a sell-off.
The group consisted of hackers. They sold cyberspy tools. The Shadow 
Brokers claimed these tools belonged to the U.S. government. The 
auction was conducted online. No specific buyer or location was 
mentioned for the auction. This sell-off is currently ongoing.
---
Example 3:
AMR:
(e / exterminate-01
  :ARG0 (p / person
    :name (n / name
      :op1 "Saddam"
      :op2 "Hussein"))
  :ARG1 (o / person
    :ARG0-of (o2 / oppose-01))
  :location (c / country
    :name (n2 / name
      :op1 "Iraq")))
Output:
Saddam Hussein carried out an extermination. The targets of this 
extermination were people who opposed him. This took place in Iraq.
---
Example 4:
AMR:
(s2 / sorry-01
  :ARG1 (w / we)
  :ARG2 (a / and
    :op1 w
    :op2 (w2 / world))
  :ARG2 (c / catch-03
    :ARG1 (a2 / athlete
      :ARG0-of (t / try-01
        :ARG1 (d / deceive-01
          :ARG0 a2
          :ARG1 w)))
    :polarity -
    :time (s / soon
      :ARG2-of (h / have-degree-91
        :ARG1 c
        :ARG3 (m / more))))
  :degree (v / very))

Output:
We are very sorry. We and the world share in this sorrow together.
The athletes tried to deceive us. The athletes were the ones doing 
the deceiving, and we were the recipients of that deception. 
We regret that these athletes were not caught sooner.
---
Example 5:

AMR:
(d / decry-01
  :ARG0 (p2 / person
    :name (n / name
      :op1 "Trump"))
  :ARG1 (a / and
    :op1 (p4 / protect-01
      :ARG0 (c / country
        :name (n2 / name
          :op1 "US"))
      :ARG1 (c2 / country
        :name (n3 / name
          :op1 "Saudi"
          :op2 "Arabia")))
    :op2 (r / reimburse-01
      :ARG1 (p / penny
        :ARG3-of (s2 / spend-01
          :ARG0 (w / we)
          :time (s / sit-01
            :ARG1 c2
            :ARG2 (m2 / multiple
              :op1 (m / monetary-quantity
                :quant 1000000000000
                :unit (d2 / dollar))))))
      :mod (e / every))
      :ARG2 c
      :manner (p3 / proper)
      :polarity -)))

Output:
Trump decried two things. First, he decried the fact that the US
was protecting Saudi Arabia. Second, he decried that Saudi Arabia 
had not properly reimbursed the US for every penny that the US 
spent on protecting Saudi Arabia. This was particularly troubling 
given that Saudi Arabia was sitting on over a trillion dollars."""


def build_request(custom_id: str, amr: str) -> dict:
    """
    Build a single Batch API request object with prompt caching enabled.

    The system prompt is marked with cache_control so it is written to cache
    on the first request and read from cache (at 10% of normal cost) on all
    subsequent requests — a 90% saving on the ~650 static tokens.
    """
    return {
        "custom_id": custom_id,
        "params": {
            "model": "claude-sonnet-4-6",
            "max_tokens": 512,
            "system": [
                {
                    "type": "text",
                    "text": SYSTEM_PROMPT_STATIC,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            "messages": [
                {
                    "role": "user",
                    "content": f"AMR:\n{amr}\nOutput:",
                }
            ],
        },
    }


# ---------------------------------------------------------------------------
# Sub-commands
# ---------------------------------------------------------------------------


def cmd_submit(args):
    """Read the JSONL, filter to valid samples, build batch requests, and submit."""
    client = anthropic.Anthropic()
    input_path = Path(args.input)

    requests = []
    skipped = 0

    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)

            # Skip invalid samples
            if not record.get("is_valid", False):
                skipped += 1
                continue

            amr = record.get("amr", "")
            # Use the record's own idx as custom_id for stable cross-referencing
            custom_id = str(record.get("idx", len(requests)))
            requests.append(build_request(custom_id, amr))

            # Stop early if --limit is set (useful for testing)
            if args.limit and len(requests) >= args.limit:
                break

    print(f"Skipped {skipped} invalid record(s).")
    print(f"Loaded {len(requests)} valid record(s) from {input_path}"
          + (f" (capped at --limit {args.limit})" if args.limit else ""))

    if not requests:
        print("No valid records to submit. Exiting.")
        return

    print("Submitting batch ...")
    batch = client.messages.batches.create(requests=requests)

    print(f"\nBatch submitted successfully!")
    print(f"  Batch ID : {batch.id}")
    print(f"  Status   : {batch.processing_status}")
    print(f"\nTo check status:")
    print(f"  python {sys.argv[0]} status {batch.id}")
    print(f"\nTo download results once complete:")
    print(f"  python {sys.argv[0]} results {batch.id} {input_path}")


def cmd_status(args):
    """Poll the status of a submitted batch."""
    client = anthropic.Anthropic()
    batch = client.messages.batches.retrieve(args.batch_id)

    print(f"Batch ID : {batch.id}")
    print(f"Status   : {batch.processing_status}")
    counts = batch.request_counts
    print(f"Requests : {counts.processing} processing, "
          f"{counts.succeeded} succeeded, "
          f"{counts.errored} errored, "
          f"{counts.canceled} canceled")

    if batch.processing_status == "ended":
        print("\nBatch is complete — ready to download results.")
    else:
        print("\nBatch is still processing. Check again in a few minutes.")


def cmd_results(args):
    """Download batch results and merge with the original JSONL.

    Only records that were submitted (is_valid=True) will have amr_nld populated.
    Invalid records are written through unchanged.
    """
    client = anthropic.Anthropic()

    # Load original records indexed by their idx field
    input_path = Path(args.input)
    records: dict[str, dict] = {}
    ordered_keys: list[str] = []

    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                record = json.loads(line)
                key = str(record.get("idx", len(records)))
                records[key] = record
                ordered_keys.append(key)

    # Determine output path
    output_path = Path(args.output) if args.output else input_path.with_stem(input_path.stem + "_nld")

    succeeded = 0
    errors = 0

    for result in client.messages.batches.results(args.batch_id):
        key = result.custom_id
        record = records.get(key, {})

        if result.result.type == "succeeded":
            content = result.result.message.content
            stop_reason = result.result.message.stop_reason
            if content and content[0].text.strip():
                nld = content[0].text.strip()
                record["amr_nld"] = nld
                succeeded += 1
            else:
                record["amr_nld"] = ""
                print(f"  [record {key}] Warning: empty content (stop_reason={stop_reason})")
                errors += 1
        else:
            record["amr_nld"] = ""
            error_detail = getattr(result.result, "error", "unknown error")
            print(f"  [record {key}] Error: {error_detail}")
            errors += 1

        records[key] = record

    # Write output in original order
    with output_path.open("w", encoding="utf-8") as out:
        for key in ordered_keys:
            out.write(json.dumps(records[key], ensure_ascii=False) + "\n")

    print(f"\nDone. {succeeded} succeeded, {errors} errors.")
    print(f"Output written to: {output_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="AMR -> NLD via Claude Sonnet 4.6 (Batch API + prompt caching)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # submit
    p_submit = sub.add_parser("submit", help="Submit a new batch job")
    p_submit.add_argument("input", help="Input JSONL file")
    p_submit.add_argument(
        "--limit", type=int, default=None, metavar="N",
        help="Only submit the first N valid records (useful for testing)"
    )

    # status
    p_status = sub.add_parser("status", help="Check batch job status")
    p_status.add_argument("batch_id", help="Batch ID returned by 'submit'")

    # results
    p_results = sub.add_parser("results", help="Download results and write output JSONL")
    p_results.add_argument("batch_id", help="Batch ID returned by 'submit'")
    p_results.add_argument("input", help="Original input JSONL (to preserve all fields)")
    p_results.add_argument(
        "-o", "--output", help="Output JSONL path (default: <input>_nld.jsonl)"
    )

    args = parser.parse_args()

    if args.command == "submit":
        cmd_submit(args)
    elif args.command == "status":
        cmd_status(args)
    elif args.command == "results":
        cmd_results(args)


if __name__ == "__main__":
    main()





# #!/usr/bin/env python3
# """
# AMR to Natural Language Description (NLD) using Claude Sonnet 4.6
# Cost-optimized: uses Batch API (50% off) + prompt caching (90% off repeated input tokens).

# Usage:
#     # Submit a batch job (only valid samples)
#     python amr_to_nld.py submit data.jsonl

#     # Submit a batch job with only the first N valid samples (for testing)
#     python amr_to_nld.py submit data.jsonl --limit 10

#     # Check status of a running batch
#     python amr_to_nld.py status <batch_id>

#     # Download results once the batch is complete
#     python amr_to_nld.py results <batch_id> data.jsonl -o results.jsonl
# """

# import json
# import sys
# import argparse
# import anthropic
# from pathlib import Path

# # ---------------------------------------------------------------------------
# # Prompt (static block marked for caching)
# # ---------------------------------------------------------------------------

# SYSTEM_PROMPT_STATIC = """You are an expert at reading AMR graphs and describing them in plain 
# natural language. Given an AMR graph, write a set of short, clear 
# sentences that describe the meaning of the AMR. 
# Rules:
# - No technical terms like ARG0, ARG1, op1, variable names, etc.
# - Each sentence should capture one relationship from the AMR
# - Use natural pronouns and nouns to handle repeated entities
# - If an argument is missing, skip it, do not mention it is absent
# - Keep sentences simple and direct
# - Ignore all index markers like ~1, ~2, ~3 in the AMR
# - Output ONLY the sentences, no preamble, no intro like "Here are the sentences..." or any other meta-commentary
# ---
# Example 1:
# AMR:
# (g / give-01
#   :ARG0 (p / person
#     :name (n / name
#       :op1 "John"))
#   :ARG1 (b / book)
#   :ARG2 (p2 / person
#     :name (n2 / name
#       :op1 "Mary")))
# Output:
# John gave a book. The recipient of the book was Mary.
# ---
# Example 2:
# AMR:
# (s / sell-off-04
#   :ARG0 (g3 / group
#     :consist-of (p / person
#       :ARG0-of (h / hack-04))
#     :mod (c3 / criminal-organization
#       :name (n / name
#         :op1 "Shadow"
#         :op2 "Brokers")))
#   :ARG1 (t / tool
#     :purpose (s2 / spy-01
#       :mod (c5 / cyber))
#     :ARG0-of (b / belong-01
#       :ARG1 (g2 / government-organization
#         :ARG0-of (g / govern-01
#           :ARG1 (c2 / country
#             :name (n2 / name
#               :op1 "U.S."))))
#       :ARG1-of (c / claim-01
#         :ARG0 g3)))
#   :manner (a / auction-02
#     :mod (o / online))
#   :time (c4 / current))
# Output:
# A criminal organization called the Shadow Brokers conducted a sell-off.
# The group consisted of hackers. They sold cyberspy tools. The Shadow 
# Brokers claimed these tools belonged to the U.S. government. The 
# auction was conducted online. No specific buyer or location was 
# mentioned for the auction. This sell-off is currently ongoing.
# ---
# Example 3:
# AMR:
# (e / exterminate-01
#   :ARG0 (p / person
#     :name (n / name
#       :op1 "Saddam"
#       :op2 "Hussein"))
#   :ARG1 (o / person
#     :ARG0-of (o2 / oppose-01))
#   :location (c / country
#     :name (n2 / name
#       :op1 "Iraq")))
# Output:
# Saddam Hussein carried out an extermination. The targets of this 
# extermination were people who opposed him. This took place in Iraq.
# ---
# Example 4:
# AMR:
# (s2 / sorry-01
#   :ARG1 (w / we)
#   :ARG2 (a / and
#     :op1 w
#     :op2 (w2 / world))
#   :ARG2 (c / catch-03
#     :ARG1 (a2 / athlete
#       :ARG0-of (t / try-01
#         :ARG1 (d / deceive-01
#           :ARG0 a2
#           :ARG1 w)))
#     :polarity -
#     :time (s / soon
#       :ARG2-of (h / have-degree-91
#         :ARG1 c
#         :ARG3 (m / more))))
#   :degree (v / very))

# Output:
# We are very sorry. We and the world share in this sorrow together.
# The athletes tried to deceive us. The athletes were the ones doing 
# the deceiving, and we were the recipients of that deception. 
# We regret that these athletes were not caught sooner.
# ---
# Example 5:

# AMR:
# (d / decry-01
#   :ARG0 (p2 / person
#     :name (n / name
#       :op1 "Trump"))
#   :ARG1 (a / and
#     :op1 (p4 / protect-01
#       :ARG0 (c / country
#         :name (n2 / name
#           :op1 "US"))
#       :ARG1 (c2 / country
#         :name (n3 / name
#           :op1 "Saudi"
#           :op2 "Arabia")))
#     :op2 (r / reimburse-01
#       :ARG1 (p / penny
#         :ARG3-of (s2 / spend-01
#           :ARG0 (w / we)
#           :time (s / sit-01
#             :ARG1 c2
#             :ARG2 (m2 / multiple
#               :op1 (m / monetary-quantity
#                 :quant 1000000000000
#                 :unit (d2 / dollar))))))
#       :mod (e / every))
#       :ARG2 c
#       :manner (p3 / proper)
#       :polarity -)))

# Output:
# Trump decried two things. First, he decried the fact that the US
# was protecting Saudi Arabia. Second, he decried that Saudi Arabia 
# had not properly reimbursed the US for every penny that the US 
# spent on protecting Saudi Arabia. This was particularly troubling 
# given that Saudi Arabia was sitting on over a trillion dollars."""


# def build_request(custom_id: str, amr: str) -> dict:
#     """
#     Build a single Batch API request object with prompt caching enabled.

#     The system prompt is marked with cache_control so it is written to cache
#     on the first request and read from cache (at 10% of normal cost) on all
#     subsequent requests — a 90% saving on the ~650 static tokens.
#     """
#     return {
#         "custom_id": custom_id,
#         "params": {
#             "model": "claude-sonnet-4-6",
#             "max_tokens": 512,
#             "system": [
#                 {
#                     "type": "text",
#                     "text": SYSTEM_PROMPT_STATIC,
#                     "cache_control": {"type": "ephemeral"},
#                 }
#             ],
#             "messages": [
#                 {
#                     "role": "user",
#                     "content": f"AMR:\n{amr}\nOutput:",
#                 }
#             ],
#         },
#     }


# # ---------------------------------------------------------------------------
# # Sub-commands
# # ---------------------------------------------------------------------------


# def cmd_submit(args):
#     """Read the JSONL, filter to valid samples, build batch requests, and submit."""
#     client = anthropic.Anthropic()
#     input_path = Path(args.input)

#     requests = []
#     skipped = 0

#     with input_path.open("r", encoding="utf-8") as f:
#         for line in f:
#             line = line.strip()
#             if not line:
#                 continue
#             record = json.loads(line)

#             # Skip invalid samples
#             if not record.get("is_valid", False):
#                 skipped += 1
#                 continue

#             amr = record.get("amr", "")
#             # Use the record's own idx as custom_id for stable cross-referencing
#             custom_id = str(record.get("idx", len(requests)))
#             requests.append(build_request(custom_id, amr))

#             # Stop early if --limit is set (useful for testing)
#             if args.limit and len(requests) >= args.limit:
#                 break

#     print(f"Skipped {skipped} invalid record(s).")
#     print(f"Loaded {len(requests)} valid record(s) from {input_path}"
#           + (f" (capped at --limit {args.limit})" if args.limit else ""))

#     if not requests:
#         print("No valid records to submit. Exiting.")
#         return

#     print("Submitting batch ...")
#     batch = client.messages.batches.create(requests=requests)

#     print(f"\nBatch submitted successfully!")
#     print(f"  Batch ID : {batch.id}")
#     print(f"  Status   : {batch.processing_status}")
#     print(f"\nTo check status:")
#     print(f"  python {sys.argv[0]} status {batch.id}")
#     print(f"\nTo download results once complete:")
#     print(f"  python {sys.argv[0]} results {batch.id} {input_path}")


# def cmd_status(args):
#     """Poll the status of a submitted batch."""
#     client = anthropic.Anthropic()
#     batch = client.messages.batches.retrieve(args.batch_id)

#     print(f"Batch ID : {batch.id}")
#     print(f"Status   : {batch.processing_status}")
#     counts = batch.request_counts
#     print(f"Requests : {counts.processing} processing, "
#           f"{counts.succeeded} succeeded, "
#           f"{counts.errored} errored, "
#           f"{counts.canceled} canceled")

#     if batch.processing_status == "ended":
#         print("\nBatch is complete — ready to download results.")
#     else:
#         print("\nBatch is still processing. Check again in a few minutes.")


# def cmd_results(args):
#     """Download batch results and merge with the original JSONL.

#     Only records that were submitted (is_valid=True) will have amr_nld populated.
#     Invalid records are written through unchanged.
#     """
#     client = anthropic.Anthropic()

#     # Load original records indexed by their idx field
#     input_path = Path(args.input)
#     records: dict[str, dict] = {}
#     ordered_keys: list[str] = []

#     with input_path.open("r", encoding="utf-8") as f:
#         for line in f:
#             line = line.strip()
#             if line:
#                 record = json.loads(line)
#                 key = str(record.get("idx", len(records)))
#                 records[key] = record
#                 ordered_keys.append(key)

#     # Determine output path
#     output_path = Path(args.output) if args.output else input_path.with_stem(input_path.stem + "_nld")

#     succeeded = 0
#     errors = 0

#     for result in client.messages.batches.results(args.batch_id):
#         key = result.custom_id
#         record = records.get(key, {})

#         if result.result.type == "succeeded":
#             nld = result.result.message.content[0].text.strip()
#             record["amr_nld"] = nld
#             succeeded += 1
#         else:
#             record["amr_nld"] = ""
#             error_detail = getattr(result.result, "error", "unknown error")
#             print(f"  [record {key}] Error: {error_detail}")
#             errors += 1

#         records[key] = record

#     # Write output in original order
#     with output_path.open("w", encoding="utf-8") as out:
#         for key in ordered_keys:
#             out.write(json.dumps(records[key], ensure_ascii=False) + "\n")

#     print(f"\nDone. {succeeded} succeeded, {errors} errors.")
#     print(f"Output written to: {output_path}")


# # ---------------------------------------------------------------------------
# # CLI
# # ---------------------------------------------------------------------------


# def main():
#     parser = argparse.ArgumentParser(
#         description="AMR -> NLD via Claude Sonnet 4.6 (Batch API + prompt caching)"
#     )
#     sub = parser.add_subparsers(dest="command", required=True)

#     # submit
#     p_submit = sub.add_parser("submit", help="Submit a new batch job")
#     p_submit.add_argument("input", help="Input JSONL file")
#     p_submit.add_argument(
#         "--limit", type=int, default=None, metavar="N",
#         help="Only submit the first N valid records (useful for testing)"
#     )

#     # status
#     p_status = sub.add_parser("status", help="Check batch job status")
#     p_status.add_argument("batch_id", help="Batch ID returned by 'submit'")

#     # results
#     p_results = sub.add_parser("results", help="Download results and write output JSONL")
#     p_results.add_argument("batch_id", help="Batch ID returned by 'submit'")
#     p_results.add_argument("input", help="Original input JSONL (to preserve all fields)")
#     p_results.add_argument(
#         "-o", "--output", help="Output JSONL path (default: <input>_nld.jsonl)"
#     )

#     args = parser.parse_args()

#     if args.command == "submit":
#         cmd_submit(args)
#     elif args.command == "status":
#         cmd_status(args)
#     elif args.command == "results":
#         cmd_results(args)


# if __name__ == "__main__":
#     main()




# # #!/usr/bin/env python3
# # """
# # AMR to Natural Language Description (NLD) using Claude Sonnet 4.6
# # Cost-optimized: uses Batch API (50% off) + prompt caching (90% off repeated input tokens).

# # Usage:
# #     # Submit a batch job
# #     python amr_to_nld.py submit data.jsonl

# #     # Check status of a running batch
# #     python amr_to_nld.py status <batch_id>

# #     # Download results once the batch is complete
# #     python amr_to_nld.py results <batch_id> data.jsonl -o results.jsonl
# # """

# # import json
# # import sys
# # import argparse
# # import anthropic
# # from pathlib import Path

# # # ---------------------------------------------------------------------------
# # # Prompt (static block marked for caching)
# # # ---------------------------------------------------------------------------

# # SYSTEM_PROMPT_STATIC = """You are an expert at reading AMR graphs and describing them in plain 
# # natural language. Given an AMR graph, write a set of short, clear 
# # sentences that describe the meaning of the AMR. 
# # Rules:
# # - No technical terms like ARG0, ARG1, op1, variable names, etc.
# # - Each sentence should capture one relationship from the AMR
# # - Use natural pronouns and nouns to handle repeated entities
# # - If an argument is missing, skip it, do not mention it is absent
# # - Keep sentences simple and direct
# # - Ignore all index markers like ~1, ~2, ~3 in the AMR
# # - Output ONLY the sentences, no preamble, no intro like "Here are the sentences..." or any other meta-commentary
# # ---
# # Example 1:
# # AMR:
# # (g / give-01
# #   :ARG0 (p / person
# #     :name (n / name
# #       :op1 "John"))
# #   :ARG1 (b / book)
# #   :ARG2 (p2 / person
# #     :name (n2 / name
# #       :op1 "Mary")))
# # Output:
# # John gave a book. The recipient of the book was Mary.
# # ---
# # Example 2:
# # AMR:
# # (s / sell-off-04
# #   :ARG0 (g3 / group
# #     :consist-of (p / person
# #       :ARG0-of (h / hack-04))
# #     :mod (c3 / criminal-organization
# #       :name (n / name
# #         :op1 "Shadow"
# #         :op2 "Brokers")))
# #   :ARG1 (t / tool
# #     :purpose (s2 / spy-01
# #       :mod (c5 / cyber))
# #     :ARG0-of (b / belong-01
# #       :ARG1 (g2 / government-organization
# #         :ARG0-of (g / govern-01
# #           :ARG1 (c2 / country
# #             :name (n2 / name
# #               :op1 "U.S."))))
# #       :ARG1-of (c / claim-01
# #         :ARG0 g3)))
# #   :manner (a / auction-02
# #     :mod (o / online))
# #   :time (c4 / current))
# # Output:
# # A criminal organization called the Shadow Brokers conducted a sell-off.
# # The group consisted of hackers. They sold cyberspy tools. The Shadow 
# # Brokers claimed these tools belonged to the U.S. government. The 
# # auction was conducted online. No specific buyer or location was 
# # mentioned for the auction. This sell-off is currently ongoing.
# # ---
# # Example 3:
# # AMR:
# # (e / exterminate-01
# #   :ARG0 (p / person
# #     :name (n / name
# #       :op1 "Saddam"
# #       :op2 "Hussein"))
# #   :ARG1 (o / person
# #     :ARG0-of (o2 / oppose-01))
# #   :location (c / country
# #     :name (n2 / name
# #       :op1 "Iraq")))
# # Output:
# # Saddam Hussein carried out an extermination. The targets of this 
# # extermination were people who opposed him. This took place in Iraq.
# # ---
# # Example 4:
# # AMR:
# # (s2 / sorry-01
# #   :ARG1 (w / we)
# #   :ARG2 (a / and
# #     :op1 w
# #     :op2 (w2 / world))
# #   :ARG2 (c / catch-03
# #     :ARG1 (a2 / athlete
# #       :ARG0-of (t / try-01
# #         :ARG1 (d / deceive-01
# #           :ARG0 a2
# #           :ARG1 w)))
# #     :polarity -
# #     :time (s / soon
# #       :ARG2-of (h / have-degree-91
# #         :ARG1 c
# #         :ARG3 (m / more))))
# #   :degree (v / very))

# # Output:
# # We are very sorry. We and the world share in this sorrow together.
# # The athletes tried to deceive us. The athletes were the ones doing 
# # the deceiving, and we were the recipients of that deception. 
# # We regret that these athletes were not caught sooner.
# # ---
# # Example 5:

# # AMR:
# # (d / decry-01
# #   :ARG0 (p2 / person
# #     :name (n / name
# #       :op1 "Trump"))
# #   :ARG1 (a / and
# #     :op1 (p4 / protect-01
# #       :ARG0 (c / country
# #         :name (n2 / name
# #           :op1 "US"))
# #       :ARG1 (c2 / country
# #         :name (n3 / name
# #           :op1 "Saudi"
# #           :op2 "Arabia")))
# #     :op2 (r / reimburse-01
# #       :ARG1 (p / penny
# #         :ARG3-of (s2 / spend-01
# #           :ARG0 (w / we)
# #           :time (s / sit-01
# #             :ARG1 c2
# #             :ARG2 (m2 / multiple
# #               :op1 (m / monetary-quantity
# #                 :quant 1000000000000
# #                 :unit (d2 / dollar))))))
# #       :mod (e / every))
# #       :ARG2 c
# #       :manner (p3 / proper)
# #       :polarity -)))

# # Output:
# # Trump decried two things. First, he decried the fact that the US
# # was protecting Saudi Arabia. Second, he decried that Saudi Arabia 
# # had not properly reimbursed the US for every penny that the US 
# # spent on protecting Saudi Arabia. This was particularly troubling 
# # given that Saudi Arabia was sitting on over a trillion dollars."""


# # def build_request(custom_id: str, amr: str) -> dict:
# #     """
# #     Build a single Batch API request object with prompt caching enabled.

# #     The system prompt is marked with cache_control so it is written to cache
# #     on the first request and read from cache (at 10% of normal cost) on all
# #     subsequent requests — a 90% saving on the ~650 static tokens.
# #     """
# #     return {
# #         "custom_id": custom_id,
# #         "params": {
# #             "model": "claude-sonnet-4-6",
# #             "max_tokens": 512,
# #             "system": [
# #                 {
# #                     "type": "text",
# #                     "text": SYSTEM_PROMPT_STATIC,
# #                     "cache_control": {"type": "ephemeral"},
# #                 }
# #             ],
# #             "messages": [
# #                 {
# #                     "role": "user",
# #                     "content": f"AMR:\n{amr}\nOutput:",
# #                 }
# #             ],
# #         },
# #     }


# # # ---------------------------------------------------------------------------
# # # Sub-commands
# # # ---------------------------------------------------------------------------


# # def cmd_submit(args):
# #     """Read the JSONL, build batch requests, and submit to the Batch API."""
# #     client = anthropic.Anthropic()
# #     input_path = Path(args.input)

# #     requests = []
# #     with input_path.open("r", encoding="utf-8") as f:
# #         for idx, line in enumerate(f):
# #             line = line.strip()
# #             if not line:
# #                 continue
# #             record = json.loads(line)
# #             amr = record.get("amr", "")
# #             requests.append(build_request(str(idx), amr))

# #     print(f"Loaded {len(requests)} records from {input_path}")
# #     print("Submitting batch ...")

# #     batch = client.messages.batches.create(requests=requests)

# #     print(f"\nBatch submitted successfully!")
# #     print(f"  Batch ID : {batch.id}")
# #     print(f"  Status   : {batch.processing_status}")
# #     print(f"\nTo check status:")
# #     print(f"  python {sys.argv[0]} status {batch.id}")
# #     print(f"\nTo download results once complete:")
# #     print(f"  python {sys.argv[0]} results {batch.id} {input_path}")


# # def cmd_status(args):
# #     """Poll the status of a submitted batch."""
# #     client = anthropic.Anthropic()
# #     batch = client.messages.batches.retrieve(args.batch_id)

# #     print(f"Batch ID : {batch.id}")
# #     print(f"Status   : {batch.processing_status}")
# #     counts = batch.request_counts
# #     print(f"Requests : {counts.processing} processing, "
# #           f"{counts.succeeded} succeeded, "
# #           f"{counts.errored} errored, "
# #           f"{counts.canceled} canceled")

# #     if batch.processing_status == "ended":
# #         print("\nBatch is complete — ready to download results.")
# #     else:
# #         print("\nBatch is still processing. Check again in a few minutes.")


# # def cmd_results(args):
# #     """Download batch results and merge with the original JSONL."""
# #     client = anthropic.Anthropic()

# #     # Load original records indexed by their submission position
# #     input_path = Path(args.input)
# #     records: dict[int, dict] = {}
# #     with input_path.open("r", encoding="utf-8") as f:
# #         for idx, line in enumerate(f):
# #             line = line.strip()
# #             if line:
# #                 records[idx] = json.loads(line)

# #     # Determine output path
# #     if args.output:
# #         output_path = Path(args.output)
# #     else:
# #         output_path = input_path.with_stem(input_path.stem + "_nld")

# #     succeeded = 0
# #     errors = 0

# #     for result in client.messages.batches.results(args.batch_id):
# #         idx = int(result.custom_id)
# #         record = records.get(idx, {})

# #         if result.result.type == "succeeded":
# #             nld = result.result.message.content[0].text.strip()
# #             record["amr_nld"] = nld
# #             succeeded += 1
# #         else:
# #             record["amr_nld"] = ""
# #             error_detail = getattr(result.result, "error", "unknown error")
# #             print(f"  [record {idx}] Error: {error_detail}")
# #             errors += 1

# #         records[idx] = record

# #     # Write output in original order
# #     with output_path.open("w", encoding="utf-8") as out:
# #         for idx in sorted(records):
# #             out.write(json.dumps(records[idx], ensure_ascii=False) + "\n")

# #     print(f"\nDone. {succeeded} succeeded, {errors} errors.")
# #     print(f"Output written to: {output_path}")


# # # ---------------------------------------------------------------------------
# # # CLI
# # # ---------------------------------------------------------------------------


# # def main():
# #     parser = argparse.ArgumentParser(
# #         description="AMR -> NLD via Claude Sonnet 4.6 (Batch API + prompt caching)"
# #     )
# #     sub = parser.add_subparsers(dest="command", required=True)

# #     # submit
# #     p_submit = sub.add_parser("submit", help="Submit a new batch job")
# #     p_submit.add_argument("input", help="Input JSONL file")

# #     # status
# #     p_status = sub.add_parser("status", help="Check batch job status")
# #     p_status.add_argument("batch_id", help="Batch ID returned by 'submit'")

# #     # results
# #     p_results = sub.add_parser("results", help="Download results and write output JSONL")
# #     p_results.add_argument("batch_id", help="Batch ID returned by 'submit'")
# #     p_results.add_argument("input", help="Original input JSONL (to preserve all fields)")
# #     p_results.add_argument(
# #         "-o", "--output", help="Output JSONL path (default: <input>_nld.jsonl)"
# #     )

# #     args = parser.parse_args()

# #     if args.command == "submit":
# #         cmd_submit(args)
# #     elif args.command == "status":
# #         cmd_status(args)
# #     elif args.command == "results":
# #         cmd_results(args)


# # if __name__ == "__main__":
# #     main()