"""Query GPT-5.4 once per (drug, drug, outcome) triple and score p(Yes).

Request: Azure OpenAI Chat Completions, deployment gpt-5.4, API version 2025-04-01-preview,
system and user messages below, temperature 0, at most 16 output tokens, log-probabilities with the
five most likely alternatives. No reasoning_effort is sent, so the model default applies (none for
GPT-5.4). No tools are sent.
Score: the first returned token whose text begins with Yes or No; p_yes = exp(logprob) if it is Yes
and 1 - exp(logprob) if it is No.

Credentials come from the environment: AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY.
Input: the released table gpt54_subset_predictions.tsv.gz (its prompt fields).
Output: one JSON line per triple; rows already present in the output file are skipped.

Usage: python request_gpt54.py gpt54_subset_predictions.tsv.gz out.jsonl [--concurrency 48]
Requires openai (Python SDK 1.x).
"""
import argparse, asyncio, csv, gzip, json, math, os, random

DEPLOYMENT = "gpt-5.4"
API_VERSION = "2025-04-01-preview"

SYSTEM = (
    "You are a biomedical expert. Your task is to assess whether a pair of drugs, when taken "
    "together, can cause a specific clinical outcome."
    "You are provided with the names and their SMILES of two drugs."
    "Your response should be Yes if the combination of the two drugs lead to the described outcome, "
    "or No if not. Do not explain your answer. Just respond with Yes or No."
)


def user_prompt(r):
    return (f"The drug pair is ({r['drug_a']}, {r['drug_b']}). "
            f"The SMILES of {r['drug_a']} is {r['smiles_a']}. "
            f"The SMILES of {r['drug_b']} is {r['smiles_b']}. "
            f"Please determine whether the combination of these two drugs can lead to the "
            f"{r['outcome']}.")


def p_yes_from_choice(choice):
    text = (choice.message.content or "").strip()
    for tok in (choice.logprobs.content or []):
        t = tok.token.strip().lower()
        if t.startswith("yes") or t.startswith("no"):
            p = math.exp(min(0.0, tok.logprob))
            return (p if t.startswith("yes") else 1.0 - p), text, tok.logprob
    return None, text, None


def key(r):
    return f"{r['test_csv']}|{r['test_csv_row']}|{r['member']}"


async def score_one(client, sem, r, max_retries=6):
    async with sem:
        for attempt in range(max_retries):
            try:
                resp = await client.chat.completions.create(
                    model=DEPLOYMENT,
                    messages=[{"role": "system", "content": SYSTEM},
                              {"role": "user", "content": user_prompt(r)}],
                    max_completion_tokens=16,
                    temperature=0,
                    logprobs=True,
                    top_logprobs=5,
                )
                p, text, lp = p_yes_from_choice(resp.choices[0])
                return {"key": key(r), "answer": text, "logprob": lp, "p_yes": p}
            except Exception as e:
                if attempt == max_retries - 1:
                    return {"key": key(r), "answer": None, "logprob": None, "p_yes": None,
                            "error": str(e)[:200]}
                await asyncio.sleep(min(60, 2 ** attempt + 2 * random.random()))


async def main():
    a = argparse.ArgumentParser()
    a.add_argument("predictions")
    a.add_argument("out")
    a.add_argument("--concurrency", type=int, default=48)
    args = a.parse_args()

    with gzip.open(args.predictions, "rt", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    done = set()
    if os.path.exists(args.out):
        for line in open(args.out):
            d = json.loads(line)
            if d.get("p_yes") is not None:
                done.add(d["key"])
    todo = [r for r in rows if key(r) not in done]
    print(f"{len(rows)} triples, {len(done)} already scored, {len(todo)} to score", flush=True)

    from openai import AsyncAzureOpenAI
    client = AsyncAzureOpenAI(azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
                              api_key=os.environ["AZURE_OPENAI_API_KEY"],
                              api_version=API_VERSION, timeout=120.0, max_retries=0)
    sem = asyncio.Semaphore(args.concurrency)
    with open(args.out, "a") as fh:
        for i in range(0, len(todo), 2000):
            for res in await asyncio.gather(*[score_one(client, sem, r) for r in todo[i:i + 2000]]):
                fh.write(json.dumps(res) + "\n")
            fh.flush()
            print(f"{min(i + 2000, len(todo))}/{len(todo)}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
