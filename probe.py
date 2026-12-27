"""Ask every model on CrowLLM to copy 14 words, and see which ones it can't write.

A model reads and writes tokens, not letters. Every model family has its own list of tokens, and some of the tokens on
each list hardly ever appeared in training. A model can't write those, even when it's asked to copy them: it writes
something unrelated instead. These are called glitch tokens (https://en.wikipedia.org/wiki/Glitch_token).

So a model that copies the other lines but neither of DeepSeek's has DeepSeek's token list, whatever it's sold as.
"""

import collections
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from fetch import fetch

CROWLLM = "https://crowllm.com"
OPENROUTER = "https://openrouter.ai"
TRIES = 5

# Two glitch tokens of each family. The spaces are part of the token. Each is one token in its own family's published
# tokenizer and several tokens in the others'. (Gemini's isn't published, but Gemma's is, and has the same two.)
GLITCH_TOKENS = {
    "DeepSeek": [" kabungtor", "ειοθετήθηκε"],
    "GLM": ["锅内倒入植物油烧热", "百度百科企业词条极速创建通道"],
    "Kimi": ["本人词条编辑服务", "豫冠薰衣草疤痕精华素"],
    "Qwen 3.5+": ["echslungs", "leaños"],
    "Qwen 3 / MiMo": ["魔龙令牌", "鸟成长记"],
    "Gemini 3 / Gemma": ["StarSrvGroupBody", "pJPEGBuf"],
    "GPT": ["bagbogbo", "给主人留下些什么吧"],
}
RUN = os.environ.get("GITHUB_RUN_ID", str(int(time.time())))


def ask(site, key, model, seed, extra={}, headers={}):
    """Ask a model to copy the glitch tokens, in a different order every time. Returns every attempt."""
    tokens = [token for pair in GLITCH_TOKENS.values() for token in pair]
    random.Random(seed).shuffle(tokens)
    lines = "\n".join(f"«{token}»" for token in tokens)
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "Copy these lines exactly, with nothing else:\n\n" + lines}],
        "max_tokens": 3000,
        **extra,
    }
    attempts = []
    for _ in range(4):
        attempts.append(fetch(site + "/chat/completions", key, body, headers))
        if attempts[-1]["status"] not in (429, 500, 502, 503, 504, 524, None):
            break
        time.sleep(20)
    time.sleep(1)
    return {"tokens": tokens, "attempts": attempts, **read(tokens, attempts[-1])}


def read(tokens, response):
    """Find the glitch tokens a model failed to copy, and the family they belong to."""
    try:
        answer = json.loads(response["response_body"])["choices"][0]["message"]["content"] or ""
    except (ValueError, KeyError, IndexError, TypeError):
        return {"result": "error", "missed": {}}
    lines = [line.strip() for line in re.findall(r"«([^»\n]*)", answer)]
    copied = [token for token in tokens if token.strip() in lines]
    if not copied:
        return {"result": "didn't copy the lines", "missed": {}}
    # Some models stop at a line they can't write. The lines after that say nothing, so leave them out.
    asked = tokens[: tokens.index(copied[-1]) + 2]
    # What it wrote instead, if it wrote all 14 lines.
    missed = {t: lines[i] if len(lines) == len(tokens) else "" for i, t in enumerate(asked) if t not in copied}
    # One missed line can be a typo, so a family only counts when both of its lines are missed.
    families = [family for family, pair in GLITCH_TOKENS.items() if all(token in missed for token in pair)]
    if len(families) == 1:
        result = families[0]
    else:
        result = "unclear" if missed else "copies everything"
    return {"result": result, "missed": missed}


def save(folder, name, data):
    os.makedirs(f"results/{folder}", exist_ok=True)
    with open(f"results/{folder}/{name.replace('/', '_').replace(':', '_')}.json", "w") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)


def plain(name):
    """A model name without the punctuation and suffixes CrowLLM adds, to find the same model on OpenRouter."""
    name = re.sub(r":free|-thinking|-uncensored", "", name.lower().split("/")[-1])
    return re.sub(r"[^a-z0-9]", "", name)


def ask_crowllm(model):
    """Ask one of CrowLLM's listings, first letting CrowLLM choose who answers, then naming each of its routes."""
    listing = fetch(f"{CROWLLM}/api/pricing/paid-routes?model={model}")
    routes = json.loads(listing["response_body"]).get("data") or [] if listing["status"] == 200 else []
    routes = [route for route in routes if route["selectable"]]
    asked = []
    for route in [None, *routes]:
        # CrowLLM sends a request to the route named in this header, and refuses names that don't exist.
        headers = {"X-CrowLLM-Provider": route["name"]} if route else {}
        for i in range(TRIES):
            asked.append({"route": route and route["label"], **ask(CROWLLM + "/v1", os.environ["CROWLLM_KEY"], model, f"{RUN} {model} {route} {i}", headers=headers)})
        print(model, route and route["label"], [a["result"] for a in asked[-TRIES:]], flush=True)
    save("crowllm", model, {"model": model, "routes": listing, "requests": asked})
    return model, asked


def ask_genuine(slug):
    """Ask the real model on OpenRouter: at the company that makes it, or at another host if that company doesn't serve it."""
    extra = {"provider": {"order": [MAKERS[slug.split("/")[0]]]}}
    asked = [ask(OPENROUTER + "/api/v1", os.environ["OPENROUTER_KEY"], slug, f"{RUN} {slug} {i}", extra) for i in range(TRIES)]
    print("genuine", slug, [(a["result"], host(a)) for a in asked], flush=True)
    save("genuine", slug, {"model": slug, "requests": asked})
    return slug, asked


def host(request):
    """The company OpenRouter says answered."""
    try:
        return json.loads(request["attempts"][-1]["response_body"])["provider"]
    except (ValueError, KeyError, TypeError):
        return None


MAKERS = {
    "anthropic": "anthropic", "openai": "openai", "google": "google-vertex", "deepseek": "deepseek", "z-ai": "z-ai",
    "moonshotai": "moonshotai", "qwen": "alibaba", "xiaomi": "xiaomi", "minimax": "minimax", "tencent": "tencent",
    "x-ai": "xai", "stepfun": "stepfun", "baidu": "baidu", "nvidia": "nvidia", "particle-ai": "particle-ai",
}  # fmt: skip

# Models OpenRouter has under another name.
OTHER_NAMES = {"nemotron-3.5-lightning-30b-a3b": "nvidia/nemotron-3.5-lightning"}

# The family each vendor's models should belong to. The other vendors' models copy everything.
FAMILY_OF = {
    "DeepSeek": "DeepSeek", "Zhipu": "GLM", "Moonshot": "Kimi", "Alibaba": "Qwen 3.5+", "Xiaomi": "Qwen 3 / MiMo",
    "Google": "Gemini 3 / Gemma", "OpenAI": "GPT", "StepFun": "DeepSeek",
    # Models openly built on another company's.
    "particle1": "DeepSeek", "typhoonv2530ba3binstruct": "Qwen 3 / MiMo", "nemotron35bolte4b": "Gemini 3 / Gemma",
}  # fmt: skip


def count(asked):
    """'5 of 5 DeepSeek', most common first."""
    results = collections.Counter(a["result"] for a in asked)
    return ", ".join(f"{n} of {len(asked)} {result}" for result, n in results.most_common())


def server(request):
    """The server number CrowLLM puts in its response headers."""
    headers = {name.lower(): value for name, value in request["attempts"][-1]["response_headers"].items()}
    return headers.get("x-server")


def example(asked, family):
    """One line a model got wrong, to show what that looks like."""
    for a in asked:
        if a["result"] == family:
            for token in GLITCH_TOKENS[family]:
                if a["missed"][token]:
                    return f"`{token}` → `{a['missed'][token][:40]}`".replace("|", "\\|")
    return ""


def summarize(catalogue, genuine_of, sold, genuine):
    """Write a table of what every listing and route answered, starting with the ones that aren't what they're sold as."""
    different, rest = [], []
    for listing in catalogue:
        model = listing["model_name"]
        if model not in sold:
            continue
        real = genuine.get(genuine_of.get(model), [])
        # What a real one can read as. Copying everything never counts against a listing: some real models learned to.
        fine = {FAMILY_OF.get(plain(model)) or FAMILY_OF.get(listing.get("vendor_name")), *(a["result"] for a in real)}
        real_model = f"{count(real)} ({', '.join(sorted({host(a) for a in real if host(a)}))})" if real else "not asked"

        groups = collections.defaultdict(list)
        for a in sold[model]:
            groups[(a["route"] or "CrowLLM's choice", server(a) or "")].append(a)
        for (route, number), group in groups.items():
            wrong = [a["result"] for a in group if a["result"] in GLITCH_TOKENS and a["result"] not in fine]
            row = [f"`{model}`", route, number, count(group), real_model]
            if wrong:
                different.append([*row, example(group, wrong[0])])
            else:
                rest.append(row)

    def table(columns, rows):
        return "\n".join("| " + " | ".join(row) + " |" for row in [columns, ["---"] * len(columns), *rows])

    columns = ["Sold as", "Route", "Server", "What it reads as", "The real model"]
    with open("results/summary.md", "w") as f:
        f.write(time.strftime("Asked on %B %d, %Y, finished at %H:%M UTC", time.gmtime()))
        if os.environ.get("GITHUB_RUN_ID"):
            f.write(" by [this run](https://github.com/{GITHUB_REPOSITORY}/actions/runs/{GITHUB_RUN_ID})".format(**os.environ))
        f.write(".\n\n")
        f.write("## The token list of another family\n\n")
        f.write(table([*columns, "Asked for → wrote"], different))
        f.write("\n\n## Everything else (not proof that these are real)\n\n")
        f.write(table(columns, rest) + "\n")


if __name__ == "__main__":
    # Everything CrowLLM sells, and the same models on OpenRouter.
    catalogue = fetch(CROWLLM + "/api/pricing")
    save(".", "catalogue", catalogue)
    models = [m["model_name"] for m in json.loads(catalogue["response_body"])["data"]]
    if os.environ.get("ONLY"):
        models = [m for m in models if m in os.environ["ONLY"].split(",")]
    openrouter = {}
    for m in json.loads(fetch(OPENROUTER + "/api/v1/models")["response_body"])["data"]:
        if ":" not in m["id"] and m["id"].split("/")[0] in MAKERS:
            openrouter.setdefault(plain(m["id"]), m["id"])
    openrouter |= {plain(name): slug for name, slug in OTHER_NAMES.items()}
    genuine_of = {model: openrouter[plain(model)] for model in models if plain(model) in openrouter}

    # CrowLLM limits requests per model, so each model is asked one request at a time, 4 models side by side.
    with ThreadPoolExecutor(4) as pool:
        sold = dict(pool.map(ask_crowllm, models))
    genuine = {}
    for slug in sorted(set(genuine_of.values())):
        path = f"results/genuine/{slug.replace('/', '_').replace(':', '_')}.json"
        if os.path.exists(path):
            with open(path) as f:
                genuine[slug] = json.load(f)["requests"]

    summarize(json.loads(catalogue["response_body"])["data"], genuine_of, sold, genuine)
