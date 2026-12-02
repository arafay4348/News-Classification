"""
label_cluster.py - Step 7: give every cluster a name with an LLM, then group the
clusters into a small number of categories (the labels for the classifier).

  A. label_clusters()   one LLM call per cluster  -> short topic label + description
  B. make_categories()  one LLM call for all      -> max N categories, no "Other"
  C. (you)              review / edit Cluster_Data/category_mapping.json
  D. apply_mapping()    every article gets its category

LLM: open-source model through the OpenRouter API (OpenAI-compatible chat format).
"""

import json
import os
import re
import time

import requests

BANNED_WORDS = ("other", "misc", "miscellaneous", "general", "mixed", "various")
UNASSIGNED = "UNASSIGNED"


class LLMError(Exception):
    pass


# ----------------------------------------------------------------------
# LLM call
# ----------------------------------------------------------------------

def call_llm(messages, lcfg, api_key, log):
    """Send chat messages, return the reply text. Retries on 429 / 5xx / network errors."""
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    body = {
        "model": lcfg["model"],
        "messages": messages,
        "temperature": lcfg["temperature"],
        "max_tokens": lcfg["max_output_tokens"],
        "seed": lcfg["seed"],
    }
    for attempt in range(1, lcfg["max_retries"] + 1):
        try:
            r = requests.post(lcfg["url"], headers=headers, json=body, timeout=lcfg["timeout"])
        except requests.RequestException as e:
            log.warning(f"Network error ({e.__class__.__name__}), retry {attempt}")
            time.sleep(3 * attempt)
            continue
        if r.status_code == 200:
            data = r.json()
            text = data["choices"][0]["message"]["content"] or ""
            usage = data.get("usage", {})
            return text, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
        if r.status_code in (429, 500, 502, 503, 504):
            log.warning(f"HTTP {r.status_code}, retry {attempt}")
            time.sleep(5 * attempt)
            continue
        raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}")       # 401/402/400 -> stop
    raise LLMError("Too many failed attempts")


def extract_json(text):
    """The model should reply with JSON only, but sometimes adds ```json fences, a
    sentence around it, // comments or a comma before ] or }. Clean that, then parse
    the outermost {...} block."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in reply")
    block = text[start:end + 1]
    block = re.sub(r"//[^\n\"]*$", "", block, flags=re.M)        # // comments at line end
    block = re.sub(r",\s*([\]}])", r"\1", block)                 # trailing commas
    return json.loads(block)


def ask_json(messages, lcfg, api_key, log, stats):
    """call_llm + extract_json, with a retry if the reply is not valid JSON."""
    for attempt in range(1, 4):
        text, tin, tout = call_llm(messages, lcfg, api_key, log)
        stats["calls"] += 1
        stats["tokens_in"] += tin
        stats["tokens_out"] += tout
        try:
            return extract_json(text)
        except (ValueError, json.JSONDecodeError) as e:
            near = text[max(0, getattr(e, "pos", 0) - 80): getattr(e, "pos", 0) + 40]
            log.warning(f"Reply was not valid JSON ({e}), retry {attempt} | near: {near!r}")
    raise LLMError("Model did not return valid JSON")


# ----------------------------------------------------------------------
# A. label every cluster
# ----------------------------------------------------------------------

SYSTEM_LABEL = "You are a news editor who names groups of news articles. Reply with JSON only."


def build_label_prompt(p, n_titles):
    titles = "\n".join(f"- {t}" for t in p["representative_titles"][:n_titles])
    sources = ", ".join(p["top_sources"].keys())
    return (
        "A clustering algorithm grouped these news articles together.\n"
        f"Number of articles: {p['size']}\n"
        f"Most common words: {', '.join(p['top_words'])}\n"
        f"Main sources: {sources}\n"
        f"Typical headlines:\n{titles}\n\n"
        "Give this group a short, specific topic label (2-4 words) and a one-sentence "
        "description of what the articles are about.\n"
        'Reply with JSON only: {"label": "...", "description": "..."}'
    )


def label_clusters(profiles, lcfg, api_key, cache_path, log, stats, relabel=False):
    """One call per cluster. Results are cached, so a crash or re-run does not pay twice."""
    cache = {}
    if os.path.exists(cache_path) and not relabel:
        with open(cache_path, "r", encoding="utf-8") as f:
            cache = {item["cluster_id"]: item for item in json.load(f)}
    results = []
    for p in profiles:
        cid = p["cluster_id"]
        if cid in cache:
            results.append(cache[cid])
            continue
        messages = [{"role": "system", "content": SYSTEM_LABEL},
                    {"role": "user", "content": build_label_prompt(p, lcfg["titles_per_cluster"])}]
        reply = ask_json(messages, lcfg, api_key, log, stats)
        item = {
            "cluster_id": cid,
            "size": p["size"],
            "label": str(reply.get("label", "")).strip() or f"Cluster {cid}",
            "description": str(reply.get("description", "")).strip(),
            "top_words": p["top_words"][:8],
        }
        results.append(item)
        cache[cid] = item
        with open(cache_path, "w", encoding="utf-8") as f:            # save after every cluster
            json.dump(sorted(cache.values(), key=lambda x: x["cluster_id"]), f,
                      indent=2, ensure_ascii=False)
        log.info(f"#{cid:<3} {item['label']}  ({p['size']:,})")
    return results


# ----------------------------------------------------------------------
# B. group clusters into categories
# ----------------------------------------------------------------------

SYSTEM_CATEGORY = ("You are a news editor who designs the category list of a news website. "
                   "Reply with JSON only.")


def build_category_prompt(labels, min_cat, max_cat):
    """Groups are written as 'id 12 = Netflix Streaming News: ...'. No article counts,
    because the model mixed counts up with ids. The answer gives one line per id."""
    ids = [x["cluster_id"] for x in labels]
    lines = "\n".join(f"id {x['cluster_id']} = {x['label']}: {x['description']}" for x in labels)
    return (
        f"Below are {len(labels)} groups of news articles.\n\n"
        f"{lines}\n\n"
        f"Create between {min_cat} and {max_cat} broad news categories and put every group "
        "into one of them. These categories will be the classes of a news classifier.\n"
        "Rules:\n"
        f"- the only valid ids are {min(ids)} to {max(ids)}; give every id exactly once\n"
        f"- use at least {min_cat} and at most {max_cat} categories\n"
        "- category names are 1-3 words, broad and clear (for example: Sports, Technology, Health)\n"
        "- never make a catch-all category such as Other, Miscellaneous, General or Mixed\n"
        "- put each group where most of its articles belong\n"
        "- write every id out in full, never use '...' and never add comments\n"
        "Reply with JSON only, in this format:\n"
        '{"categories": [{"name": "Sports", "description": "one sentence"}], '
        '"assignments": [{"id": 0, "category": "Sports"}, {"id": 1, "category": "..."}]}'
    )


def parse_categories(reply):
    """Turn {"categories": [...], "assignments": [...]} into
    [{"name", "description", "cluster_ids"}]. Also accepts the older format where each
    category has its own "cluster_ids" list."""
    cats = {}
    for c in reply.get("categories", []):
        name = str(c.get("name", "")).strip()
        if name:
            cats[name] = {"name": name, "description": str(c.get("description", "")).strip(),
                          "cluster_ids": [int(i) for i in c.get("cluster_ids", [])]}
    lower = {n.lower(): n for n in cats}
    for a in reply.get("assignments", []):
        cat = str(a.get("category", "")).strip()
        name = lower.get(cat.lower())
        if name is None:                       # category used but not declared -> add it
            name = cat
            cats[name] = {"name": name, "description": "", "cluster_ids": []}
            lower[name.lower()] = name
        cats[name]["cluster_ids"].append(int(a["id"]))
    return [c for c in cats.values() if c["cluster_ids"]]


def check_categories(categories, all_ids, min_cat, max_cat):
    """Return a list of problems (empty list = valid).
    categories: list of {"name", "description", "cluster_ids"}"""
    problems = []
    unassigned = [c for c in categories if c["name"].upper() == UNASSIGNED]
    categories = [c for c in categories if c["name"].upper() != UNASSIGNED]
    for c in unassigned:
        if c["cluster_ids"]:
            problems.append(f"move groups {c['cluster_ids']} out of {UNASSIGNED} into a category")
    if not min_cat <= len(categories) <= max_cat:
        problems.append(f"there are {len(categories)} categories, allowed {min_cat}-{max_cat}")
    seen = {}
    for c in categories:
        name = c["name"]
        if any(w in name.lower().split() for w in BANNED_WORDS):
            problems.append(f"category '{name}' is a catch-all name, not allowed")
        if not c["cluster_ids"]:
            problems.append(f"category '{name}' has no groups")
        for cid in c["cluster_ids"]:
            if cid in seen:
                problems.append(f"group {cid} is in both '{seen[cid]}' and '{name}'")
            seen[cid] = name
    for c in unassigned:
        for cid in c["cluster_ids"]:
            seen.setdefault(cid, UNASSIGNED)
    missing = sorted(set(all_ids) - set(seen))
    unknown = sorted(set(seen) - set(all_ids))
    if missing:
        problems.append(f"groups missing from every category: {missing}")
    if unknown:
        problems.append(f"unknown group ids: {unknown}")
    names = [c["name"].lower() for c in categories]
    if len(names) != len(set(names)):
        problems.append("two categories have the same name")
    return problems


def make_categories(labels, lcfg, api_key, log, stats):
    """Ask the LLM; if the answer breaks a rule, ask again with the list of problems.
    Every attempt starts fresh (original prompt + problems), so a long broken answer
    does not confuse the next one. The best answer is kept for manual review."""
    min_cat, max_cat = lcfg["min_categories"], lcfg["max_categories"]
    all_ids = [x["cluster_id"] for x in labels]
    prompt = build_category_prompt(labels, min_cat, max_cat)
    best, best_problems, problems = None, None, []
    for attempt in range(1, lcfg["category_attempts"] + 1):
        text = prompt
        if problems:
            text += ("\n\nA previous answer broke these rules, avoid them:\n- "
                     + "\n- ".join(problems))
        messages = [{"role": "system", "content": SYSTEM_CATEGORY},
                    {"role": "user", "content": text}]
        try:
            categories = parse_categories(ask_json(messages, lcfg, api_key, log, stats))
        except (LLMError, KeyError, TypeError, ValueError) as e:
            log.warning(f"Attempt {attempt} failed: {e}")
            continue
        problems = check_categories(categories, all_ids, min_cat, max_cat)
        if not problems:
            log.info(f"Categories OK on attempt {attempt}: {len(categories)} categories")
            return categories, []
        log.warning(f"Attempt {attempt} broke the rules: {problems}")
        if best is None or len(problems) < len(best_problems):
            best, best_problems = categories, problems
    if best is None:
        raise LLMError("No usable category answer from the model")
    return clean_for_review(best, all_ids), best_problems


def clean_for_review(categories, all_ids):
    """Drop unknown ids and duplicates; put missing ids in UNASSIGNED so you can move them."""
    seen, out = set(), []
    for c in categories:
        ids = [i for i in c["cluster_ids"] if i in all_ids and i not in seen]
        seen.update(ids)
        if ids:
            out.append({**c, "cluster_ids": ids})
    missing = [i for i in all_ids if i not in seen]
    if missing:
        out.append({"name": UNASSIGNED, "description": "Move each of these into a category",
                    "cluster_ids": missing})
    return out


# ----------------------------------------------------------------------
# C. the mapping file you review
# ----------------------------------------------------------------------

def to_mapping_file(categories, labels):
    """Readable version: each group is written as "id: label", so you can move a whole
    line from one category to another while reviewing."""
    by_id = {x["cluster_id"]: x for x in labels}
    out = {}
    for c in sorted(categories, key=lambda c: -sum(by_id[i]["size"] for i in c["cluster_ids"]
                                                   if i in by_id)):
        out[c["name"]] = {
            "description": c["description"],
            "clusters": [f"{i}: {by_id[i]['label']}" if i in by_id else str(i)
                         for i in sorted(c["cluster_ids"])],
        }
    return {"categories": out}


def from_mapping_file(mapping):
    """Read the (possibly edited) mapping file back into the list format."""
    categories = []
    for name, info in mapping["categories"].items():
        ids = [int(str(item).split(":")[0].strip()) for item in info["clusters"]]
        if name.strip().upper() == UNASSIGNED and not ids:
            continue                                   # emptied during review -> fine
        categories.append({"name": name.strip(), "description": info.get("description", ""),
                           "cluster_ids": ids})
    return categories


# ----------------------------------------------------------------------
# D. apply to every article
# ----------------------------------------------------------------------

def apply_mapping(df, labels, categories):
    """Add cluster_label, category, category_id columns.
    category_id 0 = biggest category (stable order for the classifier)."""
    label_of = {x["cluster_id"]: x["label"] for x in labels}
    cat_of = {cid: c["name"] for c in categories for cid in c["cluster_ids"]}
    df = df.copy()
    df["cluster_label"] = df["cluster_id"].map(label_of)
    df["category"] = df["cluster_id"].map(cat_of)
    order = df["category"].value_counts().index.tolist()
    df["category_id"] = df["category"].map({name: i for i, name in enumerate(order)})
    return df, order
