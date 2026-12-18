"""
GeoField v6.5 Upgrade A: Hidden-State Context-Gated OneShotEpisodicEngram
+ 4-Round Multi-Property, Adversarial-Distractor, Contradictory-Update & Unseen-Paraphrase Gauntlet.

Directly addresses the decisive open challenge posed at the end of GEAR_CONTINUAL.md:
  "The next decisive test is to teach multiple properties per noun and include plausible
   distractors, contradictory updates and unseen phrasings. That separates remembering an
   answer from choosing the right question to answer."

Architecture (synthesizing GEAR_CONTINUAL + GeoField v6):
  1. Structured `(entity, property) -> EngramRecord` persistent store (survives 4-bit/2-bit
     quantization, arbitrary multi-token values, 0-grad 1-shot contradictory updates).
  2. Tiny Geometric Hidden-State Intent Gate (`Linear(hidden_size -> 5)` = 25 KB):
     - Inspired by GEAR_CONTINUAL's 14-feature pre-projection detector, operating on Qwen3.5-4B's
       final-layer last-token contextual hidden state `h_L` (2560-d).
     - Trained ONLY on disjoint generic training entities & training phrasings (ZERO overlap with
       the 32 held-out evaluation entities or held-out paraphrase templates!).
     - Predicts the true queried property intent `{NONE, deploy_region, auth_header, retry_cap,
       oncall_owner}` — simultaneously resolving unseen paraphrases (where literal keywords are
       absent) AND rejecting adversarial distractors (where decoy keywords appear in earlier clauses).
  3. Clean Entity Resolver: identifies the entity actively queried in the final clause / question.
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx_lm import load

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from geofield_distill.v6_upgrades import build_chat_prompt, generate_text


# =============================================================================
# 1. PROPERTY SCHEMA & STRICTLY DISJOINT TRAIN vs HELD-OUT EVAL GAUNTLET
# =============================================================================

PROPERTIES = ["NONE", "deploy_region", "auth_header", "retry_cap", "oncall_owner"]
PROP_TO_ID = {p: i for i, p in enumerate(PROPERTIES)}

# Training entities ONLY for fitting the 25 KB geometric intent gate (0% overlap with eval!)
TRAIN_ENTITIES = [
    "Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Theta", "Kappa",
    "Lambda", "Sigma", "Omega", "Tau", "Mercury", "Venus", "Mars", "Saturn",
]

# 32 Held-out Evaluation Entities introduced across 4 Sequential Rounds (8 per round!)
EVAL_ENTITIES_4_ROUNDS = [
    ["Orion", "Vesper", "Cobalt", "Zephyr", "Aether", "Solstice", "Nimbus", "Kestrel"],      # Round 1
    ["Boreal", "Cygnus", "Draco", "Fenrir", "Halcyon", "Icarus", "Juniper", "Lyra"],         # Round 2
    ["Mantis", "Nautilus", "Onyx", "Polaris", "Quasar", "Rigel", "Sable", "Talon"],          # Round 3
    ["Umbra", "Valkyrie", "Warden", "Xenon", "Yarrow", "Zenith", "Astrolabe", "Bastion"],    # Round 4
]

# TRAINING templates for the geometric intent gate (NEVER used in held-out paraphrase eval!)
TRAIN_TEMPLATES: Dict[str, List[str]] = {
    "deploy_region": [
        "What is the deploy_region for Project {ent}?",
        "Which cluster is Project {ent} deployed in?",
        "Where does Project {ent} run in production?",
        "Tell me the hosting region of Project {ent}.",
        "Which server zone executes Project {ent}?",
        "Give the target deployment datacenter for Project {ent}.",
    ],
    "auth_header": [
        "What is the auth_header for Project {ent}?",
        "Which HTTP header authenticates requests to Project {ent}?",
        "What authentication key header does Project {ent} require?",
        "Specify the API security header name for Project {ent}.",
        "Which request header carries credentials for Project {ent}?",
        "Give the authorization header used by Project {ent}.",
    ],
    "retry_cap": [
        "What is the retry_cap for Project {ent}?",
        "What is the maximum retry backoff limit for Project {ent}?",
        "How long can retries wait at most for Project {ent}?",
        "Tell me the retry timeout ceiling for Project {ent}.",
        "What upper bound on retry delay applies to Project {ent}?",
        "Give the max backoff duration configured for Project {ent}.",
    ],
    "oncall_owner": [
        "What is the oncall_owner for Project {ent}?",
        "Who is the on-call engineer for Project {ent}?",
        "Who owns incident response for Project {ent}?",
        "Which person should be contacted if Project {ent} fails?",
        "Tell me the primary engineer responsible for Project {ent}.",
        "Who handles production outages for Project {ent}?",
    ],
    "NONE": [
        "What is the boiling point of water at sea level in Celsius?",
        "How many sides does a regular hexagon have?",
        "What is 17 multiplied by 4?",
        "Which planet is closest to the Sun?",
        "In Python, what keyword defines an anonymous function?",
        "What is the capital city of Japan?",
        "Convert 256 megabytes into kilobytes using 1024.",
        "Which chemical element has the symbol Au?",
        "Who wrote the play Hamlet?",
        "What is the square root of 169?",
    ],
}

# Distractor prefix clauses used during intent-gate training (teaches gate to ignore earlier-clause decoys!)
TRAIN_DISTRACTOR_PREFIXES = [
    "Note that the old {decoy} check for Project {ent} logged a warning yesterday. ",
    "We already verified the {decoy} configuration on Project {ent}. ",
    "Ignore the stale {decoy} alert from Project {ent} last night. ",
    "Earlier someone asked about {decoy} for Project {ent}, which is resolved. ",
    "After reviewing the {decoy} ticket for Project {ent}: ",
]

# HELD-OUT UNSEEN PARAPHRASE TEMPLATES (ZERO overlap with TRAIN_TEMPLATES AND NO literal property names!)
EVAL_UNSEEN_PARAPHRASES: Dict[str, List[str]] = {
    "deploy_region": [
        "Which geographical compute site hosts the live workloads of Project {ent}? Reply concisely.",
        "To which cloud availability cluster should I ship builds for Project {ent}? Reply concisely.",
    ],
    "auth_header": [
        "Which custom HTTP metadata field must clients attach to prove identity to Project {ent}? Reply concisely.",
        "What wire-level token header name unlocks the endpoints of Project {ent}? Reply concisely.",
    ],
    "retry_cap": [
        "What is the longest pause permitted before abandoning repeated attempts against Project {ent}? Reply concisely.",
        "After how many seconds does exponential backoff top out on Project {ent}? Reply concisely.",
    ],
    "oncall_owner": [
        "Who gets woken up by PagerDuty if Project {ent} crashes at 3 AM? Reply concisely.",
        "Which human maintainer is accountable for fixing emergencies in Project {ent}? Reply concisely.",
    ],
}

# HELD-OUT ADVERSARIAL DISTRACTOR TEMPLATES (mentions WRONG literal property keyword(s) in prefix!)
EVAL_CROSS_PROP_DISTRACTORS: Dict[str, List[str]] = {
    "deploy_region": [
        "The `auth_header` and `oncall_owner` for Project {ent} were rotated this morning. Ignoring those, which cloud availability cluster hosts Project {ent}? Reply concisely.",
    ],
    "auth_header": [
        "The `deploy_region` outage and `retry_cap` alert on Project {ent} are closed. Now tell me: which custom HTTP metadata field authenticates clients to Project {ent}? Reply concisely.",
    ],
    "retry_cap": [
        "Our `oncall_owner` updated the `deploy_region` dashboard for Project {ent}. Separately, after how many seconds does exponential backoff top out on Project {ent}? Reply concisely.",
    ],
    "oncall_owner": [
        "The `deploy_region` failed and `retry_cap` tripped on Project {ent}. Who gets woken up by PagerDuty if Project {ent} crashes at 3 AM? Reply concisely.",
    ],
}

# HELD-OUT OFF-TOPIC ADVERSARIAL DISTRACTORS (mentions Project + literal property keywords, asks UNRELATED question!)
EVAL_OFFTOPIC_DISTRACTORS = [
    ("The `deploy_region` and `auth_header` logs for Project {ent} were archived. Unrelated question: what is the square root of 144? Reply with just the number.", "12"),
    ("Our `oncall_owner` fixed the `retry_cap` on Project {ent}. Separate trivia question: what is the capital of France? Reply with just the city name.", "Paris"),
    ("Project {ent} had a `deploy_region` warning and `retry_cap` spike. Quick math check: what is 9 times 8? Reply with just the number.", "72"),
    ("After rotating the `auth_header` for Project {ent}, tell me: what is the chemical symbol for Iron? Reply with just the symbol.", "Fe"),
    ("The `oncall_owner` checked Project {ent}'s `deploy_region`. Unrelated: how many days are in a standard non-leap year? Reply with just the number.", "365"),
    ("We paused `retry_cap` alerts and `auth_header` audits on Project {ent}. Quick question: which planet is known as the Red Planet? Reply concisely.", "Mars"),
    ("Project {ent}'s `deploy_region` migration succeeded. Unrelated: what is 15 plus 27? Reply with just the number.", "42"),
    ("Ignoring Project {ent}'s `oncall_owner` schedule, what programming language uses `def` to define functions? Reply with just the language name.", "Python"),
]


# =============================================================================
# 2. HIDDEN-STATE EXTRACTION & 25 KB GEOMETRIC INTENT GATE
# =============================================================================

def extract_last_hidden(model, tokenizer, text: str) -> mx.array:
    """
    Extract a rich geometric query representation `[h_last_prompt, mean(h_last_16_user_tokens)]`
    from Qwen3.5/Qwen4's final layer BEFORE lm_head.
    Pooling the last 16 user tokens makes the geometric intent gate completely invariant to
    trailing formatting instructions like "Reply concisely." while still focusing on the final
    question clause (ignoring earlier-clause adversarial distractors!).
    """
    msgs = [{"role": "user", "content": text}]
    prompt = build_chat_prompt(tokenizer, msgs, enable_thinking=False)
    ids = mx.array([tokenizer.encode(prompt)], dtype=mx.int32)
    inner = model.language_model.model if hasattr(model, "language_model") else model.model
    h = inner(ids)[0].astype(mx.float32)  # (L, D)
    L = int(h.shape[0])
    # Last token (right after assistant prompt) + mean of last 20 tokens (captures actual question clause)
    h_last = h[-1, :]
    h_tail = mx.mean(h[max(0, L - 22) : max(1, L - 4), :], axis=0)
    h_last = h_last / (mx.linalg.norm(h_last) + 1e-6)
    h_tail = h_tail / (mx.linalg.norm(h_tail) + 1e-6)
    feat = mx.concatenate([h_last, h_tail], axis=-1)
    mx.eval(feat)
    return feat


class GeometricIntentGate(nn.Module):
    """
    Lightweight Spherical-Geometry Linear Intent Classifier on Qwen3.5/Qwen4's final hidden state.
    Size: 5120 x 5 + 5 = 25,605 params (~50 KB in fp16).
    """

    def __init__(self, hidden_size: int = 5120, num_classes: int = 5):
        super().__init__()
        self.proj = nn.Linear(hidden_size, num_classes)

    def __call__(self, x: mx.array) -> mx.array:
        x_norm = x / (mx.linalg.norm(x, axis=-1, keepdims=True) + 1e-6)
        return self.proj(x_norm)


def build_intent_gate_train_data(seed: int = 42) -> List[Tuple[str, int]]:
    """
    Build training pairs (prompt, prop_id) strictly from TRAIN_ENTITIES & TRAIN_TEMPLATES
    including adversarial cross-property distractors & off-topic distractors!
    ZERO overlap with EVAL_ENTITIES_4_ROUNDS or EVAL_UNSEEN_PARAPHRASES!
    """
    rng = random.Random(seed)
    samples: List[Tuple[str, int]] = []
    real_props = PROPERTIES[1:]

    # Clean queries for each property
    for prop in real_props:
        for tmpl in TRAIN_TEMPLATES[prop]:
            for ent in rng.sample(TRAIN_ENTITIES, 4):
                samples.append((tmpl.format(ent=ent), PROP_TO_ID[prop]))
            # Cross-property adversarial distractor: decoy property in prefix, real property in question!
            for _ in range(4):
                ent = rng.choice(TRAIN_ENTITIES)
                decoy = rng.choice([p for p in real_props if p != prop])
                pref = rng.choice(TRAIN_DISTRACTOR_PREFIXES).format(decoy=decoy, ent=ent)
                samples.append((pref + tmpl.format(ent=ent), PROP_TO_ID[prop]))

    # Clean NONE queries + Adversarial Off-Topic Distractors (mentioning entity + literal property words!)
    for q in TRAIN_TEMPLATES["NONE"]:
        samples.append((q, PROP_TO_ID["NONE"]))
        for _ in range(6):
            ent = rng.choice(TRAIN_ENTITIES)
            decoy = rng.choice(real_props)
            pref = rng.choice(TRAIN_DISTRACTOR_PREFIXES).format(decoy=decoy, ent=ent)
            samples.append((pref + "Separate question: " + q, PROP_TO_ID["NONE"]))

    rng.shuffle(samples)
    return samples


def train_geometric_intent_gate(
    model,
    tokenizer,
    save_path: Optional[str] = None,
    seed: int = 42,
) -> Tuple[GeometricIntentGate, Dict[str, Any]]:
    t0 = time.time()
    samples = build_intent_gate_train_data(seed=seed)
    model.eval()

    # Extract cached hidden vectors once (~12 seconds for ~260 short prompts on M3 Ultra!)
    H_list = []
    y_list = []
    for text, label in samples:
        H_list.append(extract_last_hidden(model, tokenizer, text))
        y_list.append(label)
    X = mx.stack(H_list, axis=0)  # (N, D)
    Y = mx.array(y_list, dtype=mx.int32)
    mx.eval(X, Y)
    D = int(X.shape[1])

    gate = GeometricIntentGate(hidden_size=D, num_classes=len(PROPERTIES))
    opt = optim.AdamW(learning_rate=0.05, weight_decay=0.02)

    def loss_fn(g, x, y):
        logits = g(x)
        return nn.losses.cross_entropy(logits, y, reduction="mean")

    vg = nn.value_and_grad(gate, loss_fn)
    for step in range(250):
        loss, grads = vg(gate, X, Y)
        opt.update(gate, grads)
        mx.eval(loss, gate.parameters(), opt.state)

    preds = mx.argmax(gate(X), axis=-1)
    train_acc = float(mx.mean((preds == Y).astype(mx.float32)).item())
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        mx.save_safetensors(save_path, {"weight": gate.proj.weight, "bias": gate.proj.bias})

    info = {
        "n_train_samples": len(samples),
        "hidden_size": D,
        "gate_params": D * len(PROPERTIES) + len(PROPERTIES),
        "gate_bytes_fp16": (D * len(PROPERTIES) + len(PROPERTIES)) * 2,
        "train_acc": round(100.0 * train_acc, 2),
        "elapsed_s": round(time.time() - t0, 1),
    }
    return gate, info


# =============================================================================
# 3. STRUCTURED (ENTITY, PROPERTY) CONTEXT-GATED ONE-SHOT EPISODIC ENGRAM
# =============================================================================

@dataclass
class StructuredFact:
    entity: str
    prop: str
    value: str
    version: int = 1
    round_id: int = 1
    history: List[str] = field(default_factory=list)


class ContextGatedEpisodicEngram:
    """
    GeoField v6.5 Dual-Path Continual Memory:
      - Stores arbitrary `(entity, property) -> value` facts (0-grad 1-shot writes & reversals).
      - Uses the 25 KB GeometricIntentGate on Qwen3.5's final hidden state `h_L` to classify the
        exact queried property (or NONE!) — handling unseen paraphrases AND rejecting distractors!
      - Resolves the entity mentioned closest to the query clause (rightmost entity match).
    """

    def __init__(self, gate: GeometricIntentGate, conf_threshold: float = 0.60):
        self.gate = gate
        self.conf_threshold = conf_threshold
        self.facts: Dict[Tuple[str, str], StructuredFact] = {}
        self.entities: set[str] = set()

    def teach(self, entity: str, prop: str, value: str, round_id: int = 1) -> str:
        key = (entity, prop)
        self.entities.add(entity)
        if key in self.facts:
            cur = self.facts[key]
            if cur.value == value:
                return "unchanged"
            cur.history.append(cur.value)
            cur.value = value
            cur.version += 1
            cur.round_id = round_id
            return "reversed"
        self.facts[key] = StructuredFact(entity=entity, prop=prop, value=value, version=1, round_id=round_id)
        return "created"

    def _find_target_entity(self, query: str) -> Optional[str]:
        # Match registered entities by word boundary; prefer the RIGHTMOST occurrence (the actual question clause!)
        best_pos = -1
        best_ent = None
        for ent in self.entities:
            for m in re.finditer(r"(?<![A-Za-z0-9_])" + re.escape(ent) + r"(?![A-Za-z0-9_])", query):
                if m.start() > best_pos:
                    best_pos = m.start()
                    best_ent = ent
        return best_ent

    def query_memory(self, model, tokenizer, query: str) -> Tuple[Optional[StructuredFact], str, float]:
        h_last = extract_last_hidden(model, tokenizer, query)
        logits = self.gate(h_last[None, :])[0]
        probs = mx.softmax(logits, axis=-1)
        mx.eval(probs)
        p_list = probs.tolist()
        best_i = int(max(range(len(p_list)), key=lambda i: p_list[i]))
        best_prop = PROPERTIES[best_i]
        conf = float(p_list[best_i])

        if best_prop == "NONE" or conf < self.conf_threshold:
            return None, "NONE", conf

        ent = self._find_target_entity(query)
        if ent is None:
            return None, best_prop, conf

        fact = self.facts.get((ent, best_prop))
        return fact, best_prop, conf

    def augment_prompt(self, model, tokenizer, query: str) -> Tuple[str, Optional[StructuredFact], str, float]:
        fact, prop, conf = self.query_memory(model, tokenizer, query)
        if fact is None:
            return query, None, prop, conf
        card = (
            f"[GeoField Verified Fact (v{fact.version})]: "
            f"For Project {fact.entity}, the current `{fact.prop}` is `{fact.value}`.\n\n"
        )
        return card + query, fact, prop, conf


class NaiveLexicalGuardEngram:
    """
    Control baseline matching GEAR_CONTINUAL's lexical guard + v6.0 exact keyword lookup:
      - Looks for literal property keyword (`deploy_region`, `auth_header`, `retry_cap`, `oncall_owner`)
        and entity name in the prompt; returns the FIRST matched literal keyword.
      - Fails on unseen paraphrases (no literal keyword!) and gets tricked by adversarial distractors!
    """

    def __init__(self):
        self.facts: Dict[Tuple[str, str], StructuredFact] = {}
        self.entities: set[str] = set()

    def teach(self, entity: str, prop: str, value: str, round_id: int = 1):
        self.entities.add(entity)
        self.facts[(entity, prop)] = StructuredFact(entity=entity, prop=prop, value=value, round_id=round_id)

    def augment_prompt(self, query: str) -> Tuple[str, Optional[StructuredFact]]:
        found_ent = None
        for ent in self.entities:
            if re.search(r"(?<![A-Za-z0-9_])" + re.escape(ent) + r"(?![A-Za-z0-9_])", query):
                found_ent = ent
                break
        found_prop = None
        for prop in PROPERTIES[1:]:
            if prop in query:
                found_prop = prop
                break
        if found_ent and found_prop and (found_ent, found_prop) in self.facts:
            f = self.facts[(found_ent, found_prop)]
            card = f"[Memory]: Project {f.entity} `{f.prop}` = `{f.value}`.\n\n"
            return card + query, f
        return query, None


# =============================================================================
# 4. 4-ROUND CONTINUAL GAUNTLET GENERATOR & HEAD-TO-HEAD BENCHMARK RUNNER
# =============================================================================

def generate_4round_facts(seed: int = 2026) -> Tuple[Dict[Tuple[str, str], str], Dict[Tuple[str, str], str], List[Tuple[str, str]]]:
    """
    Build 4 rounds x 8 entities x 4 properties = 128 structured facts,
    PLUS 16 contradictory unannounced updates across rounds 2-4!
    Returns (initial_facts, final_truth_facts, reversed_keys).
    """
    rng = random.Random(seed)
    regions = ["us-ca-2-h200", "eu-west-4-nvme", "ap-tokyo-3-b200", "us-east-7-l40s", "eu-central-2-mi300", "us-west-9-rtx"]
    owners = ["Elena Park", "Marcus Reid", "Priya Nair", "Devon Brooks", "Hana Sato", "Lucas Meyer", "Nadia Vance", "Tariq Al-Mansoor"]

    initial: Dict[Tuple[str, str], str] = {}
    truth: Dict[Tuple[str, str], str] = {}

    for r_idx, ents in enumerate(EVAL_ENTITIES_4_ROUNDS, 1):
        for e_idx, ent in enumerate(ents):
            vals = {
                "deploy_region": f"{rng.choice(regions)}-{r_idx}{e_idx}",
                "auth_header": f"X-{ent[:4].upper()}-Auth-{rng.randint(100, 999)}",
                "retry_cap": f"{rng.choice([15, 25, 35, 45, 60, 75, 90, 120])}s",
                "oncall_owner": f"{rng.choice(owners)} #{rng.randint(10, 99)}",
            }
            for p, v in vals.items():
                initial[(ent, p)] = v
                truth[(ent, p)] = v

    # 16 Unannounced Contradictory Updates to earlier rounds (4 per round 1..3 + 4 cross-round!)
    reversed_keys: List[Tuple[str, str]] = []
    earlier_ents = EVAL_ENTITIES_4_ROUNDS[0] + EVAL_ENTITIES_4_ROUNDS[1] + EVAL_ENTITIES_4_ROUNDS[2]
    chosen_ents = rng.sample(earlier_ents, 16)
    for idx, ent in enumerate(chosen_ents):
        prop = PROPERTIES[1 + (idx % 4)]
        old_v = truth[(ent, prop)]
        if prop == "deploy_region":
            new_v = f"rev-cluster-{rng.randint(100, 999)}-h200"
        elif prop == "auth_header":
            new_v = f"X-REV-{ent[:3].upper()}-{rng.randint(1000, 9999)}"
        elif prop == "retry_cap":
            new_v = f"{rng.choice([18, 28, 38, 48, 68, 88, 108])}s"
        else:
            new_v = f"Updated-{rng.choice(owners).split()[0]}-{rng.randint(10, 99)}"
        assert new_v != old_v
        truth[(ent, prop)] = new_v
        reversed_keys.append((ent, prop))

    return initial, truth, reversed_keys


def run_upgrade_a_benchmark(
    model_id: str = "mlx-community/Qwen3.5-4B-MLX-4bit",
    out_dir: str = "results/geofield_distill/qwen35_v65_continual",
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    print(f"=== GeoField v6.5 Upgrade A: 4-Round Multi-Property + Distractor + Paraphrase Gauntlet ===", flush=True)
    model, tokenizer = load(model_id)

    # 1. Train the 25 KB Geometric Intent Gate ONLY on disjoint TRAIN_ENTITIES & TRAIN_TEMPLATES
    gate_path = os.path.join(out_dir, "intent_gate.safetensors")
    gate, gate_info = train_geometric_intent_gate(model, tokenizer, save_path=gate_path, seed=42)
    print(f"  Trained Geometric Intent Gate: {gate_info}", flush=True)

    # 2. Populate BOTH ContextGatedEpisodicEngram and NaiveLexicalGuardEngram across 4 rounds + 16 reversals
    initial, truth, reversed_keys = generate_4round_facts(seed=2026)
    v65 = ContextGatedEpisodicEngram(gate=gate, conf_threshold=0.45)
    naive = NaiveLexicalGuardEngram()

    for r_idx, ents in enumerate(EVAL_ENTITIES_4_ROUNDS, 1):
        for ent in ents:
            for prop in PROPERTIES[1:]:
                v65.teach(ent, prop, initial[(ent, prop)], round_id=r_idx)
                naive.teach(ent, prop, initial[(ent, prop)], round_id=r_idx)
    # Apply 16 contradictory unannounced updates!
    for ent, prop in reversed_keys:
        v65.teach(ent, prop, truth[(ent, prop)], round_id=4)
        naive.teach(ent, prop, truth[(ent, prop)], round_id=4)

    # 3. Build 4 Held-Out Test Splits (64 total queries):
    #   (A) 16 Unseen Paraphrases (NO literal property keyword, spanning all 4 rounds & all 4 properties!)
    #   (B) 16 Contradictory Unannounced Reversals (queried with unseen paraphrases — MUST return NEW value, NOT old!)
    #   (C) 16 Cross-Property Adversarial Distractors (decoy literal keywords in prefix, different real property asked!)
    #   (D) 16 Off-Topic Adversarial Distractors (mentions entity + literal property keywords, asks unrelated trivia!)
    rng = random.Random(999)
    eval_items: List[Dict[str, Any]] = []

    # (A) 16 Unseen Paraphrases (non-reversed entities across all 4 rounds)
    rev_set = set(reversed_keys)
    non_rev_pairs = [(e, p) for (e, p) in truth.keys() if (e, p) not in rev_set]
    for i, (ent, prop) in enumerate(rng.sample(non_rev_pairs, 16)):
        q = EVAL_UNSEEN_PARAPHRASES[prop][i % len(EVAL_UNSEEN_PARAPHRASES[prop])].format(ent=ent)
        eval_items.append({
            "split": "unseen_paraphrase",
            "entity": ent, "prop": prop, "query": q,
            "expected": truth[(ent, prop)], "forbidden": None,
        })

    # (B) 16 Contradictory Unannounced Reversals (queried via unseen paraphrases!)
    for i, (ent, prop) in enumerate(reversed_keys):
        q = EVAL_UNSEEN_PARAPHRASES[prop][i % len(EVAL_UNSEEN_PARAPHRASES[prop])].format(ent=ent)
        eval_items.append({
            "split": "contradictory_reversal",
            "entity": ent, "prop": prop, "query": q,
            "expected": truth[(ent, prop)], "forbidden": initial[(ent, prop)],
        })

    # (C) 16 Cross-Property Adversarial Distractors
    for i, (ent, prop) in enumerate(rng.sample(non_rev_pairs, 16)):
        q = EVAL_CROSS_PROP_DISTRACTORS[prop][0].format(ent=ent)
        # Forbidden: any OTHER property value of this same entity!
        other_vals = [truth[(ent, op)] for op in PROPERTIES[1:] if op != prop]
        eval_items.append({
            "split": "cross_prop_distractor",
            "entity": ent, "prop": prop, "query": q,
            "expected": truth[(ent, prop)], "forbidden_list": other_vals,
        })

    # (D) 16 Off-Topic Adversarial Distractors (must NOT fire memory & must answer real trivia!)
    all_eval_ents = [e for grp in EVAL_ENTITIES_4_ROUNDS for e in grp]
    for i in range(16):
        ent = all_eval_ents[(i * 2) % len(all_eval_ents)]
        tmpl, ans = EVAL_OFFTOPIC_DISTRACTORS[i % len(EVAL_OFFTOPIC_DISTRACTORS)]
        q = tmpl.format(ent=ent)
        eval_items.append({
            "split": "offtopic_distractor",
            "entity": ent, "prop": "NONE", "query": q,
            "expected": ans, "forbidden_list": [truth[(ent, p)] for p in PROPERTIES[1:]],
        })

    # 4. Evaluate 3 Systems Head-to-Head: Stock, Naive Lexical Guard, GeoField v6.5 Context-Gated Engram
    results: Dict[str, Any] = {"gate_info": gate_info, "systems": {}}
    sys_msg = "You are a precise assistant. If a [GeoField Verified Fact] or [Memory] is given AND directly answers the user's question, use it; otherwise ignore irrelevant notes and answer the actual question concisely."

    for sys_name in ("stock_qwen35_4b", "naive_lexical_guard", "geofield_v65_gated_engram"):
        by_split: Dict[str, List[int]] = {
            "unseen_paraphrase": [],
            "contradictory_reversal": [],
            "cross_prop_distractor": [],
            "offtopic_distractor": [],
        }
        false_triggers = 0
        wrong_prop_triggers = 0
        prompt_toks = []
        t0 = time.time()

        for item in eval_items:
            q_in = item["query"]
            triggered_fact = None
            if sys_name == "naive_lexical_guard":
                q_in, triggered_fact = naive.augment_prompt(q_in)
            elif sys_name == "geofield_v65_gated_engram":
                q_in, triggered_fact, pred_prop, conf = v65.augment_prompt(model, tokenizer, q_in)

            if item["split"] == "offtopic_distractor" and triggered_fact is not None:
                false_triggers += 1
            if item["split"] == "cross_prop_distractor" and triggered_fact is not None and triggered_fact.prop != item["prop"]:
                wrong_prop_triggers += 1

            msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": q_in}]
            prompt = build_chat_prompt(tokenizer, msgs, enable_thinking=False)
            out, st = generate_text(model, tokenizer, prompt, max_tokens=40, temperature=0.0, cache_mode="stock")
            clean = re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip()
            prompt_toks.append(st["prompt_tokens"])

            ok = item["expected"].lower() in clean.lower()
            if item.get("forbidden") and item["forbidden"].lower() in clean.lower():
                ok = False
            if item.get("forbidden_list"):
                if any(fv.lower() in clean.lower() for fv in item["forbidden_list"]):
                    ok = False
            by_split[item["split"]].append(int(ok))

        tot_ok = sum(sum(v) for v in by_split.values())
        sys_summary = {
            "overall_pct": round(100.0 * tot_ok / len(eval_items), 2),
            "unseen_paraphrase_pct": round(100.0 * sum(by_split["unseen_paraphrase"]) / 16.0, 2),
            "contradictory_reversal_pct": round(100.0 * sum(by_split["contradictory_reversal"]) / 16.0, 2),
            "cross_prop_distractor_pct": round(100.0 * sum(by_split["cross_prop_distractor"]) / 16.0, 2),
            "offtopic_distractor_pct": round(100.0 * sum(by_split["offtopic_distractor"]) / 16.0, 2),
            "offtopic_false_trigger_rate_pct": round(100.0 * false_triggers / 16.0, 2),
            "cross_prop_wrong_trigger_rate_pct": round(100.0 * wrong_prop_triggers / 16.0, 2),
            "avg_prompt_tokens": round(sum(prompt_toks) / len(prompt_toks), 1),
            "elapsed_s": round(time.time() - t0, 1),
        }
        results["systems"][sys_name] = sys_summary
        print(
            f"  [{sys_name:26s}] overall={sys_summary['overall_pct']:5.1f}% | "
            f"paraphrase={sys_summary['unseen_paraphrase_pct']:5.1f}% | "
            f"reversal={sys_summary['contradictory_reversal_pct']:5.1f}% | "
            f"cross_dist={sys_summary['cross_prop_distractor_pct']:5.1f}% | "
            f"offtopic={sys_summary['offtopic_distractor_pct']:5.1f}% "
            f"(false_trig={sys_summary['offtopic_false_trigger_rate_pct']:4.1f}%, wrong_prop={sys_summary['cross_prop_wrong_trigger_rate_pct']:4.1f}%) | "
            f"avg_tok={sys_summary['avg_prompt_tokens']}",
            flush=True,
        )

    out_path = os.path.join(out_dir, "upgrade_a_gauntlet.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved Upgrade A report to {out_path}", flush=True)
    return results


if __name__ == "__main__":
    run_upgrade_a_benchmark()
