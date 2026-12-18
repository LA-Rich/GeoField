"""
Framework-agnostic pure-Python datasets & builders for GeoField v6.5 Continual Learning
(works identically on Apple MLX and Linux PyTorch CUDA H200 — zero MLX/Torch imports!).
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Tuple

PROPERTIES = ["NONE", "deploy_region", "auth_header", "retry_cap", "oncall_owner"]
PROP_TO_ID = {p: i for i, p in enumerate(PROPERTIES)}

TRAIN_ENTITIES = [
    "Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Theta", "Kappa",
    "Lambda", "Sigma", "Omega", "Tau", "Mercury", "Venus", "Mars", "Saturn",
]

EVAL_ENTITIES_4_ROUNDS = [
    ["Orion", "Vesper", "Cobalt", "Zephyr", "Aether", "Solstice", "Nimbus", "Kestrel"],
    ["Boreal", "Cygnus", "Draco", "Fenrir", "Halcyon", "Icarus", "Juniper", "Lyra"],
    ["Mantis", "Nautilus", "Onyx", "Polaris", "Quasar", "Rigel", "Sable", "Talon"],
    ["Umbra", "Valkyrie", "Warden", "Xenon", "Yarrow", "Zenith", "Astrolabe", "Bastion"],
]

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

TRAIN_DISTRACTOR_PREFIXES = [
    "Note that the old {decoy} check for Project {ent} logged a warning yesterday. ",
    "We already verified the {decoy} configuration on Project {ent}. ",
    "Ignore the stale {decoy} alert from Project {ent} last night. ",
    "Earlier someone asked about {decoy} for Project {ent}, which is resolved. ",
    "After reviewing the {decoy} ticket for Project {ent}: ",
]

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

SECRET_CODES = ["EMERALD", "COBALT", "CRIMSON", "AMBER", "SILVER", "VIOLET", "OBSIDIAN", "IVORY"]

ROUND_MODULES = [
    ["nexus_auth", "pulse_sync", "drift_gate", "flux_ring", "vault_idx", "prism_log", "spark_bus", "orbit_mux"],
    ["quill_map", "ridge_key", "shore_net", "torch_vec", "umbra_tag", "verge_pod", "wisp_hub", "zephyr_io"],
    ["anvil_rpc", "brine_ctl", "crest_mem", "dune_pipe", "flint_job", "glint_row", "heath_bin", "inlet_cfg"],
    ["knoll_api", "larch_dev", "marsh_opt", "notch_reg", "ochre_sys", "plume_var", "quell_buf", "reign_ops"],
]

TRAIN_PHRASINGS = [
    "In our internal routing table, the assigned color code for module `{m}` is",
    "What is the verified color code for `{m}`? Answer with one word:",
    "Module `{m}` maps to which exact color code? One word:",
    "Look up the internal color code bound to `{m}`:",
    "For deployment verification, the color code of `{m}` is",
    "State the single-word color code assigned to `{m}`:",
]

EVAL_UNSEEN_PHRASINGS = [
    "Report the registered secret color code associated with `{m}`. Reply with only the code word.",
    "Which single color code is stored for `{m}` in the registry? Reply with only the code word.",
]


def build_intent_gate_train_data(seed: int = 42) -> List[Tuple[str, int]]:
    rng = random.Random(seed)
    samples: List[Tuple[str, int]] = []
    real_props = PROPERTIES[1:]
    for prop in real_props:
        for tmpl in TRAIN_TEMPLATES[prop]:
            for ent in rng.sample(TRAIN_ENTITIES, 4):
                samples.append((tmpl.format(ent=ent), PROP_TO_ID[prop]))
            for _ in range(4):
                ent = rng.choice(TRAIN_ENTITIES)
                decoy = rng.choice([p for p in real_props if p != prop])
                pref = rng.choice(TRAIN_DISTRACTOR_PREFIXES).format(decoy=decoy, ent=ent)
                samples.append((pref + tmpl.format(ent=ent), PROP_TO_ID[prop]))
    for q in TRAIN_TEMPLATES["NONE"]:
        samples.append((q, PROP_TO_ID["NONE"]))
        for _ in range(6):
            ent = rng.choice(TRAIN_ENTITIES)
            decoy = rng.choice(real_props)
            pref = rng.choice(TRAIN_DISTRACTOR_PREFIXES).format(decoy=decoy, ent=ent)
            samples.append((pref + "Separate question: " + q, PROP_TO_ID["NONE"]))
    rng.shuffle(samples)
    return samples


def generate_4round_facts(seed: int = 2026) -> Tuple[Dict[Tuple[str, str], str], Dict[Tuple[str, str], str], List[Tuple[str, str]]]:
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


def build_4round_bindings(seed: int = 2026) -> List[List[Dict[str, Any]]]:
    rng = random.Random(seed)
    rounds = []
    for r_idx, mods in enumerate(ROUND_MODULES, 1):
        codes = list(SECRET_CODES)
        rng.shuffle(codes)
        grp = []
        for m, c in zip(mods, codes):
            grp.append({
                "round": r_idx,
                "module": m,
                "code": c,
                "train_prompts": [p.format(m=m) for p in TRAIN_PHRASINGS],
                "eval_prompts": [p.format(m=m) for p in EVAL_UNSEEN_PHRASINGS],
            })
        rounds.append(grp)
    return rounds
