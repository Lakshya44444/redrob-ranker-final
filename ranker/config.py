"""
Central configuration for the Redrob Senior-AI-Engineer ranker.

Everything that encodes *our reading of the JD* lives here so the scoring code
stays generic and the assumptions are auditable in one place. If a reviewer
disagrees with a weight or a taxonomy entry, this is the only file they need to
read to understand what we optimised for.

JD in one line: Series-A "Senior AI Engineer, founding team" who has shipped
production retrieval / ranking / recommendation systems at *product* companies,
5-9 yrs, strong Python + eval rigor, in/near Pune-Noida-Hyderabad-Mumbai-Delhi,
and is actually reachable on the platform.
"""

# ---------------------------------------------------------------------------
# JD query text — embedded once and compared against each candidate.
# This is intentionally written as "what the JD *means*", not the raw JD, so
# the dense retrieval rewards plain-language evidence of the real work.
# ---------------------------------------------------------------------------
JD_QUERY_TEXT = (
    "Senior AI / Machine Learning Engineer for the founding team of a product "
    "company. Owns the intelligence layer: search, ranking, retrieval and "
    "recommendation systems that decide what users see. Has shipped end-to-end "
    "ranking, search or recommendation systems to real users at meaningful "
    "scale. Production experience with embeddings-based retrieval "
    "(sentence-transformers, BGE, E5, OpenAI embeddings) and vector / hybrid "
    "search infrastructure (FAISS, Pinecone, Weaviate, Qdrant, Milvus, "
    "OpenSearch, Elasticsearch, BM25). Strong Python engineering. Designs "
    "rigorous evaluation for ranking systems: NDCG, MRR, MAP, offline-to-online "
    "correlation, A/B testing. Understands retrieval and ranking from before the "
    "LLM hype. Scrappy product engineer who ships fast, writes production code, "
    "and reasons about latency-quality trade-offs. Some LLM fine-tuning "
    "(LoRA, QLoRA, PEFT) and learning-to-rank is a plus. Applied ML at a product "
    "company, not pure research and not a pure services / consulting career."
)

# ---------------------------------------------------------------------------
# Component weights for the additive base fit score (before multipliers).
# Sum to 1.0 so the base score stays in [0, 1] and stays interpretable.
# ---------------------------------------------------------------------------
WEIGHTS = {
    "semantic": 0.26,   # dense JD <-> career-history similarity
    "role": 0.24,       # title / role trajectory (anti keyword-stuffer)
    "career": 0.22,     # plain-language evidence of real IR/ML/ranking work
    "experience": 0.10, # 5-9 yr band fit
    "skill": 0.10,      # *genuine* skill signal (endorsement + duration + assessment)
    "location": 0.05,   # geography / relocation
    "education": 0.03,  # minor: tier + field
}

# ---------------------------------------------------------------------------
# Role taxonomy. Matched against current_title + every career-history title.
# These are the single strongest defence against the keyword-stuffer trap:
# an "HR Manager" with 9 AI skills scores low here no matter the skill list.
# Keys are matched as case-insensitive substrings on normalised titles.
# ---------------------------------------------------------------------------
ROLE_SCORES = {
    # --- core target roles --------------------------------------------------
    "machine learning engineer": 1.00,
    "ml engineer": 1.00,
    "ai engineer": 0.97,
    "applied scientist": 0.95,
    "applied ml": 0.95,
    "research engineer": 0.90,        # engineer, not researcher
    "recommendation": 0.96,           # "Recommendation Systems Engineer"
    "search engineer": 0.94,
    "ranking": 0.94,
    "relevance engineer": 0.94,
    "nlp engineer": 0.92,
    "ml scientist": 0.90,
    "machine learning scientist": 0.90,
    # --- adjacent / transitional (genuine path into the role) ---------------
    "data scientist": 0.74,
    "data engineer": 0.66,
    "software engineer": 0.62,
    "backend engineer": 0.58,
    "full stack": 0.46,
    "platform engineer": 0.50,
    "data science": 0.70,
    # --- weak-but-technical -------------------------------------------------
    "developer": 0.40,
    "devops": 0.34,
    "cloud engineer": 0.34,
    "frontend engineer": 0.22,
    "mobile developer": 0.20,
    "qa engineer": 0.18,
    # --- explicitly off-target (keyword-stuffer territory) ------------------
    "data analyst": 0.30,
    "business analyst": 0.12,
    "product manager": 0.16,
    "project manager": 0.08,
    "program manager": 0.08,
    "operations manager": 0.05,
    "marketing": 0.04,
    "sales": 0.03,
    "hr manager": 0.03,
    "human resources": 0.03,
    "recruiter": 0.05,
    "accountant": 0.02,
    "finance": 0.04,
    "customer support": 0.03,
    "content writer": 0.03,
    "graphic designer": 0.03,
    "ux designer": 0.10,
    "civil engineer": 0.03,
    "mechanical engineer": 0.03,
    "electrical engineer": 0.05,
}
ROLE_DEFAULT = 0.30  # unknown technical-ish title

# ---------------------------------------------------------------------------
# Career-evidence vocabulary. Scanned over career-history *descriptions* and
# summary — this is how we surface "plain-language Tier 5s" who built the real
# thing without buzzwords, and how we reward production deployment.
# ---------------------------------------------------------------------------
EVIDENCE_STRONG = [
    "recommendation system", "recommender", "ranking system", "learning to rank",
    "search ranking", "relevance", "retrieval", "semantic search", "vector search",
    "embedding", "embeddings", "nearest neighbor", "ann index", "hybrid search",
    "candidate ranking", "personalization", "personalisation", "matching system",
    "information retrieval",
]
EVIDENCE_MED = [
    "machine learning", "deep learning", "nlp", "natural language",
    "transformer", "fine-tun", "llm", "language model", "feature engineering",
    "model training", "inference", "a/b test", "ab test", "ndcg", "mrr",
    "precision", "recall", "offline evaluation", "production model", "ml pipeline",
    "feature store", "model serving",
]
EVIDENCE_INFRA = [
    "faiss", "pinecone", "weaviate", "qdrant", "milvus", "opensearch",
    "elasticsearch", "bm25", "sentence-transformer", "bge", "e5", "pytorch",
    "tensorflow", "hugging face", "huggingface",
]
EVIDENCE_DEPLOY = [
    "deployed", "in production", "to production", "real users", "at scale",
    "serving", "low latency", "throughput", "shipped",
]

# ---------------------------------------------------------------------------
# Skills that actually matter for THIS role. Used to score skill *genuineness*
# (weighted by endorsements + duration + assessment), never raw count.
# ---------------------------------------------------------------------------
RELEVANT_SKILLS = {
    # retrieval / vector
    "faiss", "pinecone", "weaviate", "qdrant", "milvus", "opensearch",
    "elasticsearch", "embeddings", "vector search", "semantic search",
    "recommendation systems", "information retrieval", "haystack",
    # ml / nlp
    "machine learning", "deep learning", "nlp", "pytorch", "tensorflow",
    "hugging face transformers", "transformers", "fine-tuning llms", "llm",
    "langchain", "peft", "lora", "rag", "mlflow", "kubeflow", "weights & biases",
    "feature engineering", "data science", "ranking",
    # core engineering
    "python", "spark", "airflow", "sql", "data pipelines", "etl",
}
# "Buzz" AI skills that are cheap to list and therefore the favourite padding of
# keyword-stuffers. Used by the explicit keyword-stuffer index: many of these on
# the skills list + NO corroborating career evidence + a non-ML title = stuffing.
AI_BUZZ_SKILLS = {
    "machine learning", "deep learning", "nlp", "pytorch", "tensorflow",
    "fine-tuning llms", "llm", "langchain", "hugging face transformers",
    "transformers", "embeddings", "vector search", "semantic search",
    "recommendation systems", "rag", "peft", "lora", "faiss", "pinecone",
    "weaviate", "qdrant", "milvus", "kubeflow", "mlflow", "feature engineering",
    "data science", "image classification", "object detection", "gans", "cnn",
    "yolo", "opencv", "speech recognition",
}

# Skills used as the relevance set when judging the Redrob skill_assessment_scores
SKILL_ASSESSMENT_RELEVANT = {
    "python", "machine learning", "deep learning", "nlp", "pytorch",
    "tensorflow", "information retrieval", "recommendation systems", "sql",
    "data science", "embeddings",
}

# ---------------------------------------------------------------------------
# Experience band. JD: "5-9 years" but explicitly a guide, ideal 6-8.
# ---------------------------------------------------------------------------
EXP_IDEAL_LOW = 6.0
EXP_IDEAL_HIGH = 8.0
EXP_OK_LOW = 5.0
EXP_OK_HIGH = 9.0

# ---------------------------------------------------------------------------
# Location. JD: Pune/Noida preferred; Hyderabad/Mumbai/Delhi-NCR/Bangalore
# welcome; rest of India fine if willing to relocate; outside India case-by-case
# and no visa sponsorship.
# ---------------------------------------------------------------------------
LOCATION_PRIMARY = {"pune", "noida", "delhi", "new delhi", "gurgaon", "gurugram",
                    "ghaziabad", "faridabad", "ncr"}
LOCATION_WELCOME = {"hyderabad", "mumbai", "bangalore", "bengaluru", "navi mumbai"}
INDIA_TOKENS = {"india"}

# ---------------------------------------------------------------------------
# Consulting / services firms — JD: pure-services-only careers are a soft
# disqualifier (fine if they also have product-company experience).
# ---------------------------------------------------------------------------
CONSULTING_FIRMS = {
    "tcs", "tata consultancy", "infosys", "wipro", "accenture", "cognizant",
    "capgemini", "hcl", "tech mahindra", "mindtree", "ltimindtree", "mphasis",
    "deloitte", "ibm", "dxc", "hexaware", "birlasoft", "l&t infotech",
    "larsen", "persistent systems",
}

# ---------------------------------------------------------------------------
# Off-domain expertise (CV / speech / robotics) the JD does NOT want unless
# there is NLP / IR exposure. Detected in titles + descriptions.
# ---------------------------------------------------------------------------
OFFDOMAIN_TOKENS = [
    "computer vision", "image classification", "object detection", "opencv",
    "yolo", "speech recognition", "robotics", "autonomous", "lidar", "slam",
]
NLP_IR_TOKENS = [
    "nlp", "natural language", "text", "retrieval", "search", "ranking",
    "recommendation", "language model", "transformer", "embedding",
]

# ---------------------------------------------------------------------------
# Behavioral multiplier bounds. A genuinely-strong profile can be lifted a
# little, an unreachable one is pushed well down, but behaviour never fully
# overrides fit (floor > 0).
# ---------------------------------------------------------------------------
BEHAVIOR_FLOOR = 0.55
BEHAVIOR_CEIL = 1.10

# Honeypots / impossible profiles are forced to the bottom.
HONEYPOT_SCORE = 1e-6

# Number of candidates to output.
TOP_N = 100

# Decimal places for the written `score` column. Higher precision preserves the
# model's fine-grained ordering at the top (where NDCG@10 is decided) instead of
# collapsing near-ties into an arbitrary candidate_id tie-break. The validator
# only enforces non-increasing scores + id-ascending on *exactly-equal* scores,
# both of which still hold at any precision (rounding is monotonic).
OUTPUT_PRECISION = 6

# ---------------------------------------------------------------------------
# JD requirement facets. Instead of a single JD vector, we decompose the role
# into the distinct things it asks for and score each candidate per facet. This
# is interpretable ("matches retrieval + eval, gap on LLM-finetune") and mirrors
# how a great recruiter reads a JD — requirement by requirement.
# ---------------------------------------------------------------------------
FACETS = {
    "retrieval": "production embeddings-based retrieval and semantic search "
                 "deployed to real users, handling index refresh and "
                 "retrieval-quality regression",
    "vector_search": "vector database and hybrid search infrastructure such as "
                     "FAISS, Pinecone, Weaviate, Qdrant, OpenSearch, "
                     "Elasticsearch or BM25",
    "ranking_recsys": "designed and shipped ranking, search or recommendation "
                      "systems end to end at meaningful scale",
    "eval_rigor": "evaluation frameworks for ranking systems: NDCG, MRR, MAP, "
                  "offline-to-online correlation and A/B testing",
    "product_ml": "applied machine learning at a product company shipping to "
                  "real users, not a pure services, consulting or research role",
    "llm_ltr": "LLM fine-tuning with LoRA, QLoRA or PEFT and learning-to-rank "
               "models",
}
FACET_ORDER = ["retrieval", "vector_search", "ranking_recsys", "eval_rigor",
               "product_ml", "llm_ltr"]
# a candidate "covers" a facet when its normalised facet similarity clears this
FACET_COVER_THRESHOLD = 0.55
FACET_LABELS = {
    "retrieval": "retrieval", "vector_search": "vector-search",
    "ranking_recsys": "ranking/recsys", "eval_rigor": "eval-rigor",
    "product_ml": "product-ML", "llm_ltr": "LLM/LTR",
}

# Two-stage retrieve-then-rerank.
#   SHORTLIST_K: how many top hybrid-scored candidates get cross-encoded.
#   CE_BLEND:    weight of the cross-encoder vs the bi-encoder inside the
#                semantic component for shortlisted candidates.
SHORTLIST_K = 1500
CE_BLEND = 0.5

# Reference "today" for recency math (dataset is synthetic, mid-2026).
REFERENCE_DATE = "2026-06-16"
