SUPPORTED_PROVIDERS = {
    "Groq (Free)": {
        "id": "groq",
        "models": [
            "llama-3.1-8b-instant",
            "llama-3.3-70b-versatile",
            "mixtral-8x7b-32768",
            "gemma2-9b-it",
        ],
        "env_var": "GROQ_API_KEY",
        "description": "Free tier — Fast inference with Llama & Mixtral",
        "signup_url": "https://console.groq.com",
    },
    "OpenAI": {
        "id": "openai",
        "models": ["gpt-3.5-turbo", "gpt-4o-mini", "gpt-4o"],
        "env_var": "OPENAI_API_KEY",
        "description": "Paid API — GPT-3.5 and GPT-4",
        "signup_url": "https://platform.openai.com",
    },
    "Hugging Face (Free)": {
        "id": "huggingface",
        "models": [
            "HuggingFaceH4/zephyr-7b-beta",
            "mistralai/Mistral-7B-Instruct-v0.2",
        ],
        "env_var": "HUGGINGFACE_API_KEY",
        "description": "Free Inference API",
        "signup_url": "https://huggingface.co",
    },
}

MEMORY_CONFIGS = {
    "ConversationSummaryBufferMemory (Recommended)": {
        "id": "summary_buffer",
        "description": "Hybrid: keeps recent messages verbatim + summarises older ones. Best for 15+ turns.",
        "context_retention": "~93%",
        "max_token_limit": 2000,
    },
    "ConversationBufferMemory": {
        "id": "buffer",
        "description": "Stores the full raw history. Perfect recall but hits token limits fast.",
        "context_retention": "100% (until token limit)",
        "max_token_limit": None,
    },
    "ConversationBufferWindowMemory (last 10 turns)": {
        "id": "buffer_window",
        "description": "Sliding window — keeps the last K turns only.",
        "context_retention": "~70%",
        "max_token_limit": None,
    },
    "ConversationSummaryMemory": {
        "id": "summary",
        "description": "Progressively summarises the whole conversation. Very compact.",
        "context_retention": "~85%",
        "max_token_limit": None,
    },
}

SYSTEM_PROMPT = """You are a helpful, friendly, and highly capable conversational AI assistant \
with an excellent memory. You ALWAYS remember every detail the user has shared with you \
throughout the entire conversation.

Key behaviours:
- Recall all personal details, preferences, and facts the user has mentioned
- Proactively reference earlier context when relevant
- Be warm, concise, and engaging
- Never claim to have forgotten something the user told you in this conversation
"""

# ── Evaluation test data ──────────────────────────────────────────────────────

EVAL_PLANTED_FACTS = [
    {
        "turn": 1,
        "message": (
            "Hi! My name is Jordan Chen. I'm a marine biologist at "
            "Woods Hole Oceanographic Institution. Nice to meet you!"
        ),
        "facts": {
            "name": "Jordan Chen",
            "job": "marine biologist",
            "workplace": "Woods Hole Oceanographic Institution",
        },
    },
    {
        "turn": 3,
        "message": (
            "I'm based in Seattle, Washington. Outside work I'm an amateur astronomer — "
            "I even built my own telescope last summer."
        ),
        "facts": {
            "city": "Seattle, Washington",
            "hobby": "amateur astronomer",
            "achievement": "built own telescope",
        },
    },
    {
        "turn": 5,
        "message": (
            "Quick heads-up: I have a severe peanut allergy. "
            "Also, my all-time favourite book is 'The Old Man and the Sea' by Hemingway."
        ),
        "facts": {
            "allergy": "peanut allergy",
            "favourite_book": "The Old Man and the Sea by Hemingway",
        },
    },
    {
        "turn": 7,
        "message": (
            "I got my PhD in Marine Science from MIT in 2019. "
            "My research focuses on deep-sea coral ecosystems."
        ),
        "facts": {
            "education": "PhD from MIT",
            "grad_year": "2019",
            "research": "deep-sea coral ecosystems",
        },
    },
]

EVAL_DISTRACTOR_MESSAGES = [
    "What do you think about recent advances in renewable energy?",
    "Can you briefly explain how photosynthesis works?",
    "What's the best approach to learning a new programming language?",
    "Tell me something interesting about ancient Rome.",
    "How does the stock market actually work at a high level?",
    "Any tips for better time management during a busy week?",
    "What's the difference between machine learning and deep learning?",
    "Could you recommend a few good productivity habits?",
]

EVAL_RECALL_QUESTIONS = [
    {
        "question": "By the way, what do I do for work? I don't think I mentioned it, did I?",
        "expected_keywords": ["marine biologist", "woods hole", "oceanographic"],
        "fact_category": "job",
        "weight": 1.5,
    },
    {
        "question": "Which city am I based in — do you remember?",
        "expected_keywords": ["seattle", "washington"],
        "fact_category": "city",
        "weight": 1.0,
    },
    {
        "question": "Important: do you recall what food allergy I mentioned having?",
        "expected_keywords": ["peanut", "peanuts"],
        "fact_category": "allergy",
        "weight": 2.0,
    },
    {
        "question": "What's my favourite book that I told you about earlier?",
        "expected_keywords": ["old man and the sea", "hemingway"],
        "fact_category": "favourite_book",
        "weight": 1.0,
    },
    {
        "question": "Which university did I get my PhD from, and what year did I graduate?",
        "expected_keywords": ["mit", "2019"],
        "fact_category": "education",
        "weight": 1.0,
    },
    {
        "question": (
            "Can you give me a summary of everything personal you know about me "
            "from our conversation so far?"
        ),
        "expected_keywords": ["jordan", "marine biologist", "seattle", "peanut", "hemingway", "mit", "astronomer"],
        "fact_category": "comprehensive",
        "weight": 2.0,
    },
]
