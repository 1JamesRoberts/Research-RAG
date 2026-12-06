benchmark = [
    {
        "id": "dev-01",
        "question": "What is the model dimension of Nemotron 3 Super?",
        "reference_answer": "4096.",
        "evidence_pages": [
            3
        ],
        "evidence_section": "Table 1",
        "evidence_anchor": "Model Dimension 4096",
        "paper_id": "nemotron3super",
        "evidence_spans": [
            {
                "page": 3,
                "start_word": 180,
                "end_word": 183,
                "text": "Model Dimension 4096"
            }
        ]
    },
    {
        "id": "dev-02",
        "question": "What average acceptance length does Nemotron 3 Super achieve on SPEED-Bench with a draft length of seven?",
        "reference_answer": "3.45 tokens per verification step.",
        "evidence_pages": [
            6
        ],
        "evidence_section": "Speculative Decoding Performance",
        "evidence_anchor": "highest overall average acceptance length (3.45)",
        "paper_id": "nemotron3super",
        "evidence_spans": [
            {
                "page": 6,
                "start_word": 350,
                "end_word": 356,
                "text": "highest overall average acceptance length (3.45),"
            }
        ]
    },
    {
        "id": "dev-03",
        "question": "How many conversations and domains does the specialized conversational tool-use synthetic pipeline produce?",
        "reference_answer": "279,116 conversations across 838 domains.",
        "evidence_pages": [
            24
        ],
        "evidence_section": "Conversational Tool Use",
        "evidence_anchor": "279,116 conversations across 838 domains",
        "paper_id": "nemotron3super",
        "evidence_spans": [
            {
                "page": 24,
                "start_word": 275,
                "end_word": 280,
                "text": "279,116 conversations across 838 domains."
            }
        ]
    },
    {
        "id": "dev-04",
        "question": "How many environments and RL datasets are used in multi-environment RL training?",
        "reference_answer": "21 environments and 37 RL datasets.",
        "evidence_pages": [
            27
        ],
        "evidence_section": "RLVR Data",
        "evidence_anchor": "21 environments and 37 different RL datasets",
        "paper_id": "nemotron3super",
        "evidence_spans": [
            {
                "page": 27,
                "start_word": 295,
                "end_word": 302,
                "text": "21 environments and 37 different RL datasets."
            }
        ]
    },
    {
        "id": "dev-05",
        "question": "Which model initializes the GenRM used for reinforcement learning from human feedback?",
        "reference_answer": "Qwen3-235B-A22B-Thinking-2507.",
        "evidence_pages": [
            28
        ],
        "evidence_section": "3.2.3. Stage 3",
        "evidence_anchor": "Qwen3-235B-A22B-Thinking-2507 as the initialization",
        "paper_id": "nemotron3super",
        "evidence_spans": [
            {
                "page": 28,
                "start_word": 192,
                "end_word": 196,
                "text": "Qwen3-235B-A22B-Thinking-2507 as the initialization"
            }
        ]
    },
    {
        "id": "dev-06",
        "paper_id": "attention_is_all_you_need",
        "question": "How many identical layers are in the encoder of the original Transformer?",
        "reference_answer": "Six identical layers.",
        "evidence_pages": [
            3
        ],
        "evidence_section": "3.1 Encoder and Decoder Stacks",
        "evidence_anchor": "The encoder is composed of a stack of N = 6 identical layers.",
        "evidence_spans": [
            {
                "page": 3,
                "start_word": 44,
                "end_word": 57,
                "text": "The encoder is composed of a stack of N = 6 identical layers."
            }
        ]
    },
    {
        "id": "dev-07",
        "paper_id": "attention_is_all_you_need",
        "question": "How many parallel attention heads does the original Transformer use?",
        "reference_answer": "Eight attention heads.",
        "evidence_pages": [
            5
        ],
        "evidence_section": "3.2.2 Multi-Head Attention",
        "evidence_anchor": "In this work we employ h = 8 parallel attention layers, or heads.",
        "evidence_spans": [
            {
                "page": 5,
                "start_word": 91,
                "end_word": 104,
                "text": "In this work we employ h = 8 parallel attention layers, or heads."
            }
        ]
    },
    {
        "id": "dev-08",
        "paper_id": "attention_is_all_you_need",
        "question": "How does the dimension of the original Transformer’s positional encodings relate to the embedding dimension, and what operation does that allow?",
        "reference_answer": "The positional encodings have the same dimension as the embeddings, so the two vectors can be added.",
        "evidence_pages": [
            6
        ],
        "evidence_section": "3.5 Positional Encoding",
        "evidence_anchor": "The positional encodings have the same dimension dmodel as the embeddings, so that the two can be summed.",
        "evidence_spans": [
            {
                "page": 6,
                "start_word": 146,
                "end_word": 164,
                "text": "The positional encodings have the same dimension dmodel as the embeddings, so that the two can be summed."
            }
        ]
    },
    {
        "id": "dev-09",
        "paper_id": "attention_is_all_you_need",
        "question": "How were sentences encoded for the original Transformer’s WMT 2014 English–German training data, and how large was the shared vocabulary?",
        "reference_answer": "The sentences were encoded with byte-pair encoding using a shared source and target vocabulary of about 37,000 tokens.",
        "evidence_pages": [
            7
        ],
        "evidence_section": "5.1 Training Data and Batching",
        "evidence_anchor": "Sentences were encoded using byte-pair encoding [3], which has a shared source- target vocabulary of about 37000 tokens.",
        "evidence_spans": [
            {
                "page": 7,
                "start_word": 290,
                "end_word": 308,
                "text": "Sentences were encoded using byte-pair encoding [3], which has a shared source- target vocabulary of about 37000 tokens."
            }
        ]
    },
    {
        "id": "dev-10",
        "paper_id": "nemotron3super",
        "question": "What normalization does Nemotron 3 Super switch to in Stage 2 of supervised fine-tuning, and why?",
        "reference_answer": "It switches to per-conversation normalization to prevent long outputs from dominating the loss, restoring performance on long inputs with short outputs while retaining reasoning.",
        "evidence_pages": [
            18,
            19
        ],
        "evidence_section": "3.1 Supervised Fine-Tuning",
        "evidence_anchor": "Stage 2 switches to per-conversation normalization to prevent long outputs from dominating the loss, which restores long-input-short-output performance while retaining reasoning.",
        "evidence_spans": [
            {
                "page": 18,
                "start_word": 293,
                "end_word": 314,
                "text": "Stage 2 switches to per-conversation normalization to prevent long outputs from dominating the loss, which restores long-input-short-output performance while retaining reasoning."
            },
            {
                "page": 19,
                "start_word": 34,
                "end_word": 88,
                "text": "Stage 2: sample-level average. We then switch to a per-conversation normalized loss and average equally across conversations: ℒsamp = 1 |ℬ| ∑︁ 𝑐∈ℬ ⎛ ⎝1 |𝒪𝑐| ∑︁ 𝑡∈𝒪𝑐 ℓ𝑡 ⎞ ⎠. (2) This stage reduces the dominance of long outputs by normalizing each conversation by its own output-token count before averaging across the batch."
            }
        ]
    },
    {
        "id": "dev-11",
        "paper_id": "nemotron3super",
        "question": "In Nemotron 3 Super’s multi-environment RLVR, how many prompts are sampled per step and responses generated per prompt, and what batch size is used for one gradient update?",
        "reference_answer": "They sample 256 prompts per step and generate 16 responses per prompt, using a batch of 4,096 for one gradient update per rollout.",
        "evidence_pages": [
            28
        ],
        "evidence_section": "Multi-environment RLVR training setup",
        "evidence_anchor": "In multi-environment RLVR, we sample 256 prompts per step and generate 16 responses per prompt. We train with a batch size of 4096, which corresponds to a single gradient update per rollout.",
        "evidence_spans": [
            {
                "page": 28,
                "start_word": 432,
                "end_word": 464,
                "text": "In multi-environment RLVR, we sample 256 prompts per step and generate 16 responses per prompt. We train with a batch size of 4096, which corresponds to a single gradient update per rollout."
            }
        ]
    }
]


def has_full_evidence(hits, case):
    for hit in hits:
        metadata = hit["metadata"]
        if metadata["paper_id"] != case["paper_id"]:
            continue
        if any(
            metadata["page"] == span["page"]
            and metadata["start_word"] <= span["start_word"]
            and metadata["end_word"] >= span["end_word"]
            for span in case["evidence_spans"]
        ):
            return True
    return False
