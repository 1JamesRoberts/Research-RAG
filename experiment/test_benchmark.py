from typing import Literal


# Markdown offsets index page text from doc.to_markdown(pages=[index], use_ocr=False).split().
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
        ],
        "markdown_spans": [
            {
                "page": 3,
                "start_word": 187,
                "end_word": 189,
                "text": "|Model Dimension|4096|"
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
        ],
        "markdown_spans": [
            {
                "page": 6,
                "start_word": 355,
                "end_word": 361,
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
        ],
        "markdown_spans": [
            {
                "page": 24,
                "start_word": 284,
                "end_word": 289,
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
        ],
        "markdown_spans": [
            {
                "page": 27,
                "start_word": 296,
                "end_word": 303,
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
        ],
        "markdown_spans": [
            {
                "page": 28,
                "start_word": 194,
                "end_word": 198,
                "text": "`Qwen3-235B-A22B-Thinking-2507` as the initialization"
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
        ],
        "markdown_spans": [
            {
                "page": 3,
                "start_word": 45,
                "end_word": 58,
                "text": "The encoder is composed of a stack of _N_ = 6 identical layers."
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
        ],
        "markdown_spans": [
            {
                "page": 5,
                "start_word": 103,
                "end_word": 116,
                "text": "In this work we employ _h_ = 8 parallel attention layers, or heads."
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
        ],
        "markdown_spans": [
            {
                "page": 6,
                "start_word": 132,
                "end_word": 151,
                "text": "The positional encodings have the same dimension _d_ model as the embeddings, so that the two can be summed."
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
        ],
        "markdown_spans": [
            {
                "page": 7,
                "start_word": 309,
                "end_word": 326,
                "text": "Sentences were encoded using byte-pair encoding [3], which has a shared sourcetarget vocabulary of about 37000 tokens."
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
        ],
        "markdown_spans": [
            {
                "page": 18,
                "start_word": 296,
                "end_word": 317,
                "text": "Stage 2 switches to per-conversation normalization to prevent long outputs from dominating the loss, which restores long-input-short-output performance while retaining reasoning."
            },
            {
                "page": 19,
                "start_word": 33,
                "end_word": 100,
                "text": "**Stage 2: sample-level average.** We then switch to a per-conversation normalized loss and average equally across conversations: <!-- Start of picture text --> ⎛ ⎞<br>ℒ samp = 1 ∑︁ ∑︁ ℓ𝑡 (2)<br>|ℬ| 𝑐∈ℬ ⎝ |𝒪 1 𝑐| 𝑡∈𝒪𝑐 ⎠ .<br><!-- End of picture text --> This stage reduces the dominance of long outputs by normalizing each conversation by its own output-token count before averaging across the batch."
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
        ],
        "markdown_spans": [
            {
                "page": 28,
                "start_word": 435,
                "end_word": 467,
                "text": "In multi-environment RLVR, we sample 256 prompts per step and generate 16 responses per prompt. We train with a batch size of 4096, which corresponds to a single gradient update per rollout."
            }
        ]
    }
]


held_out_benchmark = [
    {
        "id": "held-out-01",
        "paper_id": "attention_is_all_you_need",
        "question": "What problem can unscaled query–key dot products cause for softmax gradients when the key dimension is large?",
        "reference_answer": "The dot products can grow large in magnitude and push softmax into a region with very small gradients.",
        "evidence_pages": [4],
        "evidence_section": "3.2.1 Scaled Dot-Product Attention",
        "evidence_anchor": "the dot products grow large in magnitude",
        "evidence_spans": [
            {
                "page": 4,
                "start_word": 251,
                "end_word": 279,
                "text": "We suspect that for large values of dk, the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients 4."
            }
        ],
        "markdown_spans": [
            {
                "page": 4,
                "start_word": 270,
                "end_word": 299,
                "text": "We suspect that for large values of _dk_ , the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients<sup>4</sup> ."
            }
        ]
    },
    {
        "id": "held-out-02",
        "paper_id": "attention_is_all_you_need",
        "question": "What label smoothing value did the original Transformer use, and which reported metrics improved or worsened?",
        "reference_answer": "It used 0.1. Accuracy and BLEU improved, while perplexity worsened.",
        "evidence_pages": [8],
        "evidence_section": "5.4 Regularization",
        "evidence_anchor": "Label Smoothing During training",
        "evidence_spans": [
            {
                "page": 8,
                "start_word": 182,
                "end_word": 213,
                "text": "Label Smoothing During training, we employed label smoothing of value ϵls = 0.1 [36]. This hurts perplexity, as the model learns to be more unsure, but improves accuracy and BLEU score."
            }
        ],
        "markdown_spans": [
            {
                "page": 8,
                "start_word": 120,
                "end_word": 153,
                "text": "**Label Smoothing** During training, we employed label smoothing of value _ϵls_ = 0 _._ 1 [36]. This hurts perplexity, as the model learns to be more unsure, but improves accuracy and BLEU score."
            }
        ]
    },
    {
        "id": "held-out-03",
        "paper_id": "nemotron3super",
        "question": "Which tensors use two-dimensional block scaling during Nemotron 3 Super's NVFP4 pretraining, and how are the other tensors scaled?",
        "reference_answer": "Weights use 2D blocks. Gradients and activations use 1D blocks along the matrix multiplication reduction axis.",
        "evidence_pages": [8],
        "evidence_section": "2.2. NVFP4 Pretraining",
        "evidence_anchor": "two-dimensional (2D) block scaling",
        "evidence_spans": [
            {
                "page": 8,
                "start_word": 321,
                "end_word": 359,
                "text": "Weights are quantized to NVFP4 using two-dimensional (2D) block scaling to maintain consistency between quantized weights in the forward and backward pass. Gradients and activations are quantized to NVFP4 using one-dimensional (1D) blocks along the GEMM reduction axis."
            }
        ],
        "markdown_spans": [
            {
                "page": 8,
                "start_word": 305,
                "end_word": 343,
                "text": "Weights are quantized to NVFP4 using two-dimensional (2D) block scaling to maintain consistency between quantized weights in the forward and backward pass. Gradients and activations are quantized to NVFP4 using one-dimensional (1D) blocks along the GEMM reduction axis."
            }
        ]
    },
    {
        "id": "held-out-04",
        "paper_id": "nemotron3super",
        "question": "When did the Nemotron 3 Super team try switching to MXFP8, and did the improvement in training loss carry over to downstream task accuracy?",
        "reference_answer": "They switched at 19 trillion tokens, one trillion before learning-rate annealing. The loss trajectory improved, but downstream task accuracy did not improve.",
        "evidence_pages": [10],
        "evidence_section": "2.2. NVFP4 Pretraining",
        "evidence_anchor": "We promoted all tensors to MXFP8 at 19T tokens",
        "evidence_spans": [
            {
                "page": 10,
                "start_word": 360,
                "end_word": 395,
                "text": "We promoted all tensors to MXFP8 at 19T tokens (1T tokens before annealing) and continued training through 20.6T tokens. While this improved the loss trajectory, it yielded no gains in downstream task accuracy (Fig 9)."
            }
        ],
        "markdown_spans": [
            {
                "page": 10,
                "start_word": 360,
                "end_word": 395,
                "text": "We promoted all tensors to MXFP8 at 19T tokens (1T tokens before annealing) and continued training through 20.6T tokens. While this improved the loss trajectory, it yielded no gains in downstream task accuracy (Fig 9)."
            }
        ]
    },
    {
        "id": "held-out-05",
        "paper_id": "nemotron3super",
        "question": "After Nemotron 3 Super's initial long-context training stage, what sequence lengths did the team alternate between, and why?",
        "reference_answer": "They alternated between 1 million and 4,000 tokens to mitigate a small impact on math-related benchmarks.",
        "evidence_pages": [16],
        "evidence_section": "2.6. Long-Context Extension",
        "evidence_anchor": "alternatingly train on both 1m and 4k sequences",
        "evidence_spans": [
            {
                "page": 16,
                "start_word": 133,
                "end_word": 161,
                "text": "Following that we added another stage to alternatingly train on both 1m and 4k sequences in order to mitigate the minor impact we observed on the math-related benchmarks."
            }
        ],
        "markdown_spans": [
            {
                "page": 16,
                "start_word": 136,
                "end_word": 164,
                "text": "Following that we added another stage to alternatingly train on both 1m and 4k sequences in order to mitigate the minor impact we observed on the math-related benchmarks."
            }
        ]
    }
]


def has_full_evidence(
    hits, case, *, evidence_format: Literal["plain", "markdown"] = "plain"
) -> bool:
    """Check whether any hit contains a complete evidence span in its extraction format."""
    span_key = {"plain": "evidence_spans", "markdown": "markdown_spans"}[evidence_format]
    for hit in hits:
        metadata = hit["metadata"]
        if metadata["paper_id"] != case["paper_id"]:
            continue
        if any(
            metadata["page"] == span["page"]
            and metadata["start_word"] <= span["start_word"]
            and metadata["end_word"] >= span["end_word"]
            for span in case[span_key]
        ):
            return True
    return False

def first_evidence_rank(hits, case, *, top_k: int = 10, evidence_format: Literal["plain", "markdown"] = "plain") -> int | None:
    span_key = {"plain": "evidence_spans", "markdown": "markdown_spans"}[evidence_format]
    for rank, hit in enumerate(hits[:top_k], start=1):
        metadata = hit["metadata"]
        if metadata['paper_id'] != case['paper_id']:
            continue
        if any(metadata['page'] == span['page'] 
               and metadata['start_word'] <= span['start_word']
               and metadata['end_word'] >= span['end_word']
               for span in case[span_key]):
            return rank
    return None
               