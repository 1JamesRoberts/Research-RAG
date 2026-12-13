import re
from typing import Callable


def build_prompt(question: str, passages: list[dict]) -> str:
    prompt = f"""Answer the following question using only the given passages. Do not guess the answer. 
        If the passages don’t provide enough evidence to answer, say so.
        Cite the passage ids beside the claims they support (e.g. [P1][P2]).

        Question: {question}

        Passages:
        {"\n".join([f"[{passage['passage_id']}]: {passage['text']}" for passage in passages])}
    """
    return prompt

def validate_citation(response: str, passages: list[dict]):
    cited_ids = set(re.findall(pattern = r"(?<=\[)P\d+(?=\])", string = response))
    given_ids = {passage['passage_id']: {
                                        'paper_id': passage['paper_id'],
                                        'page': passage['page'],
                                        'chunk_id' : passage['chunk_id']
                                        } for passage in passages}
    citations = []
    for cited_id in cited_ids:

        if cited_id in given_ids:
            citations.append({cited_id : given_ids[cited_id]})
            
        else:
            citations.append({cited_id : None})

    return citations

def get_answer(question: str, passages: list[dict], ask_llm: Callable) -> tuple[str, list[dict]]:
    prompt = build_prompt(question = question, passages = passages)

    response = ask_llm(prompt = prompt)
    citations = validate_citation(response = response, passages = passages)
    return (response, citations)