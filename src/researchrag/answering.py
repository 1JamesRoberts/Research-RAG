import re
from typing import Callable



def build_passages(hits: list[dict[str, str | dict[str, str | int]]]) -> list[dict[str, str | int]]:

    passages  = [{'passage_id' : f'P{i}',
              'text' : hit['text'],
              'paper_id' : hit['metadata']['paper_id'],
              'page' : hit['metadata']['page'],
              'chunk_id' : hit['chunk_id']} for i, hit in enumerate(hits, start = 1)]

    return passages

def build_prompt(question: str, passages: list[dict]) -> str:
    prompt = f"""Answer the following question using only the given passages. Do not guess the answer. 
        If the passages don’t provide enough evidence to answer, say so.
        Cite the passage ids beside the claims they support (e.g. [P1][P2]).

        Question: {question}

        Passages:
        {"\n".join([f"[{passage['passage_id']}]: {passage['text']}" for passage in passages])}
    """
    return prompt

def validate_citation(response: str, passages: list[dict]) -> dict[str, dict[str, str | int] | None]:
    cited_ids = set(re.findall(pattern = r"(?<=\[)P\d+(?=\])", string = response))
    given_ids = {passage['passage_id']: {
                                        'paper_id': passage['paper_id'],
                                        'page': passage['page'],
                                        'chunk_id' : passage['chunk_id']
                                        } for passage in passages}
    citations = {}
    for cited_id in cited_ids:

        if cited_id in given_ids:
            citations[cited_id] = given_ids[cited_id]
        else:
            citations[cited_id] = None

    return citations

def get_answer(question: str, passages: list[dict], ask_llm: Callable) -> tuple[str, dict[str, dict[str, str | int] | None]]:
    prompt = build_prompt(question = question, passages = passages)

    response = ask_llm(prompt = prompt)
    citations = validate_citation(response = response, passages = passages)
    return (response, citations)

def display_citations(citations: dict[str, dict[str, str | int] | None]):

    print("\nCitations Found")
    for cited_id, metadata in citations.items():
        if metadata:
            print(f"Passage Id: {cited_id} | Paper Id: {metadata['paper_id']} | Page: {metadata['page']}")
        else:
            print(f"Passage Id: {cited_id} doesn't appear in the given passages")