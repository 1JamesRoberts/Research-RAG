from researchrag.answering import build_prompt, get_answer



def test_fake_generator():
    passages = [{"passage_id": "P1", 
                 "text" : "Rome is built in 1 day",
                 "paper_id": "test",
                 "page": 1,
                 "chunk_id": "test"}]
    question = "How many days did it take to build Rome?"

    def fake_generator(prompt: str):
        assert question in prompt
        assert f"[P1]: {passages[0]["text"]}" in prompt
        return "An answer [P1][P4]"

    answer, citations = get_answer(question = question, passages = passages, ask_llm = fake_generator)
    
    assert answer ==  "An answer [P1][P4]"
    assert citations == {"P1": {"paper_id": "test",
                                "page": 1,
                                "chunk_id": "test"},
                        "P4": None}