from src.retrieval.rag_pipeline import RAGPipeline


def test_flan_t5_direct_generation_decodes_only_seq2seq_output():
    class Tokenizer:
        eos_token_id = 0

        def __call__(self, prompt, **kwargs):
            return {"input_ids": [[1, 2, 3]]}

        def decode(self, tokens, **kwargs):
            return "grounded answer"

    class Model:
        def generate(self, **kwargs):
            return [[42]]

    pipeline = RAGPipeline(model_name="flan-t5-base", use_langchain=False)
    pipeline.llm = "hf"
    pipeline.model = Model()
    pipeline.tokenizer = Tokenizer()
    pipeline.device = "cpu"

    answer = pipeline._generate("Question: prompt text\nAnswer:")

    assert pipeline.is_seq2seq is True
    assert answer == "grounded answer"
    assert "prompt text" not in answer
