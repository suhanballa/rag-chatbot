import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import logging
logging.basicConfig(level=logging.WARNING)  # suppress noise

from src.rag.agent import get_graph

graph = get_graph()
state = {
    'question': 'What is TCS CSR vision?',
    'rewritten_question': 'What is TCS CSR vision?',
    'needs_retrieval': True,
    'retrieved_docs': [],
    'context': '',
    'answer': '',
    'chat_history': [],
}
result = graph.invoke(state)
print("=== ANSWER ===")
print(result['answer'])
print()
print("=== CONTEXT RETRIEVED ===")
print(result['context'][:800])
