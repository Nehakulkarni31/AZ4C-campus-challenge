"""Ask one question from the terminal:  python ask.py "How many casual leaves do I get?" """
import sys

from assistant import answer

result = answer(" ".join(sys.argv[1:]) or input("Question: "))
print(f"Answer : {result['answer']}\nSection: {result['section']}")
