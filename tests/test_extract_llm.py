"""The correction loop must repair a broken model answer.
Run: python3 -m tests.test_extract_llm  (from the project root)
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from travelmate.extract_llm import LLMExtractor, MockGenerator
from travelmate.extract_rules import RuleExtractor
from travelmate.validate import validate

def main():
    gen = MockGenerator()
    ex = LLMExtractor(gen)
    d = ex.parse("عايز حاجة في القاهرة ميزانيتي ٢٥٠ جنيه")
    assert gen.calls >= 2, "correction loop did not fire"
    assert d.L == 1 and d.P == 250 and d.O == "high", d.to_dict()
    print("correction loop OK:", {k: v for k, v in d.to_dict().items() if v})
    r = RuleExtractor()
    print("rules OK:", {k: v for k, v in validate(r.parse("عايز حاجة في القاهرة ميزانيتي ٢٥٠ جنيه")).to_dict().items() if v})

if __name__ == "__main__":
    main()
