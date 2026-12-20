"""The assistant learns the user over time: language, topics, depth; memory is retrieved by relevance; repeats confirm."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import memory

tmp = Path(tempfile.mkdtemp())
memory.FILE, memory.PROFILE = tmp / "memory.jsonl", tmp / "profile.json"


def test_profile_learns():
    for q in ["點解檢索增強生成會出錯？", "我想知道 retrieval augmented generation 嘅問題", "retrieval 同 reranking 有咩分別",
              "解釋下 retrieval benchmark", "retrieval 點樣評估"]:
        memory.observe(q, "yue", "deep", ["paper-teacher"])
    s = memory.profile_block()
    assert "Cantonese" in s and "retrieval" in s and "'deep'" in s and "paper-teacher" in s, s


def test_retrieval_and_dedupe():
    for i in range(15):
        memory.add(f"filler preference number {i} about formatting tables", "preference", "user")
    memory.add("Never cite papers you have not read", "correction", "user")
    memory.add("Works on speculative decoding for small language models", "fact", "user")
    assert "confirmed" in memory.add("works on speculative decoding  for small language models", "fact", "user")
    block = memory.prompt_block(query="how does speculative decoding speed up decoding?")
    assert "speculative decoding" in block and "Never cite" in block
    assert block.count("filler") < 15


if __name__ == "__main__":
    test_profile_learns(); test_retrieval_and_dedupe(); print("all passed")
