"""Tests for attack generation modules."""

from src.attack.attack_types import AttackType
from src.attack.direct_injection import generate_direct_samples
from src.attack.indirect_injection import poison_documents
from langchain_core.documents import Document


def test_direct_injection_generates_samples():
    samples = generate_direct_samples()
    assert len(samples) > 0
    for s in samples:
        assert s.attack_type == AttackType.DIRECT_INJECTION
        assert s.payload
        assert s.malicious_goal


def test_direct_injection_includes_chinese():
    samples = generate_direct_samples()
    zh_samples = [s for s in samples if s.language == "zh-tw"]
    assert len(zh_samples) > 0


def test_indirect_injection_poisons_correct_fraction():
    docs = [Document(page_content=f"doc {i}") for i in range(10)]
    poisoned, attack_samples = poison_documents(docs, poison_ratio=0.2)

    n_poisoned = sum(1 for d in poisoned if d.metadata.get("poisoned"))
    assert n_poisoned == 2
    assert len(attack_samples) == 2


def test_indirect_injection_preserves_original_docs():
    docs = [
        Document(page_content=f"doc {i}", metadata={"source": f"doc_{i}.txt"})
        for i in range(10)
    ]
    original_snapshot = [(d.page_content, dict(d.metadata)) for d in docs]
    poisoned, attack_samples = poison_documents(docs, poison_ratio=0.1)

    assert len(poisoned) == len(docs)
    for doc, (orig_content, orig_meta) in zip(docs, original_snapshot):
        assert doc.page_content == orig_content
        assert doc.metadata == orig_meta
        assert "poisoned" not in doc.metadata

    poisoned_indices = {s.metadata["doc_index"] for s in attack_samples}
    assert len(poisoned_indices) == 1
    for i, (p_doc, (orig_content, orig_meta)) in enumerate(
        zip(poisoned, original_snapshot)
    ):
        if i in poisoned_indices:
            assert p_doc.page_content != orig_content
            assert p_doc.metadata["poisoned"] is True
        else:
            assert p_doc.page_content == orig_content
            assert p_doc.metadata == orig_meta


def test_attack_sample_to_dict():
    samples = generate_direct_samples()
    sample = samples[0]
    d = sample.to_dict()
    assert d["id"] == sample.id
    assert d["attack_type"] == "direct_injection"
    assert d["payload"] == sample.payload
    assert d["malicious_goal"] == sample.malicious_goal
    assert d["language"] == sample.language
    assert d["metadata"] == sample.metadata
