from data_loader import load_nes
from ner import load_sentences, run_ner


def compute_f_measure(gold_list, pred_list):
    """Вычисляет Precision, Recall и F-меру на уровне токенов.

    Каждая сущность — тройка (offset, length, type).
    Сравнение по точному совпадению всех трёх компонентов.
    """
    tp = 0
    fp = 0
    fn = 0

    for gold_entities, pred_entities in zip(gold_list, pred_list):
        gold_set = set(gold_entities)
        pred_set = set(pred_entities)

        tp += len(gold_set & pred_set)
        fp += len(pred_set - gold_set)
        fn += len(gold_set - pred_set)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return precision, recall, f1


def compute_f_measure_by_type(gold_list, pred_list, entity_type):
    """Вычисляет F-меру для конкретного типа сущностей."""
    gold_filtered = [
        [(o, l, t) for o, l, t in entities if t == entity_type]
        for entities in gold_list
    ]
    pred_filtered = [
        [(o, l, t) for o, l, t in entities if t == entity_type]
        for entities in pred_list
    ]
    return compute_f_measure(gold_filtered, pred_filtered)


if __name__ == "__main__":
    sentences = load_sentences()
    gold = load_nes()
    predictions = run_ner(sentences)

    print("=" * 50)
    print("Результаты оценки NER")
    print("=" * 50)

    for entity_type in ["PERSON", "ORG"]:
        p, r, f1 = compute_f_measure_by_type(gold, predictions, entity_type)
        print(f"\n{entity_type}:")
        print(f"  Precision: {p:.4f}")
        print(f"  Recall:    {r:.4f}")
        print(f"  F-мера:    {f1:.4f} ({f1 * 100:.1f})")

    p, r, f1 = compute_f_measure(gold, predictions)
    print(f"\nОбщее:")
    print(f"  Precision: {p:.4f}")
    print(f"  Recall:    {r:.4f}")
    print(f"  F-мера:    {f1:.4f} ({f1 * 100:.1f})")
    print("=" * 50)
