import re
from natasha import (
    Segmenter,
    NewsEmbedding,
    NewsNERTagger,
    Doc,
)
from data_loader import load_sentences

segmenter = Segmenter()
emb = NewsEmbedding()
ner_tagger = NewsNERTagger(emb)

ALLOWED_TYPES = {"PER", "ORG"}

TYPE_MAP = {
    "PER": "PERSON",
    "ORG": "ORG",
}


def extract_entities(text):
    """Извлекает именованные сущности из текста с помощью natasha.

    Возвращает список (offset, length, type) для каждого слова в сущности.
    """
    doc = Doc(text)
    doc.segment(segmenter)
    doc.tag_ner(ner_tagger)

    entities = []
    for span in doc.spans:
        if span.type not in ALLOWED_TYPES:
            continue
        entity_type = TYPE_MAP[span.type]
        span_text = text[span.start:span.stop]
        # Разбиваем спан на отдельные слова и вычисляем смещения
        for match in re.finditer(r'\S+', span_text):
            word_offset = span.start + match.start()
            word_length = len(match.group())
            entities.append((word_offset, word_length, entity_type))

    return entities


def format_entities(entities):
    """Форматирует список сущностей в строку формата train_nes.txt."""
    parts = []
    for offset, length, entity_type in entities:
        parts.extend([str(offset), str(length), entity_type])
    parts.append("EOL")
    return " ".join(parts)


def run_ner(sentences):
    """Запускает NER на списке предложений, возвращает предсказания."""
    predictions = []
    for sentence in sentences:
        entities = extract_entities(sentence)
        predictions.append(entities)
    return predictions


if __name__ == "__main__":
    sentences = load_sentences()
    print(f"Обработка {len(sentences)} предложений...")
    predictions = run_ner(sentences)

    with open("predictions.txt", "w", encoding="utf-8") as f:
        for entities in predictions:
            f.write(format_entities(entities) + "\n")

    total = sum(len(e) for e in predictions)
    print(f"Найдено {total} сущностей")
    print("Результаты сохранены в predictions.txt")
