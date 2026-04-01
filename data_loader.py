import os

DATA_DIR = os.path.join(os.path.dirname(__file__), "Лабораторная работа")

SENTENCES_FILE = os.path.join(DATA_DIR, "1. train_sentences.txt")
NES_FILE = os.path.join(DATA_DIR, "2. train_nes.txt")
TOKENS_FILE = os.path.join(DATA_DIR, "3. train_tokens.txt")
ENHANCED_FILE = os.path.join(DATA_DIR, "4. train_sentences_enhanced.txt")


def load_sentences(path=SENTENCES_FILE):
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]


def parse_nes_line(line):
    """Парсинг строки аннотаций NER.

    Формат: 'offset1 length1 TYPE1 offset2 length2 TYPE2 ... EOL'
    Возвращает список кортежей (offset, length, entity_type).
    """
    parts = line.strip().split()
    entities = []
    i = 0
    while i < len(parts):
        if parts[i] == "EOL":
            break
        offset = int(parts[i])
        length = int(parts[i + 1])
        entity_type = parts[i + 2]
        entities.append((offset, length, entity_type))
        i += 3
    return entities


def load_nes(path=NES_FILE):
    with open(path, encoding="utf-8") as f:
        return [parse_nes_line(line) for line in f]


def parse_tokens_line(line):
    """Парсинг строки токенов.

    Формат: 'offset1 length1 token1 offset2 length2 token2 ... EOL'
    Возвращает список кортежей (offset, length, token).
    """
    parts = line.strip().split()
    tokens = []
    i = 0
    while i < len(parts):
        if parts[i] == "EOL":
            break
        offset = int(parts[i])
        length = int(parts[i + 1])
        token = parts[i + 2]
        tokens.append((offset, length, token))
        i += 3
    return tokens


def load_tokens(path=TOKENS_FILE):
    with open(path, encoding="utf-8") as f:
        return [parse_tokens_line(line) for line in f]


if __name__ == "__main__":
    sentences = load_sentences()
    nes = load_nes()
    tokens = load_tokens()
    print(f"Загружено {len(sentences)} предложений")
    print(f"Загружено {len(nes)} строк аннотаций")
    print(f"Загружено {len(tokens)} строк токенов")
    print(f"\nПример предложения: {sentences[0][:80]}...")
    print(f"Пример аннотаций: {nes[0]}")
    print(f"Пример токенов (первые 3): {tokens[0][:3]}")
