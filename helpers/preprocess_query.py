import string
from nltk.stem import PorterStemmer


def is_space(text: str):
    return not text == " "


def tokenize(text: str) -> list[str]:
    text_no_new_lines = text.replace("\n", " ")
    splited_text: list[str] = text_no_new_lines.split(" ")
    result = list(filter(is_space, splited_text))
    return result


def remove_punctuation(text: str):
    translation = {}
    for char in string.punctuation:
        translation[char] = None
    result = text.translate(str.maketrans(translation))
    return result


def process_text_to_tokens(text: str) -> list[str]:
    return tokenize(remove_punctuation(text.lower()))


def load_stop_words(file_path):
    fp = open(file_path, "r")
    stopwords = fp.read().splitlines()
    return stopwords


def remove_stop_words(query: list[str]) -> list[str]:
    stop_words = load_stop_words("./data/stopwords.txt")
    cleaned_tokens = []
    for token in query:
        if token not in stop_words:
            cleaned_tokens.append(token)
    return cleaned_tokens


def stem_query(tokens: list[str]) -> list[str]:
    stemmer = PorterStemmer()
    stemmed_tokens = []
    for token in tokens:
        stemmed_tokens.append(stemmer.stem(token))

    return stemmed_tokens


def preprocess_query(query: str) -> list[str]:
    tokenized_query = process_text_to_tokens(query)
    cleaned_query = remove_stop_words(tokenized_query)
    stemmed_clean_query = stem_query(cleaned_query)
    return stemmed_clean_query
