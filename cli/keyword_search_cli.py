#!/usr/bin/env python3
# uv run cli/keyword_search_cli.py search "your search query" will execute the "search" case and populate "your search query" into the args.query variable.
# uv run cli/keyword_search_cli.py with no (or invalid) arguments will print the parser's help message.

import argparse
import json
import string
from typing import TypedDict
from nltk.stem import PorterStemmer


class mov(TypedDict):
    id: int
    title: str
    description: str


stopwords: list[str] = []


def is_space(text: str):
    return not text == " "


def tokenize(text: str) -> list[str]:
    splited_text: list[str] = text.split(" ")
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


def search_for_title(movies: list[mov], title: str):
    results = []

    tokenized_searched_title = preprocess_query(title)
    for movie in movies:
        found = False
        tokenized_movie_title = preprocess_query(movie["title"])
        for word_in_query in tokenized_searched_title:
            for word_in_current_title in tokenized_movie_title:
                if word_in_query in word_in_current_title:
                    found = True
                    results.append(movie)
                    break
            if found:
                break
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using BM25")
    search_parser.add_argument("query", type=str, help="Search query")

    args = parser.parse_args()

    file_pointer = open("./data/movies.json")
    db = json.load(file_pointer)

    match args.command:
        case "search":
            print(f"Searching for: {args.query}")
            results = search_for_title(db["movies"], args.query)
            results = sorted(results, key=lambda x: x["id"])
            i = 1
            for result in results:
                if i > 5:
                    break
                print(f"{i}. {result['title']} with id: {result['id']}")
                i += 1
            pass
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
