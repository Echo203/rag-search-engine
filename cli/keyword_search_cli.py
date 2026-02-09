#!/usr/bin/env python3
# uv run cli/keyword_search_cli.py search "your search query" will execute the "search" case and populate "your search query" into the args.query variable.
# uv run cli/keyword_search_cli.py with no (or invalid) arguments will print the parser's help message.

import argparse
import json
import string
from typing import TypedDict


class mov(TypedDict):
    id: int
    title: str
    description: str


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


def search_for_title(movies: list[mov], title: str):
    results = []
    tokenized_searched_title = process_text_to_tokens(title)
    for movie in movies:
        tokenized_movie_title = process_text_to_tokens(movie["title"])
        for word_in_query in tokenized_searched_title:
            for word_in_current_title in tokenized_movie_title:
                if word_in_query in word_in_current_title:
                    results.append(movie)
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
                print(f"{i}. {result['title']}")
                i += 1
            pass
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
