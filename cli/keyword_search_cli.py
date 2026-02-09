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


def remove_punctuation(text: str):
    translation = {}
    for char in string.punctuation:
        translation[char] = None
    return text.translate(str.maketrans(translation))


def search_for_title(movies: list[mov], title: str, max_result: int):
    results = []
    for movie in movies:
        if len(results) == 5:
            return results
        if remove_punctuation(title.lower()) in remove_punctuation(
            movie["title"].lower()
        ):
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
            results = search_for_title(db["movies"], args.query, 5)
            results = sorted(results, key=lambda x: x["id"])
            i = 1
            for result in results:
                print(f"{i}. {result['title']}")
                i += 1
            pass
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
