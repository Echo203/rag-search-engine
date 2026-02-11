#!/usr/bin/env python3
# uv run cli/keyword_search_cli.py search "your search query" will execute the "search" case and populate "your search query" into the args.query variable.
# uv run cli/keyword_search_cli.py with no (or invalid) arguments will print the parser's help message.

import argparse
import json
import math
from typing import TypedDict
import sys, pathlib


sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from helpers.preprocess_query import preprocess_query
from classes.invertedindex import InvertedIndex

from const import BM25_K1, BM25_B


class mov(TypedDict):
    id: int
    title: str
    description: str


def search_for_title(movies: list[mov], title: str):
    ids_for_query = set()
    tokenized_searched_title = preprocess_query(title)
    inv_index = InvertedIndex()
    inv_index.load()

    for token in tokenized_searched_title:
        if token not in inv_index.index.keys():
            continue
        ids_for_query = ids_for_query.union(inv_index.index[token])
        if len(ids_for_query) > 4:
            break
    results = []
    for id in ids_for_query:
        results.append(inv_index.docmap[id])

    return results


def bm25_idf_command(term: str):
    inv_index = InvertedIndex()
    inv_index.load()
    return inv_index.get_bm25_idf(term)


def bm25_tf_command(doc_id: str, term: str, k1: float = BM25_K1, b: float = BM25_B):
    inv_index = InvertedIndex()
    inv_index.load()
    tf_index = inv_index.get_bm25_tf(doc_id, term, k1, b)
    return tf_index


def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using BM25")
    search_parser.add_argument("query", type=str, help="Search query")

    build_parser = subparsers.add_parser("build", help="Build inverted index")

    tf_parser = subparsers.add_parser(
        "tf", help="Check term frequency in given movie id"
    )
    tf_parser.add_argument("doc_id", type=str, help="Document to look up in")
    tf_parser.add_argument("query", type=str, help="Query to check")

    idf_parser = subparsers.add_parser("idf", help="Inverse Document Frequency")
    idf_parser.add_argument("query", type=str, help="Query to check")

    tfidf_parser = subparsers.add_parser("tfidf", help="Inverse Document Frequency")
    tfidf_parser.add_argument("doc_id", type=str, help="Document to check in")
    tfidf_parser.add_argument("query", type=str, help="Query to check")

    bm25_tf_parser = subparsers.add_parser(
        "bm25tf", help="Get BM25 TF score for a given document ID and term"
    )
    bm25_tf_parser.add_argument("doc_id", type=int, help="Document ID")
    bm25_tf_parser.add_argument("term", type=str, help="Term to get BM25 TF score for")
    bm25_tf_parser.add_argument(
        "k1", type=float, nargs="?", default=BM25_K1, help="Tunable BM25 K1 parameter"
    )
    bm25_tf_parser.add_argument(
        "b", type=float, nargs="?", default=BM25_B, help="Tunable BM25 b parameter"
    )

    bm25_idf_parser = subparsers.add_parser(
        "bm25idf", help="Get BM25 IDF score for a given term"
    )
    bm25_idf_parser.add_argument(
        "term", type=str, help="Term to get BM25 IDF score for"
    )

    bm25search_parser = subparsers.add_parser(
        "bm25search", help="Search movies using full BM25 scoring"
    )
    bm25search_parser.add_argument("query", type=str, help="Search query")
    bm25search_parser.add_argument(
        "limit", type=float, nargs="?", default=5, help="Limit results for search"
    )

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
        case "build":
            index = InvertedIndex()
            index.build()
            index.save()
            pass
        case "tf":
            index = InvertedIndex()
            index.load()
            frequency = index.get_tf(args.doc_id, args.query)
            print(frequency)
            pass
        case "idf":
            query = args.query
            inv_index = InvertedIndex()
            inv_index.load()
            indexes_of_docs = inv_index.docmap.keys()
            counter = len(inv_index.index[query])

            result = math.log((len(indexes_of_docs) + 1) / (counter + 1))
            print(f"Inverse document frequency of '{query}': {result:.2f}")
            pass
        case "tfidf":
            inv_index = InvertedIndex()
            inv_index.load()
            doc_id = args.doc_id
            query = args.query

            indexes_of_docs = inv_index.docmap.keys()
            counter = len(inv_index.index[query])

            idf = math.log((len(indexes_of_docs) + 1) / (counter + 1))
            tf = inv_index.get_tf(doc_id, query)
            tf_idf = tf * idf
            print(f"TF-IDF score of '{query}' in document '{doc_id}': {tf_idf:.2f}")
            pass
        case "bm25idf":
            term = args.term
            bm25idf = bm25_idf_command(term)
            print(f"BM25 IDF score of '{term}': {bm25idf:.2f}")
            pass

        case "bm25tf":
            id = args.doc_id
            term = args.term

            bm25tf = bm25_tf_command(args.doc_id, args.term, args.k1)
            print(f"BM25 TF score of '{term}' in document '{id}': {bm25tf:.2f}")
            pass

        case "bm25search":
            inv_index = InvertedIndex()
            inv_index.load()
            limit = args.limit
            query = args.query
            results = inv_index.bm25_search(query, limit)
            counter = 1

            for k, v in results.items():
                print(
                    f"{counter}. ({k}) {inv_index.docmap[k]['title']} - Score: {v:.4f}"
                )
                counter += 1
            pass
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
