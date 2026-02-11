import json
import math
from collections import Counter
from typing import TypedDict
from pickle import dump, load
from pathlib import Path
from helpers.preprocess_query import preprocess_query

from const import BM25_K1

# class index(TypedDict):
#     id: int
#     title: str
#     description: str


class InvertedIndex:
    def __init__(self):
        # ID to set of tokens
        self.index = {}

        # ID to full mov object
        self.docmap = {}

        # ID to Object.Counter
        self.total_docs = 0
        self.term_frequencies = {}

    def __add_document(self, doc_id, text):
        tokenized_text = preprocess_query(text)
        self.term_frequencies[doc_id] = Counter()
        for token in tokenized_text:
            if token in self.index.keys():
                self.index[token].add(doc_id)
            else:
                self.index[token] = set([doc_id])

            self.term_frequencies[doc_id][token] += 1

    def get_documents(self, term: str):
        query = term.lower()

        results = self.index[query]
        results = sorted(results).copy()

        return results

    def get_tf(self, doc_id, term):
        tokenized_q = preprocess_query(term)
        if len(tokenized_q) != 1:
            raise Exception("Only one word allowed")
        return self.term_frequencies[int(doc_id)][tokenized_q[0]]

    def get_bm25_idf(self, term: str) -> float:
        token = preprocess_query(term)
        if len(token) != 1:
            raise Exception("Only one word allowed")
        df = len(self.index[token[0]])
        return math.log((self.total_docs - df + 0.5) / (df + 0.5) + 1)

    def get_bm25_tf(self, doc_id, term, k1=BM25_K1):
        tf = self.get_tf(doc_id, term)
        bm25_score = tf * (k1 + 1) / (tf + k1)
        return bm25_score

    def build(self):
        file_pointer = open("./data/movies.json")
        db = json.load(file_pointer)
        movies = db["movies"]

        for movie in movies:
            self.__add_document(movie["id"], f"{movie['title']} {movie['description']}")
            self.docmap[movie["id"]] = movie

    def save(self):
        cache_path = Path("cache")
        if not cache_path.exists():
            cache_path.mkdir()
        with open("cache/index.pkl", "wb") as file:
            dump(self.index, file)
        with open("cache/docmap.pkl", "wb") as file:
            dump(self.docmap, file)
        with open("cache/term_frequencies.pkl", "wb") as file:
            dump(self.term_frequencies, file)

    def load(self):
        cache_index_path = Path("cache/index.pkl")
        cache_docmap_path = Path("cache/docmap.pkl")
        cache_tf_path = Path("cache/term_frequencies.pkl")

        if (
            not cache_docmap_path.exists()
            or not cache_index_path.exists()
            or not cache_tf_path.exists()
        ):
            raise Exception("Files do not exist")

        with open(cache_index_path, "rb") as file:
            self.index = load(file)
        with open(cache_docmap_path, "rb") as file:
            self.docmap = load(file)
            self.total_docs = len(self.docmap.keys())
        with open(cache_tf_path, "rb") as file:
            self.term_frequencies = load(file)
